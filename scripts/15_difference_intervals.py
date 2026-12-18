"""How large are the differences from the baseline, and how uncertain are they?

A p-value alone does not say how large a difference is or how large it could still be, so every
comparison with the full-feature XGBoost baseline is also reported as a difference with a 95 % interval.
  1) Cross-validation, original folds (R = 1) and ten fold assignments (R = 10): mean paired accuracy
     difference +/- t(0.975, KR-1) * sqrt((1/(KR) + 1/9) * s^2), that is, the interval that belongs to the
     corrected t-test of scripts 05 and 14 (Nadeau and Bengio 2003). Input: repeated_cv_perfold.csv.
  2) Held-out test set, final MDI-25 + XGBoost against the baseline: difference in accuracy and in AUC with
     a paired bootstrap (2000 resamples, seed 42). Both models are scored on the same resampled patients,
     so the interval describes the difference itself and not the two models separately.
No model choice is made here and no earlier output changes.
Run after scripts/14_repeated_cv.py. Output: results/tables/difference_intervals.csv
Printed values are saved by run_all.py in results/logs/15_difference_intervals.txt
"""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'gallstone_uci.csv'
TABLES = ROOT / 'results' / 'tables'

SEED=42; NE=50; K=10; B=2000; BASE='Baseline (XGB)'
rows=[]
def add(where,measure,name,diff,lo,hi,p=np.nan):
    rows.append({'Where':where,'Measure':measure,'Config':name,'Difference':diff,'CI_low':lo,'CI_high':hi,'p':p})
    print(f'  {name:14s} {measure:8s} difference {diff:+7.3f}   95% CI {lo:+7.3f} to {hi:+7.3f}'
          +(f'   p = {p:.3f}' if p==p else ''))

W=pd.read_csv(TABLES/'repeated_cv_perfold.csv').pivot_table(index=['fold_seed','fold'],columns='config',values='acc')
for where,w in (('CV, original folds',W.loc[[SEED]]),('CV, ten fold assignments',W)):
    n=len(w); print(f'\n{where} ({n} paired fold accuracies), percentage points:')
    for name in [c for c in W.columns if c!=BASE]:
        d=(w[name]-w[BASE]).values*100; m=d.mean(); se=np.sqrt((1/n+1/(K-1))*d.var(ddof=1))
        h=stats.t.ppf(0.975,n-1)*se
        add(where,'accuracy',name,m,m-h,m+h,2*stats.t.sf(abs(m/se),n-1))

df=pd.read_csv(DATA); cols=[c for c in df.columns if c!='Gallstone Status']
y=df['Gallstone Status'].values; X=df[cols].values
X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
sc=StandardScaler().fit(X_tr); a,b=sc.transform(X_tr),sc.transform(X_te)
top=np.argsort(RandomForestClassifier(100,random_state=SEED,n_jobs=-1).fit(a,y_tr).feature_importances_)[::-1][:25]
def fit(idx):
    clf=XGBClassifier(n_estimators=NE,random_state=SEED,eval_metric='logloss',n_jobs=-1).fit(a[:,idx],y_tr)
    return clf.predict_proba(b[:,idx])[:,1],clf.predict(b[:,idx])
(pm,cm),(pb,cb)=fit(top),fit(np.arange(len(cols)))
rng=np.random.RandomState(SEED); n=len(y_te); da=[]; du=[]
for _ in range(B):
    ix=rng.randint(0,n,n)
    if len(np.unique(y_te[ix]))<2: continue
    da.append(accuracy_score(y_te[ix],cm[ix])-accuracy_score(y_te[ix],cb[ix]))
    du.append(roc_auc_score(y_te[ix],pm[ix])-roc_auc_score(y_te[ix],pb[ix]))
print(f'\nHeld-out test set ({n} patients), paired bootstrap:')
add('Test set','accuracy','MDI-25 (XGB)',(accuracy_score(y_te,cm)-accuracy_score(y_te,cb))*100,*(np.percentile(da,[2.5,97.5])*100))
add('Test set','AUC','MDI-25 (XGB)',roc_auc_score(y_te,pm)-roc_auc_score(y_te,pb),*np.percentile(du,[2.5,97.5]))
print(f'  patients classified differently by the two models: {int((cm!=cb).sum())} of {n}'
      f' (only MDI-25 right: {int(((cm==y_te)&(cb!=y_te)).sum())}, only baseline right: {int(((cm!=y_te)&(cb==y_te)).sum())})')
pd.DataFrame(rows).round(4).to_csv(TABLES/'difference_intervals.csv',index=False)
print('saved results/tables/difference_intervals.csv')
