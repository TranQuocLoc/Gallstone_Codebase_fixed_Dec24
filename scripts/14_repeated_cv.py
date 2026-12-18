"""Repeated cross-validation: does the ranking of the seven configurations depend on one fold assignment?

The development/test split is the same as in every other script (stratified 80:20, seed 42) and the test
set is not used. The 10-fold cross-validation on the 255 development patients is repeated with 10
different fold assignments (fold seeds 42, 1, 2, ..., 9), keeping each configuration fixed at the size
chosen in the main analysis (scripts/04_accuracy_vs_dimension.py):
  Baseline XGBoost (38 features), MDI-25 + XGBoost, RFE-6 + Random Forest, PCA-24 + LR, FA-25 + LR,
  KPCA-37 + LR, LDA-1 + SVC.
Scaling, reduction and selection are fitted on the training part of each fold only (as in script 04).
Each configuration is compared with the baseline by the corrected repeated k-fold t-test: the variance
of the 100 per-fold differences is inflated by (1/(k r) + n_test/n_train) (Nadeau and Bengio 2003;
Bouckaert and Frank 2004), with k = 10 folds, r = 10 repetitions, n_test/n_train = 1/9, df = k r - 1.
Fold seed 42 reproduces the accuracies of script 04 exactly.
Outputs: results/tables/repeated_cv.csv (one row per configuration),
         results/tables/repeated_cv_perfold.csv (one row per repetition, fold and configuration).
Printed values are saved by run_all.py in results/logs/14_repeated_cv.txt
"""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FactorAnalysis, KernelPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'gallstone_uci.csv'
TABLES = ROOT / 'results' / 'tables'; TABLES.mkdir(parents=True, exist_ok=True)

SEED=42; NE=50; K=10; REPS=10
df=pd.read_csv(DATA); cols=[c for c in df.columns if c!='Gallstone Status']
y=df['Gallstone Status'].values; X=df[cols].values.astype(float); P=len(cols)
X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)

CLF={'LR':lambda:LogisticRegression(random_state=SEED,max_iter=2000),
     'SVC':lambda:SVC(random_state=SEED),
     'RF':lambda:RandomForestClassifier(n_estimators=NE,random_state=SEED,n_jobs=-1),
     'XGB':lambda:XGBClassifier(n_estimators=NE,random_state=SEED,eval_metric='logloss',n_jobs=-1)}
REDUCER={'PCA':lambda k:PCA(n_components=k,random_state=SEED),
         'FA':lambda k:FactorAnalysis(n_components=k,max_iter=200,random_state=SEED),
         'KPCA':lambda k:KernelPCA(n_components=k,kernel='rbf',random_state=SEED),
         'LDA':lambda k:LDA(n_components=k)}
# configuration name: (strategy, size, classifier) -- sizes and classifiers as chosen in the main analysis
FIXED={'Baseline (XGB)':('Baseline',P,'XGB'),'MDI-25 (XGB)':('MDI',25,'XGB'),'RFE-6 (RF)':('RFE',6,'RF'),
       'PCA-24 (LR)':('PCA',24,'LR'),'FA-25 (LR)':('FA',25,'LR'),'KPCA-37 (LR)':('KPCA',37,'LR'),
       'LDA-1 (SVC)':('LDA',1,'SVC')}

def acc_of(clf,a,b,ytr,yva): return accuracy_score(yva,CLF[clf]().fit(a,ytr).predict(b))

seeds=[SEED]+[s for s in range(1,100) if s!=SEED][:REPS-1]
rec=[]
for r,s in enumerate(seeds):
    for f,(tr,va) in enumerate(StratifiedKFold(K,shuffle=True,random_state=s).split(X_tr,y_tr)):
        sc=StandardScaler().fit(X_tr[tr]); a,b=sc.transform(X_tr[tr]),sc.transform(X_tr[va]); ytr,yva=y_tr[tr],y_tr[va]
        mdi=np.argsort(RandomForestClassifier(100,random_state=SEED,n_jobs=-1).fit(a,ytr).feature_importances_)[::-1]
        for name,(strat,n,clf) in FIXED.items():
            if strat=='Baseline': acc=acc_of(clf,a,b,ytr,yva)
            elif strat=='MDI': idx=mdi[:n]; acc=acc_of(clf,a[:,idx],b[:,idx],ytr,yva)
            elif strat=='RFE':
                sel=RFE(RandomForestClassifier(n_estimators=NE,random_state=SEED),n_features_to_select=n,step=2).fit(a,ytr)
                acc=acc_of(clf,sel.transform(a),sel.transform(b),ytr,yva)
            else:
                rd=REDUCER[strat](n); acc=acc_of(clf,rd.fit_transform(a,ytr),rd.transform(b),ytr,yva)
            rec.append((s,f,name,acc))
    print(f'repetition {r+1}/{REPS} (fold seed {s}) done',flush=True)

R=pd.DataFrame(rec,columns=['fold_seed','fold','config','acc'])
R.to_csv(TABLES/'repeated_cv_perfold.csv',index=False)

per_rep=R.groupby(['config','fold_seed'])['acc'].mean().unstack()*100
W=R.pivot_table(index=['fold_seed','fold'],columns='config',values='acc')
rows=[]
for name in FIXED:
    v=per_rep.loc[name]
    row={'Config':name,'Mean_acc':round(v.mean(),2),'Min_acc':round(v.min(),2),'Max_acc':round(v.max(),2),
         'Acc_fold_seed_42':round(v[SEED],2)}
    if name!='Baseline (XGB)':
        d=(W[name]-W['Baseline (XGB)']).values; var=d.var(ddof=1)
        t=d.mean()/np.sqrt((1/(K*REPS)+1/9)*var) if var>0 else 0.0
        row.update({'Diff_vs_baseline':round(d.mean()*100,2),'Corrected_t':round(t,3),
                    'p':round(2*stats.t.sf(abs(t),K*REPS-1),3)})
    rows.append(row)
S=pd.DataFrame(rows); S.to_csv(TABLES/'repeated_cv.csv',index=False)

print(f'\nMean accuracy (%) over {REPS} repetitions of 10-fold CV, configurations fixed as in the main analysis:')
for row in rows:
    extra=(f"   vs baseline {row['Diff_vs_baseline']:+.2f} pts, corrected t = {row['Corrected_t']:+.3f}, p = {row['p']:.3f}"
           if 'p' in row else '')
    print(f"  {row['Config']:16s} mean {row['Mean_acc']:6.2f}  range {row['Min_acc']:6.2f}-{row['Max_acc']:6.2f}"
          f"  (fold seed 42: {row['Acc_fold_seed_42']:.2f}){extra}")
print('saved results/tables/repeated_cv.csv, results/tables/repeated_cv_perfold.csv')
