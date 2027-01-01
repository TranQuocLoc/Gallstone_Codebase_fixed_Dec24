"""Limits of compression.

The reason PCA needs many components on these data, and the influence of one set of folds on the ranking.
  1) What PCA keeps. In the training part of each of the 10 folds (seed 42), the share of each variable's
     variance that the first m components reproduce (its communality) is computed and averaged over the
     folds. It is reported for C-reactive protein and vitamin D (the two strongest predictors), as the
     median of the variables with VIF > 10 (the redundant ones, results/tables/vif.csv), and for all
     variables together (explained variance).
  2) Direct check. If PCA is weak because it leaves those two variables behind, giving them back should
     restore the accuracy. Logistic regression is fitted on
        (a) m principal components of all 38 variables,
        (b) m principal components of the other 36 variables plus the two variables themselves,
        (c) the two variables alone,
     on the same ten fold assignments as scripts/14_repeated_cv.py (seeds 42, 1, ..., 9). Scaling and PCA
     are fitted on the training part of each fold only. The difference (b) - (a) has a 95 % interval
     from the corrected repeated-CV variance (Nadeau and Bengio 2003). The two variables are named here
     because the selection step already pointed to them, so this is an explanation of the PCA result and
     not an estimate of how well a new model would perform.
  3) Influence of the folds. From repeated_cv_perfold.csv: lowest and highest accuracy of each
     configuration over the ten fold assignments, the same for its difference from the baseline, and how
     often each configuration ranks first.
Development set only; the test set is not used.
Outputs: results/tables/pca_retained_variance.csv, pca_two_variables_check.csv, fold_assignment_spread.csv
Printed values are saved by run_all.py in results/logs/16_limits_of_compression.txt
"""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'gallstone_uci.csv'
TABLES = ROOT / 'results' / 'tables'

SEED=42; K=10; SEEDS=[42]+list(range(1,10)); SIZES=[5,10,15,20,24]
df=pd.read_csv(DATA); cols=[c for c in df.columns if c!='Gallstone Status']
y=df['Gallstone Status'].values; X=df[cols].values.astype(float)
X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
crp=next(i for i,c in enumerate(cols) if c.startswith('C-Reactive')); vit=cols.index('Vitamin D')
vif=pd.read_csv(TABLES/'vif.csv').set_index('Feature')['VIF']
redundant=[cols.index(c) for c in vif.index[vif>10]]

print('1) SHARE OF VARIANCE KEPT BY THE FIRST m PRINCIPAL COMPONENTS (training parts, mean of 10 folds, %)')
keep=[]; total=[]
for tr,_ in StratifiedKFold(K,shuffle=True,random_state=SEED).split(X_tr,y_tr):
    a=StandardScaler().fit_transform(X_tr[tr]); p=PCA().fit(a)
    load=p.components_.T*np.sqrt(p.explained_variance_)
    keep.append(np.cumsum(load**2,axis=1)/a.var(0,ddof=1)[:,None]); total.append(np.cumsum(p.explained_variance_ratio_))
keep=np.mean(keep,axis=0)*100; total=np.mean(total,axis=0)*100
R=pd.DataFrame({'m':np.arange(1,len(cols)+1),'All_variables':total,'CRP':keep[crp],'Vitamin_D':keep[vit],
                'Median_VIF_above_10':np.median(keep[redundant],axis=0)}).round(1)
R.to_csv(TABLES/'pca_retained_variance.csv',index=False)
print(R[R.m.isin(SIZES)].to_string(index=False)); print(f'  variables with VIF > 10: {len(redundant)};  VIF of CRP {vif[cols[crp]]:.1f}, vitamin D {vif["Vitamin D"]:.1f}')

print('\n2) GIVING CRP AND VITAMIN D BACK TO PCA (logistic regression, ten fold assignments, accuracy in %)')
rest=[i for i in range(len(cols)) if i not in (crp,vit)]; two=[crp,vit]
def lr(a,b,ya,yb): return (LogisticRegression(random_state=SEED,max_iter=2000).fit(a,ya).predict(b)==yb).mean()*100
rec=[]
for s in SEEDS:
    for f,(tr,va) in enumerate(StratifiedKFold(K,shuffle=True,random_state=s).split(X_tr,y_tr)):
        sc=StandardScaler().fit(X_tr[tr]); a,b=sc.transform(X_tr[tr]),sc.transform(X_tr[va]); ya,yb=y_tr[tr],y_tr[va]
        row={'two variables alone':lr(a[:,two],b[:,two],ya,yb)}
        for m in SIZES:
            p=PCA(m,random_state=SEED).fit(a); q=PCA(m,random_state=SEED).fit(a[:,rest])
            row[f'PCA {m}']=lr(p.transform(a),p.transform(b),ya,yb)
            row[f'PCA {m} + two']=lr(np.c_[q.transform(a[:,rest]),a[:,two]],np.c_[q.transform(b[:,rest]),b[:,two]],ya,yb)
        rec.append(row)
A=pd.DataFrame(rec); n=len(A); out=[]
print(f"  CRP and vitamin D alone: {A['two variables alone'].mean():.1f}")
for m in SIZES:
    d=A[f'PCA {m} + two']-A[f'PCA {m}']; se=np.sqrt((1/n+1/(K-1))*d.var(ddof=1)); h=stats.t.ppf(0.975,n-1)*se
    out.append({'m':m,'PCA':A[f'PCA {m}'].mean(),'PCA_plus_two':A[f'PCA {m} + two'].mean(),'Difference':d.mean(),
                'CI_low':d.mean()-h,'CI_high':d.mean()+h,'p':2*stats.t.sf(abs(d.mean()/se),n-1)})
    o=out[-1]; print(f"  m = {m:2d}: PCA {o['PCA']:.1f}   PCA of the other 36 + the two {o['PCA_plus_two']:.1f}   "
                     f"difference {o['Difference']:+.1f} [{o['CI_low']:+.1f} to {o['CI_high']:+.1f}]   p = {o['p']:.4f}")
out.append({'m':0,'PCA':np.nan,'PCA_plus_two':A['two variables alone'].mean()})
pd.DataFrame(out).round(4).to_csv(TABLES/'pca_two_variables_check.csv',index=False)

print('\n3) HOW FAR ONE SET OF FOLDS DECIDES THE RESULT (ten fold assignments, configurations fixed)')
W=pd.read_csv(TABLES/'repeated_cv_perfold.csv').groupby(['config','fold_seed'])['acc'].mean().unstack()*100
B=W.loc['Baseline (XGB)']; first=W.idxmax().value_counts()
S=pd.DataFrame({'Config':W.index,'Min_acc':W.min(axis=1).values,'Max_acc':W.max(axis=1).values,
                'Spread':(W.max(axis=1)-W.min(axis=1)).values,'Min_diff':(W-B).min(axis=1).values,
                'Max_diff':(W-B).max(axis=1).values,'Times_first':[int(first.get(c,0)) for c in W.index]}).round(2)
S.to_csv(TABLES/'fold_assignment_spread.csv',index=False); print(S.to_string(index=False))
