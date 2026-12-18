"""Does the result depend on which classifier is paired with each strategy?

In the main comparison every strategy is paired with one classifier. Here the four compression and the two
selection methods are each combined with all six classifiers of script 03, on the same development set, the
same folds and the same sizes as script 04 (PCA, FA, KPCA, MDI: 1..38; RFE: 11 sizes; LDA: 1 component), with
scaling, reduction and selection fitted on the training part of each fold only. The test set is not used.
  1) Original folds (seed 42): best accuracy of every method-classifier pair and the size m that gives it
     (smallest m if several tie), the rule used for the scenario table.
  2) For every classifier, the best selection method minus the best compression method, with the method and the
     size fixed as chosen in 1) and evaluated on ten fold assignments (seeds of script 14): mean difference with
     the 95 % interval of the corrected repeated k-fold t-test (Nadeau and Bengio 2003), df = 99.
  3) The same comparison when method and size are chosen again in every fold assignment: how often selection
     is ahead, level or behind.
  4) Small sizes only (m <= 10, the limit already used in the paper for PCA, FA and KPCA): the best selected
     subset minus the best set of components of the three methods that do not use the class labels, with the
     interval of part 2 and the counts of part 3. LDA has a single size and uses the labels, so it is not included.
Accuracies are the best over many sizes and therefore optimistic. Compression is tried at more sizes (115) than
selection (49), so the search itself does not favor selection.
Every row is kept, including those where compression is ahead.
Outputs: results/tables/classifier_grid.csv, classifier_grid_differences.csv, classifier_grid_small_sizes.csv,
         classifier_grid_perfold.csv.gz
Printed values are saved by run_all.py in results/logs/17_classifier_grid.txt
"""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FactorAnalysis, KernelPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'gallstone_uci.csv'
TABLES = ROOT / 'results' / 'tables'; TABLES.mkdir(parents=True, exist_ok=True)

SEED=42; NE=50; K=10; REPS=10
df=pd.read_csv(DATA); cols=[c for c in df.columns if c!='Gallstone Status']
y=df['Gallstone Status'].values; X=df[cols].values.astype(float); P=len(cols)
X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)

# one fold per CPU core, so every model runs on a single thread (the predictions do not depend on this)
CLF={'XGBoost':lambda:XGBClassifier(n_estimators=NE,random_state=SEED,eval_metric='logloss',n_jobs=1),
     'LightGBM':lambda:LGBMClassifier(n_estimators=NE,random_state=SEED,n_jobs=1,verbose=-1),
     'Random Forest':lambda:RandomForestClassifier(n_estimators=NE,random_state=SEED,n_jobs=1),
     'Logistic Regression':lambda:LogisticRegression(random_state=SEED,max_iter=2000),
     'SVC':lambda:SVC(random_state=SEED),
     'KNN':lambda:KNeighborsClassifier()}
REDUCER={'PCA':lambda k:PCA(n_components=k,random_state=SEED),
         'KPCA':lambda k:KernelPCA(n_components=k,kernel='rbf',random_state=SEED),
         'LDA':lambda k:LDA(n_components=k),
         'FA':lambda k:FactorAnalysis(n_components=k,max_iter=200,random_state=SEED)}
FULL=list(range(1,P+1)); RFE_GRID=[2,4,6,8,10,12,16,20,26,32,P]
GRID={'PCA':FULL,'KPCA':FULL,'LDA':[1],'FA':FULL,'MDI':FULL,'RFE':RFE_GRID}
COMPRESSION=['PCA','KPCA','LDA','FA']; SELECTION=['MDI','RFE']; METHODS=['Baseline']+COMPRESSION+SELECTION

def one_fold(s,f,tr,va):
    warnings.filterwarnings('ignore')       # the setting above does not reach the worker processes
    sc=StandardScaler().fit(X_tr[tr]); a,b=sc.transform(X_tr[tr]),sc.transform(X_tr[va]); ytr,yva=y_tr[tr],y_tr[va]
    rec=[]
    def score(method,n,a2,b2):
        for c,make in CLF.items(): rec.append((s,f,method,c,n,float((make().fit(a2,ytr).predict(b2)==yva).mean())))
    score('Baseline',P,a,b)
    for m in COMPRESSION:
        for n in GRID[m]:
            rd=REDUCER[m](n)
            try: a2=rd.fit_transform(a,ytr); b2=rd.transform(b)
            except Exception: continue          # as in script 04: a size that cannot be fitted is skipped
            score(m,n,a2,b2)
    order=np.argsort(RandomForestClassifier(100,random_state=SEED,n_jobs=1).fit(a,ytr).feature_importances_)[::-1]
    for n in GRID['MDI']: score('MDI',n,a[:,order[:n]],b[:,order[:n]])
    for n in GRID['RFE']:
        sel=RFE(RandomForestClassifier(n_estimators=NE,random_state=SEED),n_features_to_select=n,step=2).fit(a,ytr)
        score('RFE',n,sel.transform(a),sel.transform(b))
    return rec

seeds=[SEED]+[s for s in range(1,100) if s!=SEED][:REPS-1]
jobs=[(s,f,tr,va) for s in seeds for f,(tr,va) in enumerate(StratifiedKFold(K,shuffle=True,random_state=s).split(X_tr,y_tr))]
res=Parallel(n_jobs=-2)(delayed(one_fold)(*j) for j in jobs)
R=pd.DataFrame([r for block in res for r in block],columns=['fold_seed','fold','method','classifier','m','acc'])
R.to_csv(TABLES/'classifier_grid_perfold.csv.gz',index=False,compression={'method':'gzip','mtime':0})
n_ok=R.groupby(['fold_seed','method','classifier','m']).acc.count()
assert (n_ok==K).all(),'a size is missing in some folds'

M=R.groupby(['fold_seed','method','classifier','m']).acc.mean().mul(100).round(10).reset_index()
def best(seed):
    """Best size of every method-classifier pair for one fold assignment (smallest m if tied)."""
    q=M[M.fold_seed==seed].sort_values(['method','classifier','acc','m'],ascending=[True,True,False,True])
    return q.drop_duplicates(['method','classifier']).set_index(['classifier','method'])
B0=best(SEED)

print('1) BEST ACCURACY (%) OF EVERY PAIR ON THE ORIGINAL FOLDS, size m in parentheses')
sd=R[R.fold_seed==SEED].groupby(['classifier','method','m']).acc.std(ddof=0).mul(100)
out=B0.reset_index()[['classifier','method','m','acc']]
out['sd']=[sd[(r.classifier,r.method,r.m)] for r in out.itertuples()]
out.round(4).to_csv(TABLES/'classifier_grid.csv',index=False)
show=pd.DataFrame({m:[f'{B0.acc[(c,m)]:.2f} ({B0.m[(c,m)]})' for c in CLF] for m in METHODS},index=list(CLF))
print(show.to_string())

def per_fold(c,m,n,only=None):
    q=R[(R.classifier==c)&(R.method==m)&(R.m==n)]
    if only is not None: q=q[q.fold_seed==only]
    return q.sort_values(['fold_seed','fold']).acc.values*100
def interval(d):
    n=len(d); se=np.sqrt((1/n+1/(K-1))*d.var(ddof=1)); h=stats.t.ppf(0.975,n-1)*se
    return d.mean(),d.mean()-h,d.mean()+h,2*stats.t.sf(abs(d.mean()/se),n-1)
def top(B,c,group): return max(group,key=lambda m:B.acc[(c,m)])

print('\n2) BEST SELECTION MINUS BEST COMPRESSION, method and size fixed from part 1 (percentage points)')
rows=[]
for c in CLF:
    s,k=top(B0,c,SELECTION),top(B0,c,COMPRESSION); ns,nk=B0.m[(c,s)],B0.m[(c,k)]
    d0=interval(per_fold(c,s,ns,SEED)-per_fold(c,k,nk,SEED)); d=interval(per_fold(c,s,ns)-per_fold(c,k,nk))
    rows.append({'classifier':c,'selection':f'{s}-{ns}','compression':f'{k}-{nk}',
                 'original_diff':d0[0],'original_low':d0[1],'original_high':d0[2],'original_p':d0[3],
                 'repeated_diff':d[0],'repeated_low':d[1],'repeated_high':d[2],'repeated_p':d[3]})
D=pd.DataFrame(rows)

print(D.round(2).to_string(index=False))

print('\n3) METHOD AND SIZE CHOSEN AGAIN IN EVERY FOLD ASSIGNMENT')
cnt={c:[0,0,0] for c in CLF}; gaps={c:[] for c in CLF}; means=[]
for s in seeds:
    B=best(s)
    for c in CLF:
        g=max(B.acc[(c,m)] for m in SELECTION)-max(B.acc[(c,m)] for m in COMPRESSION)
        gaps[c].append(g); cnt[c][0 if g>1e-9 else 2 if g<-1e-9 else 1]+=1
        means.append({'classifier':c,**{m:B.acc[(c,m)] for m in METHODS}})
D['ahead'],D['level'],D['behind']=zip(*[cnt[c] for c in CLF]); D['mean_gap_rechosen']=[np.mean(gaps[c]) for c in CLF]
D.round(4).to_csv(TABLES/'classifier_grid_differences.csv',index=False)
print(D[['classifier','ahead','level','behind','mean_gap_rechosen']].round(2).to_string(index=False))
print('\n  mean over the ten fold assignments of the best accuracy of every pair (%):')
print(pd.DataFrame(means).groupby('classifier').mean().loc[list(CLF)].round(2).to_string())
g=M[(M.fold_seed==SEED)&M.method.isin(COMPRESSION)]; b=B0.acc[('XGBoost','Baseline')]
print(f'\n  best compression pair on the original folds: {g.acc.max():.2f}; XGBoost baseline: {b:.2f}')

print('\n4) SMALL SIZES ONLY (m <= 10): BEST SELECTED SUBSET MINUS BEST UNSUPERVISED COMPONENTS (percentage points)')
UNSUP=['PCA','KPCA','FA']; small=M[M.m<=10]; rows=[]
def best_small(s,c,group):
    q=small[(small.fold_seed==s)&(small.classifier==c)&small.method.isin(group)]
    return q.sort_values(['acc','m'],ascending=[False,True]).iloc[0]
for c in CLF:
    s,k=best_small(SEED,c,SELECTION),best_small(SEED,c,UNSUP)
    d=interval(per_fold(c,s.method,s.m)-per_fold(c,k.method,k.m))
    gaps=[best_small(r,c,SELECTION).acc-best_small(r,c,UNSUP).acc for r in seeds]
    rows.append({'classifier':c,'selection':f'{s.method}-{s.m}','selection_acc':s.acc,'components':f'{k.method}-{k.m}',
                 'components_acc':k.acc,'repeated_diff':d[0],'repeated_low':d[1],'repeated_high':d[2],'repeated_p':d[3],
                 'ahead':sum(g>1e-9 for g in gaps),'behind':sum(g<-1e-9 for g in gaps),'min_gap_rechosen':min(gaps)})
S=pd.DataFrame(rows); S.round(4).to_csv(TABLES/'classifier_grid_small_sizes.csv',index=False)
print(S.round(2).to_string(index=False))
print(f'  original folds: components at most {S.components_acc.max():.2f}, selected subsets at least {S.selection_acc.min():.2f}')
print('saved results/tables/classifier_grid.csv, classifier_grid_differences.csv, classifier_grid_small_sizes.csv,'
      ' classifier_grid_perfold.csv.gz')
