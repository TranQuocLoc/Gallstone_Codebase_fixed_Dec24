"""Feature stability.

Selected features, and the stability of the selection across the 10 cross-validation folds.
  1) MDI-25: the 25 features of the final model (Random-Forest MDI ranking on the full development set),
     and in how many of the 10 folds each feature is in the top 25 when the ranking is recomputed
     inside the fold (same folds and settings as the scenario comparison).
  2) RFE-6: the 6 features kept by recursive feature elimination (Random Forest, 50 trees, step 2) on the
     full development set, and in how many of the 10 folds each feature is kept.
  3) Stability: Jaccard index between the subsets of two folds = shared features / features in either
     subset (1 = identical subsets, 0 = nothing in common), averaged over the 45 pairs of folds and
     compared with the value expected for subsets of the same size drawn at random.
The test set is not used. VIF values come from notebooks/01_eda.ipynb (results/tables/vif.csv).
Outputs: results/tables/selected_features.csv, results/tables/feature_stability.csv
Printed values are saved by run_all.py in results/logs/12_feature_stability.txt
"""
import warnings; warnings.filterwarnings('ignore')
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import hypergeom
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'gallstone_uci.csv'
TABLES = ROOT / 'results' / 'tables'; TABLES.mkdir(parents=True, exist_ok=True)

SEED=42; N_MDI=25; N_RFE=6
df=pd.read_csv(DATA); cols=[c for c in df.columns if c!='Gallstone Status']
y=df['Gallstone Status'].values; X=df[cols].values; p=len(cols)
X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
outer=StratifiedKFold(10,shuffle=True,random_state=SEED)

def mdi_rf(a,yy):   # Random Forest used for the MDI ranking (as in the scenario comparison)
    return RandomForestClassifier(100,random_state=SEED,n_jobs=-1).fit(a,yy)
def rfe_kept(a,yy): # RFE as in the scenario comparison; returns the indices of the kept features
    return set(np.flatnonzero(RFE(RandomForestClassifier(n_estimators=50,random_state=SEED),
                                  n_features_to_select=N_RFE,step=2).fit(a,yy).support_))

# selection inside each fold, from the fold's training part only
mdi_sets=[]; rfe_sets=[]
for tr,va in outer.split(X_tr,y_tr):
    a=StandardScaler().fit(X_tr[tr]).transform(X_tr[tr])
    mdi_sets.append(set(np.argsort(mdi_rf(a,y_tr[tr]).feature_importances_)[::-1][:N_MDI]))
    rfe_sets.append(rfe_kept(a,y_tr[tr]))

# final selection on the full development set
a=StandardScaler().fit(X_tr).transform(X_tr)
imp_full=mdi_rf(a,y_tr).feature_importances_
order_full=np.argsort(imp_full)[::-1]
rank=np.empty(p,int); rank[order_full]=np.arange(1,p+1)
rfe_full=rfe_kept(a,y_tr)

def jaccard(s,t): return len(s&t)/len(s|t)
def chance_jaccard(k):  # expected Jaccard of two subsets of k features drawn at random from p
    i=np.arange(k+1); return float(np.sum(hypergeom(p,k,k).pmf(i)*i/(2*k-i)))
freq_mdi=np.array([sum(j in s for s in mdi_sets) for j in range(p)])
freq_rfe=np.array([sum(j in s for s in rfe_sets) for j in range(p)])

rows=[]
for name,sets,k,freq in [(f'MDI top {N_MDI}',mdi_sets,N_MDI,freq_mdi),(f'RFE {N_RFE}',rfe_sets,N_RFE,freq_rfe)]:
    js=[jaccard(s,t) for s,t in combinations(sets,2)]
    rows.append({'Selector':name,'Subset_size':k,'Fold_pairs':len(js),'Mean_Jaccard':np.mean(js),
                 'Min_Jaccard':np.min(js),'Max_Jaccard':np.max(js),'Chance_Jaccard':chance_jaccard(k),
                 'Features_in_all_10_folds':int((freq==10).sum()),'Features_in_any_fold':int((freq>0).sum())})
stab=pd.DataFrame(rows)
stab.round(3).to_csv(TABLES/'feature_stability.csv',index=False)

vif=pd.read_csv(TABLES/'vif.csv').set_index('Feature')['VIF']
tab=pd.DataFrame({'Feature':cols,'MDI_rank':rank,'MDI_importance':imp_full,'In_MDI25':rank<=N_MDI,
                  'MDI25_folds':freq_mdi,'In_RFE6':[j in rfe_full for j in range(p)],'RFE6_folds':freq_rfe,
                  'VIF':[vif.get(c,np.nan) for c in cols]}).sort_values('MDI_rank')
tab.round({'MDI_importance':4,'VIF':1}).to_csv(TABLES/'selected_features.csv',index=False)

print('='*60); print('FEATURE-SELECTION STABILITY ACROSS THE 10 FOLDS'); print('='*60)
for r in rows:
    print(f"  {r['Selector']:11s} mean Jaccard = {r['Mean_Jaccard']:.3f} (range {r['Min_Jaccard']:.3f}-{r['Max_Jaccard']:.3f}, "
          f"{r['Fold_pairs']} pairs)   random subsets of the same size: {r['Chance_Jaccard']:.3f}")
    print(f"  {'':11s} features chosen in all 10 folds: {r['Features_in_all_10_folds']}   "
          f"in at least one fold: {r['Features_in_any_fold']}")
print('\n'+'='*60); print(f'FINAL MDI-{N_MDI} FEATURES (full development set) and folds in which each is in the top {N_MDI}'); print('='*60)
for _,r in tab[tab.In_MDI25].iterrows():
    print(f"  {r.MDI_rank:2d}. {r.Feature:45s} {r.MDI25_folds:2d}/10   VIF {r.VIF:6.1f}")
print(f'\n  Not selected ({p-N_MDI}):', ', '.join(tab[~tab.In_MDI25].Feature))
print('\n'+'='*60); print(f'FINAL RFE-{N_RFE} FEATURES (full development set) and folds in which each is kept'); print('='*60)
for _,r in tab[tab.In_RFE6].iterrows():
    print(f"  {r.Feature:45s} {r.RFE6_folds:2d}/10   MDI rank {r.MDI_rank:2d}")
