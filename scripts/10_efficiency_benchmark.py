"""Training time and inference time of the best configuration of every scenario.

Times depend on the computer and on what else is running, so this step is NOT part of the default
run (run_all.py runs it only with --timing). The values in the paper were measured in June 2026 on an
AMD Ryzen 7 8745HS laptop (8 cores, 24 GB RAM, no GPU).
Before measuring: plug in the charger, set Windows power mode to "Best performance", close other
programs and let the computer idle for a few minutes.

Training time  : whole pipeline (scaling + reduction/selection + classifier) fitted on the development
                 set; median of 5 runs.
Inference time : batch-amortized per-sample prediction time on the test set repeated 800 times;
                 median of 7 runs.
Input : results/tables/scenario_comparison.csv (accuracy column, written by notebooks/02_modeling.ipynb)
Output: results/tables/efficiency_benchmark.csv (replaces the file used in the paper)
"""
import warnings; warnings.filterwarnings('ignore')
import time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA, FactorAnalysis, KernelPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'gallstone_uci.csv'
TABLES = ROOT / 'results' / 'tables'

SEED=42; N_EST=50
df=pd.read_csv(DATA); TARGET='Gallstone Status'
X=df.drop(columns=[TARGET]); y=df[TARGET].values; Xv=X.values
X_tr,X_te,y_tr,y_te=train_test_split(Xv,y,test_size=0.20,stratify=y,random_state=SEED)
def mk_xgb(): return XGBClassifier(n_estimators=N_EST,random_state=SEED,eval_metric='logloss',n_jobs=-1)
def mk_rf():  return RandomForestClassifier(n_estimators=N_EST,random_state=SEED,n_jobs=-1)
def mk_lr():  return LogisticRegression(random_state=SEED,max_iter=2000)
def mk_svc(): return SVC(random_state=SEED,probability=True)

show=pd.read_csv(TABLES/'scenario_comparison.csv')
acc_map=dict(zip(show['Scenario'],show['Acc']))
def pipe_for(name):
    s=[('sc',StandardScaler())]
    if name=='Baseline (XGB)': s+=[('clf',mk_xgb())]
    elif name=='PCA (LR)': s+=[('rd',PCA(n_components=24,random_state=SEED)),('clf',mk_lr())]
    elif name=='LDA (SVC)': s+=[('rd',LDA(n_components=1)),('clf',mk_svc())]
    elif name=='Factor Analysis (LR)': s+=[('rd',FactorAnalysis(n_components=25,max_iter=200,random_state=SEED)),('clf',mk_lr())]
    elif name=='Kernel PCA (LR)': s+=[('rd',KernelPCA(n_components=37,kernel='rbf',random_state=SEED)),('clf',mk_lr())]
    elif name=='RFE (RF)': s+=[('rd',RFE(estimator=RandomForestClassifier(n_estimators=N_EST,random_state=SEED),n_features_to_select=6,step=2)),('clf',mk_rf())]
    elif name=='MDI (XGB)': s+=[('rd',SelectFromModel(RandomForestClassifier(n_estimators=100,random_state=SEED,n_jobs=-1),max_features=25,threshold=-np.inf)),('clf',mk_xgb())]
    return Pipeline(s)
# Train time (5-rep median). Inference: batch-amortized marginal cost (removes per-call framework overhead).
Xbig=np.ascontiguousarray(np.tile(X_te,(800,1)))
rows=[]
for name in acc_map:
    p=pipe_for(name); ft=[]
    for _ in range(5):
        t=time.perf_counter(); p.fit(X_tr,y_tr); ft.append((time.perf_counter()-t)*1000)
    p.predict(Xbig[:100])  # warmup
    it=[]
    for _ in range(7):
        t=time.perf_counter(); p.predict(Xbig); it.append((time.perf_counter()-t)/len(Xbig)*1e6)
    rows.append({'Scenario':name,'Accuracy':acc_map[name],'Train_ms':np.median(ft),'Inference_us_per_sample':np.median(it)})
cost=pd.DataFrame(rows).sort_values('Accuracy',ascending=False).reset_index(drop=True)
cost.to_csv(TABLES/'efficiency_benchmark.csv',index=False)
print('=== Computational cost (best configuration per scenario) ===')
print(cost.round(2).to_string(index=False))
