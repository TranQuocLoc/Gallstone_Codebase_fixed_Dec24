"""Screening threshold.

High-sensitivity decision threshold for MDI-25 + XGBoost, the final model of the first analysis.
The threshold is chosen on development-set out-of-fold probabilities, then applied once to the test set.
Rule: on a grid of 181 thresholds from 0.05 to 0.95, take the HIGHEST threshold whose development-set
sensitivity still reaches the target. Sensitivity can only fall as the threshold rises, so this is the
most specific threshold that meets the target. Result: target 85 % -> threshold 0.07, test sensitivity
93.8 %, specificity 40.6 %.
Printed values are saved by run_all.py in results/logs/06_screening_threshold.txt
"""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'gallstone_uci.csv'

SEED=42; NE=50
df=pd.read_csv(DATA); cols=[c for c in df.columns if c!='Gallstone Status']
y=df['Gallstone Status'].values; X=df[cols].values
X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
outer=StratifiedKFold(10,shuffle=True,random_state=SEED)
def xgb(): return XGBClassifier(n_estimators=NE,random_state=SEED,eval_metric='logloss',n_jobs=-1)
# development-set out-of-fold probabilities (MDI-25 ranking and XGBoost refitted inside each fold)
oof=np.zeros(len(y_tr))
for tr,va in outer.split(X_tr,y_tr):
    sc=StandardScaler().fit(X_tr[tr]); a=sc.transform(X_tr[tr]); b=sc.transform(X_tr[va])
    order=np.argsort(RandomForestClassifier(100,random_state=SEED,n_jobs=-1).fit(a,y_tr[tr]).feature_importances_)[::-1][:25]
    oof[va]=xgb().fit(a[:,order],y_tr[tr]).predict_proba(b[:,order])[:,1]
# test probabilities (MDI ranking on the full development set)
sc=StandardScaler().fit(X_tr)
order=np.argsort(RandomForestClassifier(100,random_state=SEED,n_jobs=-1).fit(sc.transform(X_tr),y_tr).feature_importances_)[::-1][:25]
proba_te=xgb().fit(sc.transform(X_tr)[:,order],y_tr).predict_proba(sc.transform(X_te)[:,order])[:,1]
def ss(yt,p,t):
    pred=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(yt,pred).ravel()
    return tp/(tp+fn)*100, tn/(tn+fp)*100, accuracy_score(yt,pred)*100
# highest grid threshold whose development-set sensitivity still reaches the target
for target in [0.85,0.90]:
    ts=np.linspace(0.05,0.95,181); best=None
    for t in ts:
        se=ss(y_tr,oof,t)[0]
        if se>=target*100: best=t
    if best is None:
        print(f'target sens>={target:.0%}: not reachable on the development-set predictions for thresholds >= 0.05')
        continue
    se,sp,ac=ss(y_te,proba_te,best)
    sed,spd,acd=ss(y_tr,oof,best)
    print(f'target sens>={target:.0%}: thr={best:.3f} | DEV se={sed:.1f} sp={spd:.1f} | TEST se={se:.1f} sp={sp:.1f} acc={ac:.1f}')
