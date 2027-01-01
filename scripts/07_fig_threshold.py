"""Threshold figure.

ROC curve with three operating points, and the sensitivity-specificity trade-off.
Operating points: default 0.50, Youden-optimal threshold and screening threshold (development-set
sensitivity >= 85 %), both chosen on development-set out-of-fold probabilities.
Output: results/figures/fig_threshold.png
"""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, confusion_matrix
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'gallstone_uci.csv'
FIGURES = ROOT / 'results' / 'figures'; FIGURES.mkdir(parents=True, exist_ok=True)

SEED=42; NE=50
df=pd.read_csv(DATA); cols=[c for c in df.columns if c!='Gallstone Status']
y=df['Gallstone Status'].values; X=df[cols].values
X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
outer=StratifiedKFold(10,shuffle=True,random_state=SEED)
def xgb(): return XGBClassifier(n_estimators=NE,random_state=SEED,eval_metric='logloss',n_jobs=-1)
oof=np.zeros(len(y_tr))
for tr,va in outer.split(X_tr,y_tr):
    sc=StandardScaler().fit(X_tr[tr]); a=sc.transform(X_tr[tr]); b=sc.transform(X_tr[va])
    order=np.argsort(RandomForestClassifier(100,random_state=SEED,n_jobs=-1).fit(a,y_tr[tr]).feature_importances_)[::-1][:25]
    oof[va]=xgb().fit(a[:,order],y_tr[tr]).predict_proba(b[:,order])[:,1]
fpr_d,tpr_d,thr_d=roc_curve(y_tr,oof); thr_youden=thr_d[np.argmax(tpr_d-fpr_d)]
ts=np.linspace(0.05,0.95,181); thr_screen=0.5
for t in ts:
    pred=(oof>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y_tr,pred).ravel()
    if tp/(tp+fn)>=0.85: thr_screen=t
sc=StandardScaler().fit(X_tr)
order=np.argsort(RandomForestClassifier(100,random_state=SEED,n_jobs=-1).fit(sc.transform(X_tr),y_tr).feature_importances_)[::-1][:25]
proba=xgb().fit(sc.transform(X_tr)[:,order],y_tr).predict_proba(sc.transform(X_te)[:,order])[:,1]
fpr,tpr,thr=roc_curve(y_te,proba)
def ss(t):
    pred=(proba>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y_te,pred).ravel()
    return tp/(tp+fn), tn/(tn+fp)
pts=[(0.50,'Default 0.50','#4A5568'),(thr_youden,f'Youden {thr_youden:.2f}','#2F855A'),(thr_screen,f'Screening {thr_screen:.2f}','#DD6B20')]
FT_LAB=15; FT_TIT=15; FT_TICK=13.2; FT_LGL=11.2; FT_LGR=12.6
fig,(axL,axR)=plt.subplots(1,2,figsize=(9.4,4.3))
axL.plot(fpr,tpr,color='#2B6CB0',lw=2.7,label='ROC (test)')
axL.plot([0,1],[0,1],'--',color='#A0AEC0',lw=1.3)
for t,lab,c in pts:
    se,sp=ss(t); axL.scatter(1-sp,se,color=c,s=115,zorder=5,edgecolor='white',linewidth=1.4,label=f'{lab}: Se {se*100:.0f}/Sp {sp*100:.0f}')
axL.set_xlabel('1 - Specificity',fontsize=FT_LAB); axL.set_ylabel('Sensitivity',fontsize=FT_LAB)
axL.set_title('ROC and operating points',fontsize=FT_TIT); axL.legend(fontsize=FT_LGL,loc='lower right'); axL.tick_params(labelsize=FT_TICK)
grid=np.linspace(0.02,0.98,200); se_=[];sp_=[]
for t in grid:
    s1,s2=ss(t); se_.append(s1*100); sp_.append(s2*100)
axR.plot(grid,se_,color='#DD6B20',lw=2.7,label='Sensitivity')
axR.plot(grid,sp_,color='#2B6CB0',lw=2.7,label='Specificity')
for t,lab,c in pts: axR.axvline(t,color=c,ls=':',lw=1.8)
axR.set_xlabel('Decision threshold',fontsize=FT_LAB); axR.set_ylabel('Percentage (%)',fontsize=FT_LAB)
axR.set_title('Sensitivity-specificity trade-off',fontsize=FT_TIT); axR.legend(fontsize=FT_LGR,loc='center right'); axR.tick_params(labelsize=FT_TICK)
plt.tight_layout(); plt.savefig(FIGURES/'fig_threshold.png',dpi=150,bbox_inches='tight'); plt.close()
print('saved results/figures/fig_threshold.png')
