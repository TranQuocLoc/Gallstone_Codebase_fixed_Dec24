"""Calibration and decision curve of the final MDI-25 + XGBoost model on the held-out test set.

  1) Brier score = mean of (predicted probability - true outcome)^2. 0 is perfect; a model that always
     predicts 0.5 scores 0.25. 95 % bootstrap interval from 2000 resamples of the test set.
  2) Calibration (reliability) curve: the 64 test patients are sorted by predicted probability and split
     into 5 bins of equal size; in each bin the mean predicted probability is plotted against the
     observed fraction of patients with gallstones. A well-calibrated model lies on the diagonal.
  3) Decision curve analysis: net benefit of sending a patient to ultrasound when the predicted
     probability is at or above a threshold t, compared with ultrasound for all and for none:
         net benefit = TP/N - FP/N * t/(1-t)
     Net benefit depends on how common the disease is; in this test set half of the patients have
     gallstones, more than in a typical screening population.
The full-feature XGBoost baseline is computed for reference (saved and printed, not drawn).
Outputs: results/tables/brier_scores.csv, calibration_curve.csv, decision_curve.csv,
         results/figures/fig_calibration_dca.png
Printed values are saved by run_all.py in results/logs/13_calibration_decision_curve.txt
"""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, accuracy_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'gallstone_uci.csv'
TABLES = ROOT / 'results' / 'tables'; TABLES.mkdir(parents=True, exist_ok=True)
FIGURES = ROOT / 'results' / 'figures'; FIGURES.mkdir(parents=True, exist_ok=True)

SEED=42; NE=50; N_BINS=5
df=pd.read_csv(DATA); cols=[c for c in df.columns if c!='Gallstone Status']
y=df['Gallstone Status'].values; X=df[cols].values
X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
def xgb(): return XGBClassifier(n_estimators=NE,random_state=SEED,eval_metric='logloss',n_jobs=-1)

# final models, refitted on the full development set exactly as in scripts/05_tuning_and_statistics.py
sc=StandardScaler().fit(X_tr); a=sc.transform(X_tr); b=sc.transform(X_te)
sel25=np.argsort(RandomForestClassifier(100,random_state=SEED,n_jobs=-1).fit(a,y_tr).feature_importances_)[::-1][:25]
models={'MDI-25 XGBoost':xgb().fit(a[:,sel25],y_tr).predict_proba(b[:,sel25])[:,1],
        'Baseline XGBoost (38)':xgb().fit(a,y_tr).predict_proba(b)[:,1]}

print('='*60); print('CHECK: same models as in the paper (test set, threshold 0.5)'); print('='*60)
for m,pr in models.items():
    print(f'  {m:22s} acc={accuracy_score(y_te,(pr>=0.5).astype(int))*100:.2f}%  AUC={roc_auc_score(y_te,pr):.3f}')

print('\n'+'='*60); print('1) BRIER SCORE (test set, 95% bootstrap interval)'); print('='*60)
def brier_ci(yt,pr,B=2000):
    rng=np.random.RandomState(SEED); n=len(yt)
    vals=[np.mean((pr[ix]-yt[ix])**2) for ix in (rng.randint(0,n,n) for _ in range(B))]
    return np.percentile(vals,[2.5,97.5])
brier=[]
for m,pr in models.items():
    lo,hi=brier_ci(y_te,pr); bs=brier_score_loss(y_te,pr)
    brier.append({'Model':m,'Brier':bs,'CI_low':lo,'CI_high':hi})
    print(f'  {m:22s} Brier = {bs:.3f}  [95% CI {lo:.3f}-{hi:.3f}]')
print(f'  reference: always predicting 0.5 gives {np.mean((0.5-y_te)**2):.3f}')
pd.DataFrame(brier).round(4).to_csv(TABLES/'brier_scores.csv',index=False)

print('\n'+'='*60); print(f'2) CALIBRATION CURVE ({N_BINS} bins of equal size, test set)'); print('='*60)
cal=[]
for m,pr in models.items():
    frac,mean_p=calibration_curve(y_te,pr,n_bins=N_BINS,strategy='quantile')
    edges=np.percentile(pr,np.linspace(0,100,N_BINS+1)); counts=np.bincount(np.searchsorted(edges[1:-1],pr),minlength=N_BINS)
    counts=counts[counts>0]
    for i,(f_,p_,c_) in enumerate(zip(frac,mean_p,counts),1):
        cal.append({'Model':m,'Bin':i,'Patients':int(c_),'Mean_predicted':p_,'Observed_fraction':f_})
    print(f'  {m}')
    for r in cal:
        if r['Model']==m: print(f"    bin {r['Bin']}: {r['Patients']:2d} patients  predicted {r['Mean_predicted']:.2f}  observed {r['Observed_fraction']:.2f}")
cal=pd.DataFrame(cal); cal.round(4).to_csv(TABLES/'calibration_curve.csv',index=False)

print('\n'+'='*60); print('3) DECISION CURVE ANALYSIS (test set)'); print('='*60)
ts=np.round(np.arange(0.01,1.00,0.01),2); N=len(y_te); prev=y_te.mean()
def net_benefit(pr,t):
    pos=pr>=t; tp=np.sum(pos&(y_te==1)); fp=np.sum(pos&(y_te==0))
    return tp/N-fp/N*t/(1-t)
dca=pd.DataFrame({'Threshold':ts})
for m,pr in models.items(): dca[m]=[net_benefit(pr,t) for t in ts]
dca['Ultrasound for all']=prev-(1-prev)*ts/(1-ts); dca['Ultrasound for none']=0.0
dca.round(4).to_csv(TABLES/'decision_curve.csv',index=False)
print(f'  patients with gallstones in the test set: {prev*100:.0f}%')
def ranges(mask):  # contiguous threshold ranges where mask is True
    out=[]; start=None
    for t,ok in zip(ts,mask):
        if ok and start is None: start=t
        if not ok and start is not None: out.append((start,prev_t)); start=None
        prev_t=t
    if start is not None: out.append((start,ts[-1]))
    return ', '.join(f'{lo:.2f}' if lo==hi else f'{lo:.2f}-{hi:.2f}' for lo,hi in out) or 'none'
for m in models:
    better=(dca[m]>dca['Ultrasound for all'])&(dca[m]>0)
    print(f'  {m:22s} net benefit above both "all" and "none" for thresholds: {ranges(better)}')
for t in [0.07,0.50]:
    i=int(np.argmin(np.abs(ts-t)))
    print(f'  at t={t:.2f}: ' + '   '.join(f'{c} {dca.loc[i,c]:+.3f}' for c in ['MDI-25 XGBoost','Ultrasound for all','Ultrasound for none']))

# figure: calibration (left) and decision curve (right) of the MDI-25 XGBoost model
BLUE='#2B6CB0'; ORANGE='#DD6B20'; GREY='#4A5568'; LIGHT='#A0AEC0'
FT_LAB=15; FT_TIT=15; FT_TICK=13.2; FT_LEG=11.6
mdi='MDI-25 XGBoost'; cm=cal[cal.Model==mdi]; bs=brier[0]['Brier']
fig,(axL,axR)=plt.subplots(1,2,figsize=(9.4,4.3))
axL.plot([0,1],[0,1],'--',color=LIGHT,lw=1.3,label='Perfect calibration')
axL.plot(cm['Mean_predicted'],cm['Observed_fraction'],'-o',color=BLUE,lw=2.7,ms=9,mec='white',mew=1.4,
         label=f'MDI-XGBoost (Brier {bs:.3f})')
axL.set_xlim(0,1); axL.set_ylim(0,1)
axL.set_xlabel('Mean predicted probability',fontsize=FT_LAB); axL.set_ylabel('Observed fraction with gallstones',fontsize=FT_LAB)
axL.set_title('Calibration (test set)',fontsize=FT_TIT); axL.legend(fontsize=FT_LEG,loc='upper left'); axL.tick_params(labelsize=FT_TICK)
axR.plot(ts,dca[mdi],color=BLUE,lw=2.7,label='MDI-XGBoost')
axR.plot(ts,dca['Ultrasound for all'],color=ORANGE,lw=2.2,label='Ultrasound for all')
axR.plot(ts,dca['Ultrasound for none'],'--',color=GREY,lw=1.5,label='Ultrasound for none')
axR.set_xlim(0,1); axR.set_ylim(-0.15,0.55)
axR.set_xlabel('Threshold probability',fontsize=FT_LAB); axR.set_ylabel('Net benefit',fontsize=FT_LAB)
axR.set_title('Decision curve (test set)',fontsize=FT_TIT); axR.legend(fontsize=FT_LEG,loc='upper right'); axR.tick_params(labelsize=FT_TICK)
plt.tight_layout(); plt.savefig(FIGURES/'fig_calibration_dca.png',dpi=150,bbox_inches='tight'); plt.close()
print('\nsaved results/figures/fig_calibration_dca.png')
