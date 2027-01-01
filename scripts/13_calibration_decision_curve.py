"""Calibration and decision curve.

MDI-25 + XGBoost, the final model of the first analysis, on the held-out test set.
  1) Brier score = mean of (predicted probability - true outcome)^2. 0 is perfect; a model that always
     predicts 0.5 scores 0.25. It reflects both how well the model separates the two groups and how
     well its probabilities are calibrated. 95 % bootstrap interval from 2000 resamples of the test set.
  2) Calibration (reliability) curve: the 64 test patients are sorted by predicted probability and split
     into 5 bins of equal size (12-13 patients each); in each bin the mean predicted probability is
     plotted against the observed fraction of patients with gallstones, with a 95 % Wilson interval.
     A well-calibrated model lies on the diagonal. With only 64 test patients, more bins would leave
     too few patients per bin (10 bins: 6-7 patients, so one patient moves a point by about 15
     percentage points).
  3) Calibration intercept and slope, which need no bins: logistic regression of the true outcome on
     the log-odds of the predicted probability. The ideal values are intercept 0 and slope 1. A slope
     below 1 means that the predicted probabilities are too extreme (too close to 0 and 1). The
     intercept is fitted with the slope fixed at 1; it is above 0 when the model underestimates the
     risk on average. 95 % intervals from the logistic regression (Wald).
  4) Recalibration, fitted without the test set. The model is refitted inside the same 10 folds of the
     development set as in scripts/06 (scaler, MDI ranking and XGBoost fitted on 9 folds, the 10th fold
     predicted). The logistic regression of the outcome on the log-odds of these out-of-fold
     probabilities gives the correction  logit(p_new) = a + b * logit(p),  which is applied unchanged
     to the test probabilities of the final model. It keeps the order of the patients, so the AUC does
     not change. This only checks whether the probabilities can be corrected: the model itself,
     its test results and the decision curve below use the original probabilities.
  5) Decision curve analysis: net benefit of sending a patient to ultrasound when the predicted
     probability is at or above a threshold t, compared with ultrasound for all and for none:
         net benefit = TP/N - FP/N * t/(1-t)
     One unnecessary scan weighs t/(1-t) detected cases; read the other way, (1-t)/t unnecessary scans
     are accepted per case found, so t = 0.2 means accepting 4. The figure shows t up to 0.5: a higher
     threshold would count one unnecessary ultrasound as worse than one missed case, which does not fit
     a cheap and harmless test, and above t = 0.8 at most two healthy patients are referred, so the curve
     jumps whenever one of them crosses the threshold (at t = 0.95 one false positive outweighs 19
     detected cases). decision_curve.csv and the printout keep all thresholds from 0.01 to 0.99.
     Net benefit depends on how common the disease is; in this test set half of the patients have
     gallstones, more than in a typical screening population.
The full-feature XGBoost baseline and the recalibrated probabilities (item 4) are computed for reference
(saved and printed, not drawn).
Outputs: results/tables/brier_scores.csv, calibration_curve.csv, calibration_metrics.csv,
         decision_curve.csv, results/figures/fig_calibration_dca.png
Printed values are saved by run_all.py in results/logs/13_calibration_decision_curve.txt
"""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.special import logit, expit
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold, train_test_split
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
mdi='MDI-25 XGBoost'; rec='MDI-25 XGBoost recalibrated'

print('='*60); print('CHECK: same models as in script 05 (test set, threshold 0.5)'); print('='*60)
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

print('\n'+'='*60); print(f'2) CALIBRATION CURVE ({N_BINS} bins of equal size, test set, 95% Wilson interval)'); print('='*60)
def bin_rows(m,pr):
    frac,mean_p=calibration_curve(y_te,pr,n_bins=N_BINS,strategy='quantile')
    edges=np.percentile(pr,np.linspace(0,100,N_BINS+1)); ids=np.searchsorted(edges[1:-1],pr)  # same bins as calibration_curve
    rows=[]
    for i,k in enumerate(np.unique(ids)):
        n_k=int(np.sum(ids==k)); g_k=int(np.sum(y_te[ids==k])); ci=binomtest(g_k,n_k).proportion_ci(method='wilson')
        assert np.isclose(g_k/n_k,frac[i]) and np.isclose(pr[ids==k].mean(),mean_p[i])
        rows.append({'Model':m,'Bin':i+1,'Patients':n_k,'Mean_predicted':mean_p[i],'Observed_fraction':frac[i],
                     'With_gallstones':g_k,'CI_low':ci.low,'CI_high':ci.high})
    print(f'  {m}')
    for r in rows:
        print(f"    bin {r['Bin']}: {r['With_gallstones']:2d} of {r['Patients']:2d} patients with gallstones   "
              f"predicted {r['Mean_predicted']:.2f}  observed {r['Observed_fraction']:.2f} [{r['CI_low']:.2f}-{r['CI_high']:.2f}]")
    return rows
cal=[]
for m,pr in models.items(): cal+=bin_rows(m,pr)

print('\n'+'='*60); print('3) CALIBRATION INTERCEPT AND SLOPE (test set, 95% Wald interval)'); print('='*60)
def log_odds(pr): return logit(np.clip(pr,1e-6,1-1e-6))
def calibration_fit(yt,pr):
    itc=sm.GLM(yt,np.ones((len(pr),1)),family=sm.families.Binomial(),offset=log_odds(pr)).fit()   # slope fixed at 1
    fit=sm.GLM(yt,sm.add_constant(log_odds(pr)),family=sm.families.Binomial()).fit()             # intercept and slope
    return itc,fit
calib=[]; fitted_line={}
def add_calib(m,data,itc,fit):
    for measure,res,j in [('Calibration intercept',itc,0),('Calibration slope',fit,1)]:
        lo,hi=res.conf_int()[j]
        calib.append({'Model':m,'Data':data,'Measure':measure,'Value':res.params[j],'CI_low':lo,'CI_high':hi})
def fmt(itc,fit):
    return (f'intercept {itc.params[0]:+.2f} [{itc.conf_int()[0][0]:+.2f} to {itc.conf_int()[0][1]:+.2f}]   '
            f'slope {fit.params[1]:.2f} [{fit.conf_int()[1][0]:.2f}-{fit.conf_int()[1][1]:.2f}]')
for m,pr in models.items():
    itc,fit=calibration_fit(y_te,pr); add_calib(m,'test',itc,fit)
    fitted_line[m]=fit.params   # drawn in the figure
    print(f'  {m:22s} {fmt(itc,fit)}')
    print(f'  {"":22s} predicted probabilities {pr.min():.3f}-{pr.max():.3f}, mean {pr.mean():.2f} '
          f'(observed fraction with gallstones {y_te.mean():.2f})')
print('  ideal: intercept 0 and slope 1; a slope below 1 means the predicted probabilities are too extreme')

print('\n'+'='*60); print('4) RECALIBRATION (fitted on development-set out-of-fold predictions, applied to the test set)'); print('='*60)
oof=np.zeros(len(y_tr))
for tr,va in StratifiedKFold(10,shuffle=True,random_state=SEED).split(X_tr,y_tr):   # same folds and steps as scripts/06
    sc_f=StandardScaler().fit(X_tr[tr]); a_f=sc_f.transform(X_tr[tr]); b_f=sc_f.transform(X_tr[va])
    order=np.argsort(RandomForestClassifier(100,random_state=SEED,n_jobs=-1).fit(a_f,y_tr[tr]).feature_importances_)[::-1][:25]
    oof[va]=xgb().fit(a_f[:,order],y_tr[tr]).predict_proba(b_f[:,order])[:,1]
itc,fit=calibration_fit(y_tr,oof); add_calib(mdi,'development (out-of-fold)',itc,fit)
print(f'  development set, out-of-fold ({len(y_tr)} patients): {fmt(itc,fit)}')
a_rc,b_rc=fit.params   # the development-set calibration line is the correction
print(f'  correction fitted on these predictions: logit(p_new) = {a_rc:+.3f} + {b_rc:.3f} * logit(p)')
p_rec=expit(a_rc+b_rc*log_odds(models[mdi]))
itc,fit=calibration_fit(y_te,p_rec); add_calib(rec,'test',itc,fit); fitted_line[rec]=fit.params
print(f'  test set after the correction:            {fmt(itc,fit)}')
lo,hi=brier_ci(y_te,p_rec); bs=brier_score_loss(y_te,p_rec)
calib.append({'Model':rec,'Data':'test','Measure':'Brier score','Value':bs,'CI_low':lo,'CI_high':hi})
print(f'  Brier {bs:.3f} [95% CI {lo:.3f}-{hi:.3f}] (before {brier[0]["Brier"]:.3f});  '
      f'AUC {roc_auc_score(y_te,p_rec):.3f} (before {roc_auc_score(y_te,models[mdi]):.3f}, unchanged because the order of patients is kept)')
print(f'  predicted probabilities after the correction {p_rec.min():.3f}-{p_rec.max():.3f}')
cal+=bin_rows(rec,p_rec)
cal=pd.DataFrame(cal); cal.round(4).to_csv(TABLES/'calibration_curve.csv',index=False)
calib=pd.DataFrame(calib); calib.round(4).to_csv(TABLES/'calibration_metrics.csv',index=False)

print('\n'+'='*60); print('5) DECISION CURVE ANALYSIS (test set)'); print('='*60)
ts=np.round(np.arange(0.01,1.00,0.01),2); N=len(y_te); prev=y_te.mean()
def net_benefit(pr,t):
    pos=pr>=t; tp=np.sum(pos&(y_te==1)); fp=np.sum(pos&(y_te==0))
    return tp/N-fp/N*t/(1-t)
dca=pd.DataFrame({'Threshold':ts})
for m,pr in models.items(): dca[m]=[net_benefit(pr,t) for t in ts]
dca['Ultrasound for all']=prev-(1-prev)*ts/(1-ts); dca['Ultrasound for none']=0.0
dca.round(4).to_csv(TABLES/'decision_curve.csv',index=False)
print(f'  patients with gallstones in the test set: {prev*100:.0f}%')
def ranges(tv,mask):  # contiguous threshold ranges where mask is True
    out=[]; start=None
    for t,ok in zip(tv,mask):
        if ok and start is None: start=t
        if not ok and start is not None: out.append((start,prev_t)); start=None
        prev_t=t
    if start is not None: out.append((start,tv[-1]))
    return ', '.join(f'{lo:.2f}' if lo==hi else f'{lo:.2f}-{hi:.2f}' for lo,hi in out) or 'none'
drawn=ts<=0.5
for m in models:
    better=((dca[m]>dca['Ultrasound for all'])&(dca[m]>0)).values
    print(f'  {m:22s} net benefit above both "all" and "none" for thresholds 0.01-0.50 (drawn): {ranges(ts[drawn],better[drawn])}')
    print(f'  {"":22s} and 0.51-0.99 (not drawn): {ranges(ts[~drawn],better[~drawn])}')
for t in [0.07,0.50]:
    i=int(np.argmin(np.abs(ts-t)))
    print(f'  at t={t:.2f}: ' + '   '.join(f'{c} {dca.loc[i,c]:+.3f}' for c in [mdi,'Ultrasound for all','Ultrasound for none']))

# figure, drawn at print size (7.14 in = full page width): (a) calibration of the MDI-25 XGBoost
# probabilities on the test set, (b) decision curve. The panels are placed by hand so that they line up
# exactly; all sizes below are in inches.
BLUE='#2B6CB0'; GREY='#4A5568'; MID='#718096'; LIGHT='#A0AEC0'
style={'font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
       'legend.fontsize':7,'axes.linewidth':0.7,'xtick.major.width':0.7,'ytick.major.width':0.7}
W,L,S,G,R,B,T=7.14,0.56,2.10,0.66,0.16,0.92,0.26   # width, left margin, panel height, gap, right margin, bottom, top
WB=W-L-S-G-R; H=B+S+T                                # (a) is S x S, (b) is WB x S
def box(x,w): return [x/W,B/H,w/W,S/H]
ticks=[0,0.25,0.5,0.75,1]; tick_labels=['0','0.25','0.5','0.75','1']
with plt.rc_context(style):
    fig=plt.figure(figsize=(W,H))
    axA=fig.add_axes(box(L,S)); axB=fig.add_axes(box(L+S+G,WB))
    p_mdi=models[mdi]; cm=cal[cal.Model==mdi]; c0,c1=fitted_line[mdi]
    slope=calib[(calib.Model==mdi)&(calib.Data=='test')&(calib.Measure=='Calibration slope')].Value.iloc[0]
    axA.plot([0,1],[0,1],'--',color=LIGHT,lw=0.9,label='Ideal')
    grid=np.linspace(p_mdi.min(),p_mdi.max(),400)   # fitted curve drawn only over the range of the predictions
    axA.plot(grid,expit(c0+c1*logit(grid)),color=BLUE,lw=1.5,label='Logistic fit')
    axA.errorbar(cm['Mean_predicted'],cm['Observed_fraction'],
                 yerr=[cm['Observed_fraction']-cm['CI_low'],cm['CI_high']-cm['Observed_fraction']],
                 fmt='o',color=BLUE,ms=4.6,mec='white',mew=0.7,elinewidth=0.9,capsize=1.8,label='Bins (95% CI)')
    axA.text(0.05,0.95,f'Calibration slope {slope:.2f}\nBrier score {brier[0]["Brier"]:.3f}',
             transform=axA.transAxes,ha='left',va='top',fontsize=7.5)
    axA.set_xlim(0,1); axA.set_ylim(0,1); axA.set_title('(a) Calibration')
    axA.set_xlabel('Predicted probability'); axA.set_ylabel('Observed proportion')
    axA.set_xticks(ticks); axA.set_xticklabels(tick_labels); axA.set_yticks(ticks); axA.set_yticklabels(tick_labels)
    axA.legend(loc='lower right',fontsize=6.8,handlelength=1.8,labelspacing=0.3,borderpad=0.35)
    d=dca[drawn]
    axB.plot(d['Threshold'],d[mdi],color=BLUE,lw=1.7,label='MDI-XGBoost')
    axB.plot(d['Threshold'],d['Ultrasound for all'],color=MID,lw=1.1,label='Ultrasound for all')
    axB.axhline(0,color=GREY,lw=0.9,ls='--',label='Ultrasound for none')
    axB.set_xlim(0,0.5); axB.set_ylim(-0.02,0.52); axB.set_title('(b) Decision curve')
    axB.set_xlabel('Threshold probability'); axB.set_ylabel('Net benefit')
    axB.set_xticks([0,0.1,0.2,0.3,0.4,0.5]); axB.set_xticklabels(['0','0.1','0.2','0.3','0.4','0.5'])
    axB.set_yticks([0,0.1,0.2,0.3,0.4,0.5]); axB.set_yticklabels(['0','0.1','0.2','0.3','0.4','0.5'])
    axB.grid(axis='y',color='#E2E8F0',lw=0.6); axB.set_axisbelow(True)
    sec=axB.secondary_xaxis(-0.46/S)   # second scale 0.46 in under the threshold axis: (1-t)/t = unnecessary scans accepted per case found
    sec.set_xticks([0.05,0.1,0.2,1/3,0.5]); sec.set_xticklabels(['19','9','4','2','1'])
    sec.set_xlabel('Unnecessary scans accepted per case found',fontsize=7)
    axB.legend(loc='lower left',bbox_to_anchor=(0,0.06),fontsize=6.8,handlelength=1.8,labelspacing=0.3,borderpad=0.35)
    fig.savefig(FIGURES/'fig_calibration_dca.png',dpi=600); plt.close(fig)
print('\nsaved results/figures/fig_calibration_dca.png')
