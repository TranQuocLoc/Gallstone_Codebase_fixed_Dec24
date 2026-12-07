"""Hyperparameter tuning column, statistical test, test-set confidence intervals, decision threshold,
permutation importance. All model choices use the development set only; the test set is used for
evaluation.

  1) Nested cross-validation (inner 5-fold grid search inside each outer fold) for the "tuned" column
     -> results/tables/tuned_results.csv
  2) Per-fold accuracy of MDI-25 + XGBoost and of the full-feature XGBoost baseline on identical folds
  3) Nadeau-Bengio corrected paired t-test on those fold accuracies (p = 0.11 in the paper)
  4) Held-out test accuracy and AUC with 95 % bootstrap confidence intervals (2000 resamples)
  5) Youden-optimal decision threshold chosen on development-set out-of-fold probabilities
  6) Permutation importance of the final model -> results/tables/permutation_importance.csv
Printed values are saved by run_all.py in results/logs/05_tuning_and_statistics.txt
"""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA, FactorAnalysis, KernelPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, confusion_matrix
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'gallstone_uci.csv'
TABLES = ROOT / 'results' / 'tables'; TABLES.mkdir(parents=True, exist_ok=True)

SEED=42; NE=50
df=pd.read_csv(DATA); cols=[c for c in df.columns if c!='Gallstone Status']
y=df['Gallstone Status'].values; X=df[cols].values
X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
outer=StratifiedKFold(10,shuffle=True,random_state=SEED)
inner=StratifiedKFold(5,shuffle=True,random_state=SEED)
def xgb(): return XGBClassifier(n_estimators=NE,random_state=SEED,eval_metric='logloss',n_jobs=-1)

print('='*60); print('1) TARGETED HYPERPARAMETER TUNING (nested CV, dev set only)'); print('='*60)
def nested(pipe, grid, tag):
    s=cross_val_score(GridSearchCV(pipe,grid,cv=inner,scoring='accuracy',n_jobs=-1),
                      X_tr,y_tr,cv=outer,scoring='accuracy',n_jobs=-1)
    print(f'  {tag:28s} tuned CV acc = {s.mean()*100:5.2f} +/- {s.std()*100:4.2f}')
    return s.mean()*100, s.std()*100
res={}
# --- baseline classifiers that are tuning-sensitive ---
res['Baseline SVC (tuned)']=nested(Pipeline([('sc',StandardScaler()),('clf',SVC(random_state=SEED))]),
    {'clf__C':[0.1,1,10,100],'clf__gamma':['scale',0.01,0.1]},'Baseline SVC')
res['Baseline KNN (tuned)']=nested(Pipeline([('sc',StandardScaler()),('clf',KNeighborsClassifier())]),
    {'clf__n_neighbors':[3,5,7,9,11,15],'clf__weights':['uniform','distance']},'Baseline KNN')
# --- DR scenarios at their selected n, downstream tuned ---
res['PCA (LR, tuned)']=nested(Pipeline([('sc',StandardScaler()),('r',PCA(24,random_state=SEED)),('clf',LogisticRegression(max_iter=2000))]),
    {'clf__C':[0.01,0.1,1,10]},'PCA-LR (n=24)')
res['FA (LR, tuned)']=nested(Pipeline([('sc',StandardScaler()),('r',FactorAnalysis(25,max_iter=200,random_state=SEED)),('clf',LogisticRegression(max_iter=2000))]),
    {'clf__C':[0.01,0.1,1,10]},'FA-LR (n=25)')
res['LDA (SVC, tuned)']=nested(Pipeline([('sc',StandardScaler()),('r',LDA(n_components=1)),('clf',SVC(random_state=SEED))]),
    {'clf__C':[0.1,1,10,100],'clf__gamma':['scale',0.01,0.1]},'LDA-SVC (n=1)')
res['KernelPCA (LR, tuned)']=nested(Pipeline([('sc',StandardScaler()),('r',KernelPCA(37,kernel='rbf',random_state=SEED)),('clf',LogisticRegression(max_iter=2000))]),
    {'r__gamma':[None,0.001,0.01,0.1],'clf__C':[0.01,0.1,1,10]},'KernelPCA-LR (n=37)')
pd.DataFrame([{'Config':k,'Acc':v[0],'SD':v[1]} for k,v in res.items()]).to_csv(TABLES/'tuned_results.csv',index=False)

print('\n'+'='*60); print('2) FINAL MODEL vs BASELINE: per-fold acc (for corrected test)'); print('='*60)
# MDI-25 + XGB  vs  Baseline XGB(38) on identical folds (MDI ranking recomputed inside each fold)
mdi_f=[]; base_f=[]
for tr,va in outer.split(X_tr,y_tr):
    sc=StandardScaler().fit(X_tr[tr]); a=sc.transform(X_tr[tr]); b=sc.transform(X_tr[va])
    order=np.argsort(RandomForestClassifier(100,random_state=SEED,n_jobs=-1).fit(a,y_tr[tr]).feature_importances_)[::-1]
    idx=order[:25]
    mdi_f.append(accuracy_score(y_tr[va], xgb().fit(a[:,idx],y_tr[tr]).predict(b[:,idx])))
    base_f.append(accuracy_score(y_tr[va], xgb().fit(a,y_tr[tr]).predict(b)))
mdi_f=np.array(mdi_f); base_f=np.array(base_f); d=mdi_f-base_f
print(f'  MDI-25 CV  = {mdi_f.mean()*100:.2f}   Baseline CV = {base_f.mean()*100:.2f}')

print('\n'+'='*60); print('3) NADEAU-BENGIO CORRECTED PAIRED t-TEST (MDI-25 vs baseline)'); print('='*60)
k=10; rho=1.0/(k-1)  # n_test/n_train for k-fold
m=d.mean(); v=d.var(ddof=1)
t_corr=m/np.sqrt(v*(1.0/k+rho)) if v>0 else 0.0
p_corr=2*stats.t.sf(abs(t_corr),k-1)
# naive Wilcoxon (ignores the overlap between training folds), printed only for contrast
try: w_p=stats.wilcoxon(mdi_f,base_f).pvalue
except: w_p=float('nan')
print(f'  mean diff = {m*100:.2f}%   corrected t = {t_corr:.3f}   df={k-1}')
print(f'  Nadeau-Bengio corrected p = {p_corr:.3f}   (naive Wilcoxon p = {w_p:.3f})')

print('\n'+'='*60); print('4) HELD-OUT TEST: refit on dev, bootstrap 95% CI'); print('='*60)
def fit_eval(select_idx):
    sc=StandardScaler().fit(X_tr); a=sc.transform(X_tr); b=sc.transform(X_te)
    if select_idx is not None: a=a[:,select_idx]; b=b[:,select_idx]
    clf=xgb().fit(a,y_tr); proba=clf.predict_proba(b)[:,1]; pred=clf.predict(b)
    return clf, sc, proba, pred
# MDI-25 ranking on the full development set (the test set is not used here)
sc_full=StandardScaler().fit(X_tr)
order_full=np.argsort(RandomForestClassifier(100,random_state=SEED,n_jobs=-1).fit(sc_full.transform(X_tr),y_tr).feature_importances_)[::-1]
sel25=order_full[:25]
_,_,proba_m,pred_m=fit_eval(sel25); _,_,proba_b,pred_b=fit_eval(None)
def boot_ci(yt,proba,pred,B=2000):
    rng=np.random.RandomState(SEED); n=len(yt); accs=[]; aucs=[]
    for _ in range(B):
        ix=rng.randint(0,n,n)
        if len(np.unique(yt[ix]))<2: continue
        accs.append(accuracy_score(yt[ix],pred[ix])); aucs.append(roc_auc_score(yt[ix],proba[ix]))
    return (np.percentile(accs,[2.5,97.5]), np.percentile(aucs,[2.5,97.5]))
for tag,proba,pred in [('MDI-25 ',proba_m,pred_m),('Baseline',proba_b,pred_b)]:
    acc=accuracy_score(y_te,pred)*100; auc=roc_auc_score(y_te,proba)
    (al,ah),(ul,uh)=boot_ci(y_te,proba,pred)
    print(f'  {tag} test acc={acc:5.2f}% [95% CI {al*100:.1f}-{ah*100:.1f}]   AUC={auc:.3f} [{ul:.3f}-{uh:.3f}]')

print('\n'+'='*60); print('5) DECISION-THRESHOLD OPTIMIZATION (Youden J on dev OOF)'); print('='*60)
# out-of-fold probabilities on the development set (MDI-25 ranking and XGBoost refitted inside each fold)
oof=np.zeros(len(y_tr));
for tr,va in outer.split(X_tr,y_tr):
    sc=StandardScaler().fit(X_tr[tr]); a=sc.transform(X_tr[tr]); b=sc.transform(X_tr[va])
    order=np.argsort(RandomForestClassifier(100,random_state=SEED,n_jobs=-1).fit(a,y_tr[tr]).feature_importances_)[::-1][:25]
    oof[va]=xgb().fit(a[:,order],y_tr[tr]).predict_proba(b[:,order])[:,1]
fpr,tpr,thr=roc_curve(y_tr,oof); j=np.argmax(tpr-fpr); thr_star=thr[j]
def sens_spec(yt,proba,t):
    pred=(proba>=t).astype(int); tn,fp,fn,tp=confusion_matrix(yt,pred).ravel()
    return tp/(tp+fn)*100, tn/(tn+fp)*100, accuracy_score(yt,pred)*100
print(f'  Youden-optimal threshold (from dev OOF) = {thr_star:.3f}')
for t,lab in [(0.5,'default 0.50'),(thr_star,f'Youden {thr_star:.2f}')]:
    se,sp,ac=sens_spec(y_te,proba_m,t)
    print(f'  TEST @ {lab:14s}: sensitivity={se:5.1f}%  specificity={sp:5.1f}%  acc={ac:5.1f}%')

print('\n'+'='*60); print('6) PERMUTATION IMPORTANCE (final MDI-25-XGB, confirms MDI/SHAP)'); print('='*60)
a_tr=sc_full.transform(X_tr)[:,sel25]; a_te=sc_full.transform(X_te)[:,sel25]
clf=xgb().fit(a_tr,y_tr)
pi=permutation_importance(clf,a_te,y_te,n_repeats=50,random_state=SEED,scoring='accuracy')
names=[cols[i] for i in sel25]
imp=pd.DataFrame({'Feature':names,'PermImp':pi.importances_mean,'SD':pi.importances_std}).sort_values('PermImp',ascending=False)
imp.to_csv(TABLES/'permutation_importance.csv',index=False)
print('  Top 8 by permutation importance:')
for _,r in imp.head(8).iterrows(): print(f'    {r.Feature:42s} {r.PermImp:.4f}')
print('\nDONE.')
