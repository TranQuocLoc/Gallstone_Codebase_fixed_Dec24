"""Accuracy versus number of components / features for every scenario.

Each scenario is scanned over n (PCA, FA, KPCA, MDI: 1..38; RFE: 11 subset sizes; LDA: 1 component).
Scaler, reducer and selector are fitted inside each of the 10 folds.
Outputs:
  results/tables/accuracy_curves.csv      mean and SD (population SD across folds) for every n;
                                          the accuracy +/- SD values in the scenario table come from here
  results/figures/fig_accuracy_vs_n.png   paper figure (dashed line = full-feature baseline)
"""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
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
FIGURES = ROOT / 'results' / 'figures'; FIGURES.mkdir(parents=True, exist_ok=True)

SEED=42; NE=50
df=pd.read_csv(DATA); y=df['Gallstone Status'].values; X=df.drop(columns=['Gallstone Status']).values
X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
skf=StratifiedKFold(10,shuffle=True,random_state=SEED); maxf=X_tr.shape[1]
xgb=lambda:XGBClassifier(n_estimators=NE,random_state=SEED,eval_metric='logloss',n_jobs=-1)
rf=lambda:RandomForestClassifier(n_estimators=NE,random_state=SEED,n_jobs=-1)
lr=lambda:LogisticRegression(random_state=SEED,max_iter=2000); svc=lambda:SVC(random_state=SEED)

def cv_red(red_f,n,clf_f):
    accs=[]
    for tr,va in skf.split(X_tr,y_tr):
        sc=StandardScaler().fit(X_tr[tr]); a=sc.transform(X_tr[tr]); b=sc.transform(X_tr[va])
        if red_f is not None:
            rd=red_f(n)
            try: a=rd.fit_transform(a,y_tr[tr]); b=rd.transform(b)
            except: return None
        accs.append(accuracy_score(y_tr[va], clf_f().fit(a,y_tr[tr]).predict(b)))
    return np.mean(accs)*100, np.std(accs)*100
def cv_rfe(n):
    accs=[]
    for tr,va in skf.split(X_tr,y_tr):
        sc=StandardScaler().fit(X_tr[tr]); a=sc.transform(X_tr[tr]); b=sc.transform(X_tr[va])
        rfe=RFE(RandomForestClassifier(n_estimators=NE,random_state=SEED),n_features_to_select=n,step=2).fit(a,y_tr[tr])
        accs.append(accuracy_score(y_tr[va], rf().fit(rfe.transform(a),y_tr[tr]).predict(rfe.transform(b))))
    return np.mean(accs)*100, np.std(accs)*100
cache=[]
for tr,va in skf.split(X_tr,y_tr):
    sc=StandardScaler().fit(X_tr[tr]); rfm=RandomForestClassifier(100,random_state=SEED,n_jobs=-1).fit(sc.transform(X_tr[tr]),y_tr[tr])
    cache.append((tr,va,sc,np.argsort(rfm.feature_importances_)[::-1]))
def cv_mdi(n):
    accs=[]
    for tr,va,sc,order in cache:
        idx=order[:n]; a=sc.transform(X_tr[tr])[:,idx]; b=sc.transform(X_tr[va])[:,idx]
        accs.append(accuracy_score(y_tr[va], xgb().fit(a,y_tr[tr]).predict(b)))
    return np.mean(accs)*100, np.std(accs)*100

full=range(1,maxf+1); rfe_grid=[2,4,6,8,10,12,16,20,26,32,maxf]; nlda=range(1,2)
scen=[('PCA (LR)',lambda n:cv_red(lambda k:PCA(n_components=k,random_state=SEED),n,lr),full),
      ('LDA (SVC)',lambda n:cv_red(lambda k:LDA(n_components=k),n,svc),nlda),
      ('Factor Analysis (LR)',lambda n:cv_red(lambda k:FactorAnalysis(n_components=k,max_iter=200,random_state=SEED),n,lr),full),
      ('Kernel PCA (LR)',lambda n:cv_red(lambda k:KernelPCA(n_components=k,kernel='rbf',random_state=SEED),n,lr),full),
      ('RFE (RF)',lambda n:cv_rfe(n),rfe_grid),
      ('MDI (XGB)',lambda n:cv_mdi(n),full)]
# full-feature baseline (reference line in the figure)
basem=cv_red(None,maxf,xgb)[0]
curves={}; rows=[]
for name,fn,grid in scen:
    ns=[]; ms=[]; ss=[]
    for n in grid:
        r=fn(n)
        if r: ns.append(n); ms.append(r[0]); ss.append(r[1]); rows.append({'Scenario':name,'n':n,'acc':r[0],'std':r[1]})
    curves[name]=(np.array(ns),np.array(ms),np.array(ss))
    print(f'  {name} done')
pd.DataFrame(rows).to_csv(TABLES/'accuracy_curves.csv',index=False)

fig,axes=plt.subplots(2,3,figsize=(13.5,7.4))
for ax,(name,(ns,ms,ss)) in zip(axes.ravel(),curves.items()):
    ax.plot(ns,ms,marker='o',ms=4,lw=1.8,color='#2B6CB0')
    ax.fill_between(ns,ms-ss,ms+ss,alpha=0.15,color='#2B6CB0')
    ax.axhline(basem,ls='--',color='#718096',lw=1.3)
    bn=ns[np.argmax(ms)]; ax.axvline(bn,ls=':',color='#DD6B20',lw=1.5)
    ax.set_title(f'{name} (best n={bn})',fontsize=13)
    ax.set_xlabel('n components / features',fontsize=12); ax.set_ylabel('CV accuracy (%)',fontsize=12)
    ax.tick_params(labelsize=11)
plt.suptitle('Cross-validated accuracy vs. dimensionality (dashed = baseline)',y=1.01,fontsize=14)
plt.tight_layout(); plt.savefig(FIGURES/'fig_accuracy_vs_n.png',dpi=150,bbox_inches='tight'); plt.close()
print('saved results/figures/fig_accuracy_vs_n.png')
