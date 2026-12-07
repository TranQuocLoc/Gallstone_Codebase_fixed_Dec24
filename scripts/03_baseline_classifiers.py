"""Six classifiers on all 38 features (baseline comparison table in the paper).

Stratified 10-fold cross-validation on the development set (80 % of the data); the scaler is
fitted inside each fold through a Pipeline. SD is the population SD across the 10 folds.
Output: results/tables/baseline_classifiers.csv
"""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'gallstone_uci.csv'
TABLES = ROOT / 'results' / 'tables'; TABLES.mkdir(parents=True, exist_ok=True)

SEED=42
df=pd.read_csv(DATA);y=df['Gallstone Status'].values;X=df.drop(columns=['Gallstone Status']).values
X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
skf=StratifiedKFold(10,shuffle=True,random_state=SEED)
clfs={'KNN':KNeighborsClassifier(),'Logistic Regression':LogisticRegression(max_iter=2000,random_state=SEED),
      'SVC':SVC(probability=True,random_state=SEED),'Random Forest':RandomForestClassifier(n_estimators=50,random_state=SEED,n_jobs=-1),
      'XGBoost':XGBClassifier(n_estimators=50,random_state=SEED,eval_metric='logloss',n_jobs=-1),
      'LightGBM':LGBMClassifier(n_estimators=50,random_state=SEED,n_jobs=-1,verbose=-1)}
rows=[]
for name,c in clfs.items():
    pipe=Pipeline([('sc',StandardScaler()),('c',c)])
    cv=cross_validate(pipe,X_tr,y_tr,cv=skf,scoring=['accuracy','roc_auc','recall','f1_weighted'],n_jobs=-1)
    rows.append({'Classifier':name,'Accuracy':cv['test_accuracy'].mean()*100,'SD':cv['test_accuracy'].std()*100,
                 'AUC':cv['test_roc_auc'].mean(),'Sensitivity':cv['test_recall'].mean()*100,'F1':cv['test_f1_weighted'].mean()*100})
b=pd.DataFrame(rows).sort_values('Accuracy',ascending=False).reset_index(drop=True)
b.to_csv(TABLES/'baseline_classifiers.csv',index=False)
print(b.round(2).to_string(index=False))
