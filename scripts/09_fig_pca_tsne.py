"""PCA and t-SNE figures.

Two-dimensional views of all 319 patients (descriptive only, not used by any model).
Outputs: results/figures/fig_pca_2d.png, results/figures/fig_tsne_2d.png
"""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'gallstone_uci.csv'
FIGURES = ROOT / 'results' / 'figures'; FIGURES.mkdir(parents=True, exist_ok=True)

SEED=42; PAL=['#2F855A','#DD6B20']
df=pd.read_csv(DATA); y=df['Gallstone Status'].values
Xs=StandardScaler().fit_transform(df.drop(columns=['Gallstone Status']))
pca=PCA(n_components=2,random_state=SEED); p2=pca.fit_transform(Xs); ev=pca.explained_variance_ratio_.sum()*100
t2=TSNE(n_components=2,perplexity=30,random_state=SEED,init='pca').fit_transform(Xs)

def scatter(proj,title,fname,xl,yl):
    fig,ax=plt.subplots(figsize=(5.2,4.4))
    for lab,nm,col in [(0,'Healthy',PAL[0]),(1,'Gallstone',PAL[1])]:
        ax.scatter(proj[y==lab,0],proj[y==lab,1],s=26,alpha=.65,color=col,label=nm,edgecolor='none')
    ax.set_title(title,fontsize=13); ax.set_xlabel(xl,fontsize=11); ax.set_ylabel(yl,fontsize=11)
    ax.legend(fontsize=10,markerscale=1.4)
    plt.tight_layout(); plt.savefig(fname,dpi=130,bbox_inches='tight'); plt.close()

scatter(p2,f'PCA (2D, {ev:.1f}\\% variance explained)'.replace('\\%','%'),FIGURES/'fig_pca_2d.png','PC 1','PC 2')
scatter(t2,'t-SNE (2D)',FIGURES/'fig_tsne_2d.png','Dim 1','Dim 2')
print('saved results/figures/fig_pca_2d.png, results/figures/fig_tsne_2d.png')
