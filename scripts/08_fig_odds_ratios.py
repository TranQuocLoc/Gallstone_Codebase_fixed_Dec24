"""Odds-ratio figure.

Univariate odds ratios per +1 SD (12 features with the smallest p-values).
Input : results/tables/odds_ratios.csv (written by notebooks/01_eda.ipynb)
Output: results/figures/fig_odds_ratios.png
"""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import pandas as pd, matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'results' / 'tables'
FIGURES = ROOT / 'results' / 'figures'; FIGURES.mkdir(parents=True, exist_ok=True)

ordf = pd.read_csv(TABLES / 'odds_ratios.csv')
pl = ordf.head(12).iloc[::-1].reset_index(drop=True)
# shorten only the one very long label; keep the rest in full
def disp(n):
    return n.replace('Extracellular Fluid/Total Body Water (ECF/TBW)', 'Extracell. Fluid/TBW (ECF/TBW)')
labels = [disp(f) for f in pl['Feature']]

fig, ax = plt.subplots(figsize=(6.9, 5.2))
for i, row in pl.iterrows():
    col = '#2F855A' if row['OR_perSD'] < 1 else '#DD6B20'
    ax.plot([row['CI_low'], row['CI_high']], [i, i], color=col, lw=3.0, zorder=1, solid_capstyle='round')
    ax.scatter(row['OR_perSD'], i, color=col, s=85, zorder=3, edgecolor='white', linewidth=1.2)
ax.axvline(1, ls='--', color='gray', lw=1.3, zorder=0)
ax.set_yticks(range(len(pl)))
ax.set_yticklabels(labels, fontsize=12)
ax.set_ylim(-0.6, len(pl)-0.4)
ax.set_xscale('log'); ax.set_xlim(0.25, 90)
ax.tick_params(axis='x', labelsize=12)
ax.set_xlabel('Odds ratio per +1 SD (95% CI, log scale)', fontsize=13)
ax.set_title('Univariate odds ratios\n(green = protective OR<1, orange = risk OR>1)', fontsize=12)
plt.tight_layout()
plt.savefig(FIGURES / 'fig_odds_ratios.png', dpi=150, bbox_inches='tight', pad_inches=0.18)
plt.close()
print('saved results/figures/fig_odds_ratios.png')
