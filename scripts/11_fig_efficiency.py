"""Paper figure: cross-validated accuracy, training time and inference time of every scenario.

Input : results/tables/efficiency_benchmark.csv (values used in the paper, measured in June 2026;
        re-measure with scripts/10_efficiency_benchmark.py)
Output: results/figures/fig_efficiency.png
"""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'results' / 'tables'
FIGURES = ROOT / 'results' / 'figures'; FIGURES.mkdir(parents=True, exist_ok=True)

c = pd.read_csv(TABLES / 'efficiency_benchmark.csv').sort_values('Accuracy', ascending=False).reset_index(drop=True)
infcol = 'Inference_us_per_sample'
fig, a1 = plt.subplots(figsize=(6.6, 4.4)); x = np.arange(len(c))
a1.bar(x, c['Accuracy'], color='#2B6CB0', alpha=.75, label='CV accuracy (%)')
a1.set_ylim(60, 90); a1.set_ylabel('CV accuracy (%)', color='#2B6CB0', fontsize=13)
a1.tick_params(axis='y', labelsize=12)
a1.set_xticks(x); a1.set_xticklabels(c['Scenario'], rotation=30, ha='right', fontsize=11)
a2 = a1.twinx()
a2.plot(x, c['Train_ms'], 's-', color='#DD6B20', lw=2.4, ms=8, label='Training time (ms)')
a2.plot(x, c[infcol], 'o--', color='#2F855A', lw=2.4, ms=8, label='Inference (us/sample)')
a2.set_yscale('log'); a2.set_ylabel('Time, log scale', fontsize=13); a2.tick_params(axis='y', labelsize=12)
a1.set_title('Accuracy vs. training cost vs. inference speed', fontsize=13)
h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
a1.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=11)
plt.tight_layout(); plt.savefig(FIGURES / 'fig_efficiency.png', dpi=150, bbox_inches='tight'); plt.close()
print('saved results/figures/fig_efficiency.png')
