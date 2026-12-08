# Feature-space optimization for gallstone prediction

Code for a comparison of dimensionality reduction and feature selection for gallstone prediction on the
UCI Gallstone dataset (319 patients, 38 demographic, medical-history, bioimpedance and laboratory features).
A full-feature baseline is compared with four dimensionality-reduction methods (PCA, LDA, Factor Analysis,
Kernel PCA) and two feature-selection methods (recursive feature elimination, RFE; Random-Forest Mean
Decrease in Impurity, MDI).

## Data

`data/gallstone_uci.csv`: UCI Machine Learning Repository, dataset "Gallstone" (ID 1150), collected by
Esen et al. (2024), *Medicine* 103(8). 319 rows, 38 features, target column `Gallstone Status`
(1 = gallstone, 0 = healthy). MD5 `09caf0b7aa2eb849b96c24cce3f5d615`.
Source: https://archive.ics.uci.edu/dataset/1150/gallstone-1 (DOI 10.1097/md.0000000000037258), shared by UCI
under the Creative Commons Attribution 4.0 license (CC BY 4.0).

## How to run

Python 3.13:

    pip install -r requirements.txt
    python run_all.py            # all tables and figures, about 20 minutes on a laptop CPU
    python run_all.py --timing   # also re-measure training and inference times

All random seeds are fixed, so every table and figure is identical on every run. The only exception is
training/inference time (see below).

## Everything in one notebook

`notebooks/00_full_analysis.ipynb` contains every step (both notebooks and all scripts) with its outputs, for
readers who want to see the whole analysis in one file. `run_all.py` rebuilds it from the source files and
executes it at the end of every run, so it always matches them. Edit the source files, not this notebook.

## Protocol in brief

- One stratified 80/20 split (seed 42): development set of 255 patients, test set of 64 patients.
- Every model choice uses stratified 10-fold cross-validation on the development set. The scaler, the
  dimensionality reducer and the feature selector are fitted inside each fold.
- The selected configuration is refitted on the whole development set and evaluated once on the test set.
- The exploratory analysis (`01_eda.ipynb`) uses all 319 patients for descriptive statistics only.

## Where each result comes from

| Result | Produced by | Output |
|---|---|---|
| Cohort characteristics table, odds ratios, VIF, ANOVA F / mutual information | `notebooks/01_eda.ipynb` | `results/tables/table1_cohort_characteristics.csv`, `odds_ratios.csv`, `vif.csv`, `feature_target_association.csv` |
| Odds-ratio figure | `scripts/08_fig_odds_ratios.py` | `results/figures/fig_odds_ratios.png` |
| PCA and t-SNE figures | `scripts/09_fig_pca_tsne.py` | `results/figures/fig_pca_2d.png`, `fig_tsne_2d.png` |
| Baseline classifier table | `scripts/03_baseline_classifiers.py` | `results/tables/baseline_classifiers.csv` |
| Scenario table: accuracy ± SD; accuracy-vs-n figure | `scripts/04_accuracy_vs_dimension.py` | `results/tables/accuracy_curves.csv`, `results/figures/fig_accuracy_vs_n.png` |
| Scenario table: n, sensitivity, specificity, AUC | `notebooks/02_modeling.ipynb` | `results/tables/scenario_comparison.csv` |
| Scenario table: tuned column | `scripts/05_tuning_and_statistics.py` | `results/tables/tuned_results.csv` |
| Test-set results, McNemar test, confusion matrix and ROC | `notebooks/02_modeling.ipynb` | `results/figures/fig_cm_roc.png` |
| Nadeau–Bengio test, bootstrap confidence intervals, Youden threshold, permutation importance | `scripts/05_tuning_and_statistics.py` | `results/logs/05_tuning_and_statistics.txt`, `results/tables/permutation_importance.csv` |
| Screening threshold | `scripts/06_screening_threshold.py` | `results/logs/06_screening_threshold.txt` |
| Threshold figure | `scripts/07_fig_threshold.py` | `results/figures/fig_threshold.png` |
| SHAP figure and values | `notebooks/02_modeling.ipynb` | `results/figures/fig_shap.png`, `results/tables/shap_importance.csv` |
| Training and inference cost | `scripts/10_efficiency_benchmark.py`, `scripts/11_fig_efficiency.py` | `results/tables/efficiency_benchmark.csv`, `results/figures/fig_efficiency.png` |
| Selected features (MDI-25, RFE-6) and their stability across folds (Jaccard index) | `scripts/12_feature_stability.py` | `results/tables/selected_features.csv`, `feature_stability.csv` |
| Brier score, calibration curve, calibration intercept and slope, recalibration check, decision curve | `scripts/13_calibration_decision_curve.py` | `results/tables/brier_scores.csv`, `calibration_curve.csv`, `calibration_metrics.csv`, `decision_curve.csv`, `results/figures/fig_calibration_dca.png` |

`results/figures/` holds the figures for the paper; `results/figures_extra/` holds exploratory figures
that are not in the paper.

## Training and inference times

Times depend on the computer and on what else is running, so they change from run to run.
`results/tables/efficiency_benchmark.csv` holds the values reported in the paper (measured in June 2026 on an
AMD Ryzen 7 8745HS laptop, 8 cores, 24 GB RAM, no GPU). `python run_all.py --timing` replaces this file with
new measurements. For stable numbers, plug in the charger, set the power mode to best performance and close
other programs before measuring.

## Folder layout

    data/                 dataset
    notebooks/            00_full_analysis (everything in one file), 01_eda, 02_modeling
    scripts/              03 to 13, run in numerical order by run_all.py
    results/tables/       CSV results
    results/figures/      figures used in the paper
    results/figures_extra/
    results/logs/         console output of each step
