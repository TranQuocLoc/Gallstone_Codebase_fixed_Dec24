# Feature-space optimization for gallstone prediction

Code for a comparison of dimensionality reduction and feature selection for gallstone prediction on the
UCI Gallstone dataset (319 patients, 38 demographic, medical-history, bioimpedance and laboratory features).
All variables are compared with four dimensionality-reduction methods (PCA, LDA, Factor Analysis,
Kernel PCA) and three feature-selection methods (Random-Forest Mean Decrease in Impurity, MDI; recursive
feature elimination driven by a Random Forest, RFE-RF, or by logistic regression, RFE-LR), each combined with
six classifiers.

## Data

`data/gallstone_uci.csv`: UCI Machine Learning Repository, dataset "Gallstone" (ID 1150), collected by
Esen et al. (2024), *Medicine* 103(8). 319 rows, 38 features, target column `Gallstone Status`
(1 = gallstone, 0 = healthy). MD5 `09caf0b7aa2eb849b96c24cce3f5d615`.
Source: https://archive.ics.uci.edu/dataset/1150/gallstone-1 (DOI 10.1097/md.0000000000037258), shared by UCI
under the Creative Commons Attribution 4.0 license (CC BY 4.0).

## How to run

Python 3.13:

    pip install -r requirements.txt
    python run_all.py            # all tables and figures, about 90 minutes on a laptop CPU
    python run_all.py --timing   # also re-measure training and inference times

All random seeds are fixed, so every table and figure is identical on every run. The only exception is
training/inference time (see below).

## Everything in one notebook

`notebooks/00_full_analysis.ipynb` contains every step (both notebooks and all scripts) with its outputs, for
readers who want to see the whole analysis in one file: data analysis, tables, figures and test results. It is
divided into the first analysis and the main analysis (see below) and can be read on GitHub without running
anything. `run_all.py` rebuilds it from the source files and executes it at the end of every run, so it always
matches them. Edit the source files, not this notebook.

## Protocol in brief

- One stratified 80/20 split (seed 42): development set of 255 patients, test set of 64 patients.
- Every model choice uses stratified 10-fold cross-validation on the development set. The scaler, the
  dimensionality reducer and the feature selector are fitted inside each fold.
- The exploratory analysis (`01_eda.ipynb`) uses all 319 patients for descriptive statistics only.

The analysis has two parts:

- **First analysis** (`02_modeling.ipynb`, scripts `03` to `17`): all 38 variables as recorded, 255 development
  patients. Its final model, XGBoost on 25 variables selected by MDI, was evaluated on the test set.
- **Main analysis** (scripts `18` to `29`), planned after the first one. Three records that repeat another
  patient are dropped (252 development patients), five skewed blood tests are log-transformed, and 32 variables
  are used: hepatic fat (graded by ultrasonography), Obesity (%) (a second version of BMI) and four
  bioimpedance variables recorded inconsistently are left out. Cross-validation is repeated with ten fold
  assignments. The final models were fixed before they were evaluated on the test set, which the first analysis
  had already used; the repeated records were found after that evaluation, and the same models were refitted
  without them.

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
| Repeated cross-validation (10 fold assignments, configurations fixed) and corrected repeated-CV t-tests against the baseline | `scripts/14_repeated_cv.py` | `results/tables/repeated_cv.csv`, `repeated_cv_perfold.csv` |
| Differences from the baseline with 95 % intervals (cross-validation and paired bootstrap on the test set) | `scripts/15_difference_intervals.py` | `results/tables/difference_intervals.csv` |
| What PCA keeps of each variable, the check that returns CRP and vitamin D to PCA, and the spread over ten fold assignments | `scripts/16_why_compression_fails.py` | `results/tables/pca_retained_variance.csv`, `pca_two_variables_check.csv`, `fold_assignment_spread.csv` |
| Every compression and selection method with all six classifiers: best size, and small sizes only (m <= 10), each with 95 % intervals over ten fold assignments | `scripts/17_classifier_grid.py` | `results/tables/classifier_grid.csv`, `classifier_grid_differences.csv`, `classifier_grid_small_sizes.csv`, `classifier_grid_perfold.csv.gz` |
| Comparison with all 38 variables under five treatments of extreme values | `scripts/18_extreme_values.py` | `results/tables/extreme_values_*.csv` |
| Repeated records, the two formulas behind Obesity (%), and the recording of body composition | `scripts/19_data_quality.py` | `results/tables/duplicate_records.csv`, `recording_*.csv` |
| Main comparison of compression and selection on imaging-free variables | `scripts/20_main_comparison.py` | `results/tables/main_comparison_*.csv` |
| What the first principal components keep of each variable | `scripts/21_component_content.py` | `results/tables/component_content.csv` |
| Number of variables for logistic regression, nested cross-validation | `scripts/22_logistic_selection.py` | `results/tables/logistic_selection_*.csv` |
| Evaluation on the test set, coefficients with intervals, and refits without three random patients | `scripts/23_final_test.py` | `results/tables/final_test_*.csv`, `final_model_coefficients.csv` |
| Stability of the selection (Jaccard index), how often each variable is kept, and the accuracy with the three variables of RFE-RF | `scripts/24_selection_stability.py` | `results/tables/selection_stability.csv`, `selection_frequency.csv`, `rfe_rf_three_perfold.csv` |
| Decision thresholds chosen on the development set | `scripts/25_thresholds.py` | `results/tables/thresholds.csv` |
| Accuracy, training time and inference time of logistic regression with every method (machine-dependent, run with `--timing`) | `scripts/26_cost.py` | `results/tables/cost.csv` |
| Tables of the paper | `scripts/27_paper_tables.py` | `results/tables/paper_*.csv` |
| Figures of the main analysis, in the layout of the earlier version | `scripts/28_figures.py` | `results/figures/fig_odds_ratios.pdf`, `fig_recording.pdf`, `fig_accuracy_vs_m.pdf`, `fig_pca_tsne.pdf`, `fig_confusion_roc.pdf`, `fig_thresholds.pdf`, `fig_calibration_benefit.pdf`, `fig_shap.pdf`, `fig_efficiency.pdf`; `results/tables/shap_main_model.csv` |
| The six classifiers on all 32 variables (accuracy, AUC, sensitivity, F1) | `scripts/29_baseline_classifiers.py` | `results/tables/baseline_classifiers_32.csv` |
| The six classifiers with and without the nine bioimpedance variables | `scripts/29_baseline_classifiers.py` | `results/tables/bioimpedance_value.csv` |

`results/figures/` holds the figures for the paper; `results/figures_extra/` holds exploratory figures
that are not in the paper.

Three previews of the first analysis, `fig_odds_ratios.png`, `fig_shap.png` and `fig_efficiency.png`, have the same
names as figures of the main analysis. `run_all.py` draws the main analysis last, so the files in the folder are those of
the main analysis. The first versions can be seen in `notebooks/00_full_analysis.ipynb`.

## Training and inference times

Times depend on the computer and on what else is running, so they change from run to run.
`results/tables/cost.csv` holds the values reported in the paper (measured in December 2026 on an AMD Ryzen 7
8745HS laptop, 8 cores, 24 GB RAM, no GPU, plugged in), and `efficiency_benchmark.csv` those of the first
analysis (June 2026). `python run_all.py --timing` replaces both files with new measurements. For stable
numbers, plug in the charger and close other programs before measuring.

## Folder layout

    data/                 dataset
    notebooks/            00_full_analysis (everything in one file), 01_eda, 02_modeling
    scripts/              03 to 29, run in numerical order by run_all.py; common.py and grid.py are shared modules
    results/tables/       CSV results
    results/figures/      figures used in the paper
    results/figures_extra/
    results/logs/         console output of each step
