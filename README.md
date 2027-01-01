# Feature selection versus dimensionality reduction for gallstone risk

Code and results for a comparison of dimensionality reduction and feature selection for gallstone prediction on
the UCI Gallstone dataset (319 patients, 38 demographic, medical-history, bioimpedance and laboratory variables).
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

## Usage

Python 3.13:

    pip install -r requirements.txt
    python run_all.py            # all tables and figures, about 90 minutes on a laptop CPU
    python run_all.py --timing   # also re-measure training and inference times

All random seeds are fixed, so every table and figure is identical on every run. The only exception is
training/inference time (see below).

## Full notebook

`notebooks/00_full_analysis.ipynb` contains every step (both notebooks and all scripts) with its outputs: data
analysis, tables, figures and test results. It can be read on GitHub without running anything. `run_all.py`
rebuilds it from the source files and executes it at the end of every run, so it always matches them. Edit the
source files, not this notebook.

## Protocol

- One stratified 80/20 split (seed 42): development set of 255 patients, test set of 64 patients.
- Every model choice uses stratified 10-fold cross-validation on the development set. The scaler, the
  dimensionality reducer and the feature selector are fitted inside each fold.
- The exploratory analysis (`01_eda.ipynb`) uses all 319 patients for descriptive statistics only.

The analysis has two parts:

- **First analysis** (steps 01 to 17): all 38 variables as recorded, 255 development patients. Its final model,
  XGBoost on 25 variables selected by MDI, was evaluated on the test set.
- **Main analysis** (steps 18 to 30), planned after the first one. Three records that repeat another patient are
  dropped (252 development patients), five skewed blood tests are log-transformed, and 32 variables are used
  (set B in the scripts): hepatic fat (graded by ultrasonography), Obesity (%) (a second version of BMI) and four
  bioimpedance variables affected by differences in recording (step 19) are left out. Cross-validation is repeated
  with ten fold assignments. The final models were fixed before they were evaluated on the test set, which the
  first analysis had already used; the repeated records were found after that evaluation, and the same models were
  refitted without them. In the published file, 151 values, 70 of them of vitamin D, appear to have been filled in
  by interpolation. This was noticed last, so step 30 repeats the comparison without the variables that hold most
  of them.

## Results

Every script prints its results to `results/logs/` and saves the files below.

### First analysis

| Step | Content | Output |
|-|-|-|
| [01 Exploratory data analysis](notebooks/01_eda.ipynb) | Cohort characteristics, odds ratios, VIF, ANOVA F and mutual information | `tables/table1_cohort_characteristics.csv`, `odds_ratios.csv`, `vif.csv`, `feature_target_association.csv` |
| [02 Modeling](notebooks/02_modeling.ipynb) | Seven scenarios, test results, McNemar test, SHAP values | `tables/scenario_comparison.csv`, `shap_importance.csv`, `figures/fig_cm_roc.png` |
| [03 Baseline classifiers, 38 variables](scripts/03_baseline_classifiers.py) | Six classifiers on all 38 variables | `tables/baseline_classifiers.csv` |
| [04 Accuracy by dimension](scripts/04_accuracy_vs_dimension.py) | Accuracy and SD of every scenario at every size | `tables/accuracy_curves.csv`, `figures/fig_accuracy_vs_n.png` |
| [05 Tuning and statistics](scripts/05_tuning_and_statistics.py) | Nested cross-validation, Nadeau-Bengio test, bootstrap intervals, Youden threshold, permutation importance | `tables/tuned_results.csv`, `permutation_importance.csv` |
| [06 Screening threshold](scripts/06_screening_threshold.py) | High-sensitivity threshold | `logs/06_screening_threshold.txt` |
| [07 Threshold figure](scripts/07_fig_threshold.py) | ROC curve with three operating points | `figures/fig_threshold.png` |
| [08 Odds-ratio figure](scripts/08_fig_odds_ratios.py) | Univariate odds ratios per SD | `figures/fig_odds_ratios.png` |
| [09 PCA and t-SNE figures](scripts/09_fig_pca_tsne.py) | Two-dimensional views of all patients | `figures/fig_pca_2d.png`, `fig_tsne_2d.png` |
| [10 Computing time](scripts/10_efficiency_benchmark.py) | Training and inference time, only with `--timing` | `tables/efficiency_benchmark.csv` |
| [11 Efficiency figure](scripts/11_fig_efficiency.py) | Accuracy and computing time of every scenario | `figures/fig_efficiency.png` |
| [12 Feature stability](scripts/12_feature_stability.py) | Subsets of MDI and RFE, Jaccard index across folds | `tables/selected_features.csv`, `feature_stability.csv` |
| [13 Calibration and decision curve](scripts/13_calibration_decision_curve.py) | Brier score, calibration curve, intercept and slope, recalibration check, net benefit | `tables/brier_scores.csv`, `calibration_curve.csv`, `calibration_metrics.csv`, `decision_curve.csv`, `figures/fig_calibration_dca.png` |
| [14 Repeated cross-validation](scripts/14_repeated_cv.py) | Ten fold assignments, corrected t-tests against the baseline | `tables/repeated_cv.csv`, `repeated_cv_perfold.csv` |
| [15 Difference intervals](scripts/15_difference_intervals.py) | Differences from the baseline with 95 % intervals | `tables/difference_intervals.csv` |
| [16 Limits of compression](scripts/16_limits_of_compression.py) | Variance of each variable kept by PCA, PCA with CRP and vitamin D added back, spread over fold assignments | `tables/pca_retained_variance.csv`, `pca_two_variables_check.csv`, `fold_assignment_spread.csv` |
| [17 Classifier grid](scripts/17_classifier_grid.py) | Every method with all six classifiers, best size and small sizes (m <= 10) | `tables/classifier_grid*.csv` |

### Main analysis

| Step | Content | Output |
|-|-|-|
| [18 Extreme values](scripts/18_extreme_values.py) | All 38 variables under five treatments of extreme values | `tables/extreme_values_*.csv` |
| [19 Data quality](scripts/19_data_quality.py) | Repeated records, two formulas behind Obesity (%), recording of body composition, zero values of C-reactive protein | `tables/duplicate_records.csv`, `recording_*.csv` |
| [20 Main comparison](scripts/20_main_comparison.py) | Every method with all six classifiers on the 32 variables | `tables/main_comparison_*.csv` |
| [21 Component content](scripts/21_component_content.py) | Variance of each variable kept by the components, next to its VIF | `tables/component_content.csv`, `component_content_three.csv` |
| [22 Number of variables](scripts/22_logistic_selection.py) | Size of the logistic model, nested cross-validation | `tables/logistic_selection_*.csv` |
| [23 Final test](scripts/23_final_test.py) | Test results, coefficients with intervals, refits without three random patients | `tables/final_test_*.csv`, `final_model_coefficients.csv` |
| [24 Selection stability](scripts/24_selection_stability.py) | Jaccard index, how often each variable is kept, accuracy with the three variables of RFE-RF | `tables/selection_stability.csv`, `selection_frequency.csv`, `rfe_rf_three_perfold.csv` |
| [25 Decision thresholds](scripts/25_thresholds.py) | Thresholds chosen on the development set | `tables/thresholds.csv` |
| [26 Accuracy and cost](scripts/26_cost.py) | Accuracy, training and inference time of logistic regression with every method, only with `--timing` | `tables/cost.csv` |
| [27 Paper tables](scripts/27_paper_tables.py) | Numbers of the tables in the paper | `tables/paper_*.csv` |
| [28 Paper figures](scripts/28_figures.py) | Figures of the main analysis | `figures/fig_*.pdf`, `tables/shap_main_model.csv` |
| [29 Baseline classifiers, 32 variables](scripts/29_baseline_classifiers.py) | Six classifiers on all 32 variables, with and without the nine bioimpedance variables | `tables/baseline_classifiers_32.csv`, `bioimpedance_value.csv` |
| [30 Interpolated values](scripts/30_interpolated_values.py) | Interpolated values, and the main comparison without vitamin D, visceral muscle area, glomerular filtration rate and body protein | `tables/interpolated_values.csv`, `reduced_set_*.csv` |

`results/figures/` holds the figures of the main analysis (`.pdf`, with `.png` previews) and those of the first
analysis (`.png` only). `fig_odds_ratios.png`, `fig_shap.png` and `fig_efficiency.png` are drawn by both parts;
`run_all.py` draws the main analysis last, and the first versions can be seen in
`notebooks/00_full_analysis.ipynb`. `results/figures_extra/` holds exploratory figures.

## Computing times

Times depend on the computer and on what else is running, so they change from run to run.
`results/tables/cost.csv` holds the values of the main analysis (measured in December 2026 on an AMD Ryzen 7
8745HS laptop, 8 cores, 24 GB RAM, no GPU, plugged in), and `efficiency_benchmark.csv` those of the first
analysis (June 2026). `python run_all.py --timing` replaces both files with new measurements. For stable
numbers, plug in the charger and close other programs before measuring.

## Folders

    data/                 dataset
    notebooks/            00_full_analysis (everything in one file), 01_eda, 02_modeling
    scripts/              03 to 30, run in numerical order by run_all.py; common.py and grid.py are shared modules
    results/tables/       CSV results
    results/figures/      figures of both analyses
    results/figures_extra/
    results/logs/         console output of each step
