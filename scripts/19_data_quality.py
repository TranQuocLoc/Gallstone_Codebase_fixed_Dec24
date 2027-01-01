"""Data quality.

Properties of the dataset that can mislead a model:
1. Records that repeat another patient.
2. Obesity (%) is BMI under a formula, and the formula is not the same for all patients. Two versions of
   one measurement should add nothing to each other.
3. Body composition was recorded differently for many gallstone patients. A variable related to the disease
   should be shifted in both gallstone groups; one shifted only in the patients recorded differently
   follows the recording. Shifts are adjusted for sex, age, height and weight.
4. C-reactive protein is exactly zero in many patients, without an explanation in the file.

Parts 2 and 3 use models on the development set only.
Output: results/tables/duplicate_records.csv, recording_shift.csv, recording_auc.csv, recording_predictability.csv
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from common import (
    BMI, CLASSIFIERS, CRP, DUPLICATES, FOLD_SEEDS, LR, OBESITY, RF, TABLES, VITAMIN_D, XGB, folds,
    handle_extremes, heading, load_data, prepare, recorded_differently, silence, split_rows,
    variable_sets,
)

BODY = ["Gender", "Age", "Height", "Weight"]


def repeated_records(variables):
    values = variables.to_numpy()
    identical = np.triu((values[:, None] == values[None]).sum(axis=2), 1)
    pairs = [(i, j, identical[i, j]) for i, j in zip(*np.where(identical > 20))]
    table = pd.DataFrame(pairs, columns=["row", "repeated_by", "identical_values"])
    others = identical[identical <= 20].max()
    assert sorted(table["repeated_by"]) == DUPLICATES
    print(table.to_string(index=False))
    print(f"Every other pair has at most {others} identical values of {values.shape[1]}.")
    table.to_csv(TABLES / "duplicate_records.csv", index=False)


def recording_counts(outcome):
    other_formula, two_decimals = recorded_differently()
    rows = {"patients": np.ones(len(outcome), bool), "other formula for Obesity": other_formula,
            "two decimals": two_decimals, "either": other_formula | two_decimals}
    table = pd.DataFrame({name: [flag[outcome == group].sum() for group in (0, 1)]
                          for name, flag in rows.items()}, index=["healthy", "gallstones"])
    print(table.to_string())


def zero_values(values, outcome):
    for group, name in enumerate(("healthy", "gallstones")):
        print(f"{name}: {(values[outcome == group] == 0).sum()} of {(outcome == group).sum()}")


def cross_validated_auc(variables, outcome, differently, model, seed):
    """Accuracy, and AUC for all gallstone patients and for each recording, against the healthy group."""
    silence()
    probability, accuracy = np.zeros(len(outcome)), []
    for train, valid in folds(outcome, seed):
        a, b = prepare("log", variables.iloc[train], variables.iloc[valid])
        fitted = CLASSIFIERS[model]().fit(a, outcome[train])
        probability[valid] = fitted.predict_proba(b)[:, 1]
        accuracy.append(100 * np.mean((probability[valid] > 0.5) == outcome[valid]))
    healthy = outcome == 0
    groups = [np.ones(len(outcome), bool), healthy | differently, healthy | ~differently]
    return [np.mean(accuracy), *(roc_auc_score(outcome[g], probability[g]) for g in groups)]


def auc_by_recording(variables, outcome, differently):
    names = list(variables.columns)
    body_composition = names[names.index("Total Body Water (TBW)"):
                             names.index("Visceral Muscle Area (VMA) (Kg)") + 1]
    sets = variable_sets(names)
    sets = {
        "BMI": [BMI], "Obesity": [OBESITY], "BMI + Obesity": [BMI, OBESITY], **sets,
        "No body composition": [v for v in sets["A (36)"] if v not in body_composition],
        "CRP + vitamin D": [CRP, VITAMIN_D],
    }
    rows = []
    for model in (LR, XGB):
        for name, chosen in sets.items():
            runs = Parallel(n_jobs=-2)(
                delayed(cross_validated_auc)(variables[chosen], outcome, differently, model, seed)
                for seed in FOLD_SEEDS
            )
            rows.append([model, name, *np.mean(runs, axis=0)])
    table = pd.DataFrame(rows, columns=["model", "variables", "accuracy", "auc", "auc_recorded_differently",
                                        "auc_recorded_alike"])
    print(table.round(3).to_string(index=False))
    table.round(4).to_csv(TABLES / "recording_auc.csv", index=False)


def adjusted_shifts(variables, outcome, differently):
    """Shift of each gallstone group from the healthy group, in residual standard deviations."""
    values, _ = handle_extremes("log", variables, variables)
    kept = ~((outcome == 0) & differently)
    design = sm.add_constant(values[BODY])
    design["alike"] = ((outcome == 1) & ~differently).astype(float)
    design["differently"] = ((outcome == 1) & differently).astype(float)
    rows = []
    for name in values.columns.drop([*BODY, BMI, OBESITY]):
        fit = sm.OLS(values[name][kept], design[kept]).fit(cov_type="HC3")
        scale, limits = np.sqrt(fit.scale), fit.conf_int()
        row = {"variable": name}
        for group in ("alike", "differently"):
            row[group] = fit.params[group] / scale
            row[f"{group}_low"], row[f"{group}_high"] = limits.loc[group] / scale
        row["p_between_groups"] = float(np.squeeze(fit.t_test("differently - alike = 0").pvalue))
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("p_between_groups")
    table["p_holm"] = multipletests(table["p_between_groups"], method="holm")[1]
    print(table[["variable", "alike", "differently", "p_between_groups", "p_holm"]].round(3).to_string(index=False))
    table.round(4).to_csv(TABLES / "recording_shift.csv", index=False)


def recording_predictability(variables, outcome, differently):
    """AUC for telling the two gallstone groups apart from the variables of each set."""
    patients = outcome == 1
    values, _ = handle_extremes("log", variables, variables)
    rows = []
    for name, chosen in variable_sets(variables.columns).items():
        for model in (LR, RF):
            scores = []
            for seed in FOLD_SEEDS:
                probability = cross_val_predict(
                    make_pipeline(StandardScaler(), CLASSIFIERS[model]()),
                    values.loc[patients, chosen], differently[patients], method="predict_proba",
                    cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                )[:, 1]
                scores.append(roc_auc_score(differently[patients], probability))
            rows.append([name, model, np.mean(scores)])
    table = pd.DataFrame(rows, columns=["variables", "model", "auc"])
    print(table.round(3).to_string(index=False))
    table.round(4).to_csv(TABLES / "recording_predictability.csv", index=False)


def main():
    silence()
    variables, outcome = load_data()
    heading("Repeated records")
    repeated_records(variables)
    heading("Recording of body composition, all patients")
    recording_counts(outcome)
    print(f"Correlation of Obesity and BMI: {variables[OBESITY].corr(variables[BMI]):.2f}")
    heading("C-reactive protein equal to zero, all patients")
    zero_values(variables[CRP], outcome)

    development, _ = split_rows(outcome)
    differently = np.logical_or(*recorded_differently())[development]
    variables, outcome = variables.iloc[development], outcome[development]
    heading("Cross-validated accuracy (%) and AUC by recording")
    auc_by_recording(variables, outcome, differently)
    heading("Adjusted shift from the healthy group (standard deviations)")
    adjusted_shifts(variables, outcome, differently)
    heading("Prediction of the recording (AUC)")
    recording_predictability(variables, outcome, differently)


if __name__ == "__main__":
    main()
