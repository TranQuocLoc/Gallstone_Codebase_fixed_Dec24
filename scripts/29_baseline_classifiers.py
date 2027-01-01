"""Baseline classifiers, 32 variables.

The six classifiers on all 32 variables of the main set, and without its nine bioimpedance variables.
Accuracy, AUC, sensitivity and weighted F1 in every fold of the ten fold assignments, then the mean and the SD of
the ten repetitions. SVC has no probabilities, so its AUC uses the decision function.
Output: results/tables/baseline_classifiers_32.csv, bioimpedance_value.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score, roc_auc_score

from common import (
    CLASSIFIERS, FOLD_SEEDS, TABLES, corrected_interval, folds, heading, load_data, prepare, silence, split_rows,
    variable_sets,
)

MAIN, WITHOUT = "32 variables", "without bioimpedance"
BIOIMPEDANCE = [
    "Total Body Water (TBW)", "Total Body Fat Ratio (TBFR) (%)", "Lean Mass (LM) (%)",
    "Body Protein Content (Protein) (%)", "Visceral Fat Rating (VFR)", "Muscle Mass (MM)",
    "Total Fat Content (TFC)", "Visceral Fat Area (VFA)", "Visceral Muscle Area (VMA) (Kg)",
]


def evaluate(set_name, variables, outcome, seed, fold, train, valid):
    silence()
    a, b = prepare("log", variables.iloc[train], variables.iloc[valid])
    rows = []
    for name, make in CLASSIFIERS.items():
        model = make().fit(a, outcome[train])
        score = model.predict_proba(b)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(b)
        predicted, actual = model.predict(b), outcome[valid]
        rows.append({"variables": set_name, "fold_seed": seed, "fold": fold, "classifier": name,
                     "accuracy": 100 * np.mean(predicted == actual), "auc": roc_auc_score(actual, score),
                     "sensitivity": 100 * predicted[actual == 1].mean(),
                     "f1": 100 * f1_score(actual, predicted, average="weighted")})
    return rows


def baseline_table(results):
    repetitions = (results[results["variables"] == MAIN].drop(columns=["variables", "fold"])
                   .groupby(["classifier", "fold_seed"]).mean())
    table = repetitions.groupby("classifier").agg(["mean", "std"]).loc[list(CLASSIFIERS)]
    table.columns = [" ".join(column) for column in table.columns]
    return table


def bioimpedance_table(results):
    """All 32 variables minus the 23 others, in the same folds."""
    rows = []
    for name in CLASSIFIERS:
        for measure in ("accuracy", "auc"):
            pairs = results[results["classifier"] == name].pivot(
                index=["fold_seed", "fold"], columns="variables", values=measure)
            mean, low, high, p = corrected_interval((pairs[MAIN] - pairs[WITHOUT]).to_numpy())
            rows.append({"classifier": name, "measure": measure, "with": pairs[MAIN].mean(),
                         "without": pairs[WITHOUT].mean(), "difference": mean, "low": low, "high": high, "p": p})
    return pd.DataFrame(rows)


def main():
    variables, outcome = load_data()
    development, _ = split_rows(outcome)
    variables = variables.iloc[development][variable_sets(variables)["B (32)"]]
    outcome = outcome[development]
    sets = {MAIN: variables, WITHOUT: variables.drop(columns=BIOIMPEDANCE)}
    results = pd.DataFrame(sum(Parallel(n_jobs=-2)(
        delayed(evaluate)(name, values, outcome, seed, fold, train, valid)
        for name, values in sets.items() for seed in FOLD_SEEDS
        for fold, (train, valid) in enumerate(folds(outcome, seed))), []))

    baseline = baseline_table(results)
    heading("Six classifiers on all 32 variables, mean and SD of ten repetitions of 10-fold cross-validation")
    print(baseline.round(3).to_string())
    bioimpedance = bioimpedance_table(results)
    heading(f"All 32 variables minus the {sets[WITHOUT].shape[1]} without bioimpedance, corrected 95 % interval")
    print(bioimpedance.round(3).to_string(index=False))
    baseline.round(4).to_csv(TABLES / "baseline_classifiers_32.csv")
    bioimpedance.round(4).to_csv(TABLES / "bioimpedance_value.csv", index=False)


if __name__ == "__main__":
    main()
