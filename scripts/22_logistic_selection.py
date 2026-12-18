"""How many variables does logistic regression need?

Recursive elimination by the smallest logistic coefficient (Guyon et al., 2002, used a linear classifier in the
same way), on the imaging-free sets A and B. In the nested estimate the size is chosen inside every training
part by 10-fold cross-validation, so the outer folds judge the whole procedure.
  highest accuracy      the size with the highest accuracy, the smallest if several tie
  one standard error    the smallest size within one standard error of the highest accuracy
Output: results/tables/logistic_selection_*.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from common import (
    CLASSIFIERS, FOLD_SEEDS, LR, N_FOLDS, SEED, TABLES, XGB, corrected_interval,
    eliminate_by_coefficient, folds, heading, load_data, prepare, silence, split_rows, variable_sets,
)
from grid import NONE

TREATMENTS = ["log", "unchanged", "Tukey"]
RULES = ["highest accuracy", "one standard error"]
SHOWN = [1, 2, 3, 5, 8, 10, 15, 20, 25]


def predictions_by_size(train, y_train, valid):
    """Predicted probability of the validation part for every size, and the subsets."""
    subsets = eliminate_by_coefficient(train, y_train)
    return subsets, {
        size: CLASSIFIERS[LR]().fit(train[:, s], y_train).predict_proba(valid[:, s])[:, 1]
        for size, s in subsets.items()
    }


def choose_sizes(variables, outcome, treatment):
    """Size chosen by each rule with 10-fold cross-validation."""
    correct = []
    for train, valid in folds(outcome, SEED):
        a, b = prepare(treatment, variables.iloc[train], variables.iloc[valid])
        _, probability = predictions_by_size(a, outcome[train], b)
        correct.append([np.mean((probability[m] > 0.5) == outcome[valid]) for m in sorted(probability)])
    correct = np.array(correct)
    mean = correct.mean(axis=0).round(12)
    best = int(np.argmax(mean))
    error = correct[:, best].std(ddof=1) / np.sqrt(N_FOLDS)
    return dict(zip(RULES, (best + 1, int(np.argmax(mean >= mean[best] - error)) + 1)))


def scores(probability, outcome):
    positive = probability > 0.5
    return (100 * np.mean(positive == outcome), roc_auc_score(outcome, probability),
            100 * positive[outcome == 1].mean(), 100 * (~positive[outcome == 0]).mean())


def evaluate_fold(variables, outcome, treatment, train, valid):
    silence()
    a, b = prepare(treatment, variables.iloc[train], variables.iloc[valid])
    subsets, probability = predictions_by_size(a, outcome[train], b)
    sizes = choose_sizes(variables.iloc[train], outcome[train], treatment)
    records = [("fixed size", m, *scores(p, outcome[valid])) for m, p in probability.items()]
    records += [(rule, m, *scores(probability[m], outcome[valid])) for rule, m in sizes.items()]
    chosen = {rule: list(variables.columns[subsets[m]]) for rule, m in sizes.items()}
    return records, chosen


def run(variables, outcome, sets):
    jobs = [(name, treatment, seed, fold, train, valid)
            for name in sets for treatment in TREATMENTS for seed in FOLD_SEEDS
            for fold, (train, valid) in enumerate(folds(outcome, seed))]
    results = Parallel(n_jobs=-2)(
        delayed(evaluate_fold)(variables[sets[j[0]]], outcome, j[1], j[4], j[5]) for j in jobs
    )
    table = pd.DataFrame(
        [(*job[:4], *record) for job, (records, _) in zip(jobs, results) for record in records],
        columns=["variables", "treatment", "fold_seed", "fold", "rule", "size", "accuracy", "auc",
                 "sensitivity", "specificity"],
    )
    chosen = [(job[0], job[1], rule, variable) for job, (_, subsets) in zip(jobs, results)
              for rule, names in subsets.items() for variable in names]
    return table, pd.DataFrame(chosen, columns=["variables", "treatment", "rule", "variable"])


def compare_nested(table):
    """Nested estimates and their difference from models with all variables of the set, on the same folds."""
    grid = pd.read_csv(TABLES / "main_comparison_perfold.csv.gz", keep_default_na=False)
    rows = []
    for (name, treatment, rule), part in table[table["rule"].isin(RULES)].groupby(
            ["variables", "treatment", "rule"], sort=False):
        part = part.sort_values(["fold_seed", "fold"])
        row = {"variables": name, "treatment": treatment, "rule": rule,
               **part[["accuracy", "auc", "sensitivity", "specificity"]].mean(),
               "median_size": part["size"].median(), "size_q1": part["size"].quantile(0.25),
               "size_q3": part["size"].quantile(0.75)}
        for other in (XGB, LR):
            reference = grid[(grid["variables"] == name) & (grid["treatment"] == treatment)
                             & (grid["classifier"] == other) & (grid["method"] == NONE)]
            reference = reference.sort_values(["fold_seed", "fold"])["accuracy"].to_numpy()
            mean, low, high, _ = corrected_interval(part["accuracy"].to_numpy() - reference)
            row.update({f"minus {other}": mean, f"minus {other}, low": low, f"minus {other}, high": high})
        rows.append(row)
    return pd.DataFrame(rows)


def variables_kept(variables, outcome, sets, chosen):
    """Order of elimination on the whole development set and how often each variable is chosen."""
    rows = []
    for name, columns in sets.items():
        values, _ = prepare("log", variables[columns], variables[columns])
        subsets = eliminate_by_coefficient(values, outcome)
        smallest = {columns[k]: size for size in sorted(subsets, reverse=True) for k in subsets[size]}
        counts = chosen[(chosen["variables"] == name) & (chosen["treatment"] == "log")]
        counts = counts.groupby(["rule", "variable"]).size()
        for variable, size in sorted(smallest.items(), key=lambda item: item[1]):
            rows.append({"variables": name, "variable": variable, "kept_down_to_size": size,
                         **{f"chosen_%, {rule}": counts.get((rule, variable), 0) for rule in RULES}})
        print(f"{name}: size chosen on the development set {choose_sizes(variables[columns], outcome, 'log')}")
    return pd.DataFrame(rows)


def main():
    silence()
    variables, outcome = load_data()
    development, _ = split_rows(outcome)
    variables, outcome = variables.iloc[development], outcome[development]
    sets = variable_sets(variables)
    sets = {name: sets[name] for name in ("B (32)", "A (36)")}

    table, chosen = run(variables, outcome, sets)
    by_size = table[table["rule"] == "fixed size"].groupby(["variables", "treatment", "size"], sort=False)[
        ["accuracy", "auc", "sensitivity", "specificity"]].mean().reset_index()
    by_size.round(4).to_csv(TABLES / "logistic_selection_sizes.csv", index=False)
    heading("Accuracy (%) and AUC by size, mean of ten fold assignments")
    print(by_size[by_size["size"].isin([*SHOWN, *map(len, sets.values())])].pivot(
        index="size", columns=["variables", "treatment"], values=["accuracy", "auc"]).round(3).T.to_string())

    heading("Nested estimates")
    nested = compare_nested(table)
    print(nested.round(3).T.to_string(header=False))
    nested.round(4).to_csv(TABLES / "logistic_selection_nested.csv", index=False)

    heading("Variables, logarithm")
    kept = variables_kept(variables, outcome, sets, chosen)
    print(kept.to_string(index=False))
    kept.to_csv(TABLES / "logistic_selection_variables.csv", index=False)


if __name__ == "__main__":
    main()
