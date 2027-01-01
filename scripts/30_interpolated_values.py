"""Interpolated values.

Values that had apparently been filled in by interpolation, and the comparison without the variables concerned.
A value counts as interpolated when it lies exactly on a straight line between the nearest records above and below
it in the file and has more decimals than both of them. Vitamin D, visceral muscle area and the glomerular
filtration rate hold most of these values. The main comparison is repeated without these three variables and
without body protein, which is shifted in the patients recorded differently (script 19).
Output: results/tables/interpolated_values.csv, reduced_set_{best,any_size,small_sizes,minus_all,kept}.csv and
        reduced_set_perfold.csv.gz
"""
from collections import Counter
from fractions import Fraction

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import roc_auc_score

from common import (
    CLASSIFIERS, DATA, FOLD_SEEDS, LR, SEED, TABLES, TARGET, VITAMIN_D, eliminate_by_coefficient, folds,
    heading, load_data, prepare, silence, split_rows, variable_sets,
)
from grid import NONE, THREE, minus_all_variables, run_grid, summarize

VMA, GFR = "Visceral Muscle Area (VMA) (Kg)", "Glomerular Filtration Rate (GFR)"
PROTEIN = "Body Protein Content (Protein) (%)"
LEFT_OUT = [VITAMIN_D, VMA, GFR, PROTEIN]
SET_NAME = "C (28)"
LONGEST_RUN = 60
N_SHUFFLES = 40


def interpolated_rows(column):
    """Row numbers of the interpolated values in one column, given as text."""
    values = [Fraction(v) for v in column]
    decimals = [len(v.partition(".")[2].rstrip("0")) for v in column]
    # Values with many decimals were rounded when the file was written.
    tolerance = [Fraction(1, 10 ** d) if d >= 6 else 0 for d in decimals]
    rows, first = [], 0
    while first < len(values) - 2:
        last = first
        for end in range(first + 2, min(len(values), first + LONGEST_RUN + 2)):
            step = (values[end] - values[first]) / (end - first)
            between = range(first + 1, end)
            if (step != 0
                    and all(abs(values[first] + step * (k - first) - values[k]) <= tolerance[k] for k in between)
                    and any(decimals[k] > max(decimals[first], decimals[end]) for k in between)):
                last = end
        rows += range(first + 1, last)
        first = max(last, first + 1)
    return rows


def count_after_shuffling(text, outcome, seed):
    """The same count when the records of each group are put in random order."""
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(np.flatnonzero(outcome == group)) for group in (0, 1)])
    return sum(len(interpolated_rows(text[name].iloc[order].tolist())) for name in text)


def interpolated_values(variables, outcome):
    """Count the interpolated values of every variable and compare vitamin D without them."""
    text = pd.read_csv(DATA, dtype=str).drop(columns=TARGET)
    rows = {name: interpolated_rows(text[name].tolist()) for name in text}
    table = pd.DataFrame([{"variable": name, "healthy": int((outcome[found] == 0).sum()),
                           "gallstones": int((outcome[found] == 1).sum())}
                          for name, found in rows.items() if found])
    table["total"] = table["healthy"] + table["gallstones"]
    table = table.sort_values("total", ascending=False, kind="stable")
    print(table.to_string(index=False))
    print(f"Total {table['total'].sum()}")
    shuffled = Parallel(n_jobs=-2)(delayed(count_after_shuffling)(text, outcome, s) for s in range(N_SHUFFLES))
    print(f"With the records of each group shuffled {N_SHUFFLES} times: mean {np.mean(shuffled):.2f}, "
          f"largest {max(shuffled)}")

    emptied = variables.copy()
    for name, found in rows.items():
        emptied.loc[found, name] = np.nan
    refilled = emptied.interpolate()
    print(f"Largest difference after emptying and interpolating again: {(refilled - variables).abs().max().max():.1e}")

    healthy, gallstones = (emptied.loc[outcome == group, VITAMIN_D].dropna() for group in (0, 1))
    pooled = np.sqrt(((len(healthy) - 1) * healthy.var() + (len(gallstones) - 1) * gallstones.var())
                     / (len(healthy) + len(gallstones) - 2))
    print(f"Vitamin D without them: median {healthy.median():.1f} ({len(healthy)} healthy) and "
          f"{gallstones.median():.1f} ({len(gallstones)} gallstones), d = "
          f"{(healthy.mean() - gallstones.mean()) / pooled:.2f}, "
          f"p = {stats.mannwhitneyu(healthy, gallstones).pvalue:.1e}")
    table.to_csv(TABLES / "interpolated_values.csv", index=False)


def three_variables(variables, outcome, seed, fold, train_rows, valid_rows):
    """Accuracy with three variables kept by RFE-RF, and the variables and probabilities of RFE-LR."""
    silence()
    train, valid = prepare("log", variables.iloc[train_rows], variables.iloc[valid_rows])
    y_train, y_valid = outcome[train_rows], outcome[valid_rows]
    selector = RFE(RandomForestClassifier(n_estimators=50, random_state=SEED), n_features_to_select=THREE,
                   step=2).fit(train, y_train)
    a, b = selector.transform(train), selector.transform(valid)
    records = [(SET_NAME, "log", seed, fold, "RFE-RF", THREE, name,
                100 * np.mean(make().fit(a, y_train).predict(b) == y_valid)) for name, make in CLASSIFIERS.items()]
    kept = eliminate_by_coefficient(train, y_train)[THREE]
    probability = {}
    for label, columns in (("all", list(range(train.shape[1]))), ("three", kept)):
        probability[label] = CLASSIFIERS[LR]().fit(train[:, columns], y_train).predict_proba(valid[:, columns])[:, 1]
    return records, [variables.columns[k] for k in kept], (seed, valid_rows, probability)


def repeated_comparison(variables, outcome):
    results = run_grid(variables, outcome, {SET_NAME: list(variables.columns)}, ["log"])
    summarize(results, "reduced_set", TABLES)
    parts = Parallel(n_jobs=-2)(
        delayed(three_variables)(variables, outcome, seed, fold, train_rows, valid_rows)
        for seed in FOLD_SEEDS for fold, (train_rows, valid_rows) in enumerate(folds(outcome, seed)))

    heading("Three dimensions minus all variables")
    extra = pd.DataFrame([record for part in parts for record in part[0]], columns=results.columns)
    minus_all = minus_all_variables(pd.concat([results, extra]))
    print(minus_all.round(2).to_string(index=False))
    minus_all.round(4).to_csv(TABLES / "reduced_set_minus_all.csv", index=False)

    heading("Logistic regression with all variables and with three kept by RFE-LR")
    curves = pd.concat([results, extra]).query("classifier == @LR").groupby(["method", "size"])["accuracy"].mean()
    print(f"Accuracy {curves[NONE].iloc[0]:.1f} % and {curves['RFE-LR', THREE]:.1f} %")
    for label in ("all", "three"):
        scores = []
        for seed in FOLD_SEEDS:
            probability = np.zeros(len(outcome))
            for own, valid_rows, predicted in (part[2] for part in parts):
                if own == seed:
                    probability[valid_rows] = predicted[label]
            scores.append(roc_auc_score(outcome, probability))
        print(f"AUC, {label}: {np.mean(scores):.3f}")
    kept = pd.Series(Counter(name for part in parts for name in part[1]), name="training_parts")
    kept = kept.sort_values(ascending=False).rename_axis("variable")
    print(f"Training parts (of {len(parts)}) in which RFE-LR kept the variable among three")
    print(kept.to_string())
    kept.to_csv(TABLES / "reduced_set_kept.csv")


def main():
    silence()
    variables, outcome = load_data()
    heading("Values on a straight line between their neighbours")
    interpolated_values(variables, outcome)
    development, _ = split_rows(outcome)
    names = [v for v in variable_sets(variables.columns)["B (32)"] if v not in LEFT_OUT]
    repeated_comparison(variables.iloc[development][names], outcome[development])


if __name__ == "__main__":
    main()
