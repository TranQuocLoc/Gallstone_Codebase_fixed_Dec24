"""How stable is the selection across the training parts?

Every selection method keeps 3, 10 and 20 of the 32 variables in each training part of the ten fold
assignments. Two subsets are compared by the Jaccard index, the number of shared variables divided by the
number in either subset (1 = identical, 0 = nothing in common). The index is averaged over the 45 pairs of
folds of every assignment and compared with the value expected for random subsets of the same size.
The grid of script 20 evaluates RFE-RF at even sizes only, so the accuracy of the six classifiers on the three
variables kept by RFE-RF is computed here, on the same folds.
Output: results/tables/selection_stability.csv, selection_frequency.csv, rfe_rf_three_perfold.csv
"""
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import hypergeom
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

from common import (
    CLASSIFIERS, FOLD_SEEDS, SEED, TABLES, eliminate_by_coefficient, folds, heading, load_data, prepare, silence,
    split_rows, variable_sets,
)
from grid import SELECTION

SIZES = [3, 10, 20]


def select(train, outcome):
    """Return the kept column numbers of every method and size."""
    forest = RandomForestClassifier(n_estimators=100, random_state=SEED).fit(train, outcome)
    order = np.argsort(forest.feature_importances_)[::-1]
    by_coefficient = eliminate_by_coefficient(train, outcome)
    kept = {}
    for size in SIZES:
        selector = RFE(RandomForestClassifier(n_estimators=50, random_state=SEED),
                       n_features_to_select=size, step=2).fit(train, outcome)
        kept["MDI", size] = frozenset(order[:size])
        kept["RFE-RF", size] = frozenset(np.flatnonzero(selector.support_))
        kept["RFE-LR", size] = frozenset(by_coefficient[size])
    return kept


def select_in_fold(variables, outcome, train_rows, valid_rows):
    silence()
    train, valid = prepare("log", variables.iloc[train_rows], variables.iloc[valid_rows])
    kept = select(train, outcome[train_rows])
    columns = sorted(kept["RFE-RF", 3])
    accuracy = {name: 100 * np.mean(make().fit(train[:, columns], outcome[train_rows]).predict(valid[:, columns])
                                    == outcome[valid_rows]) for name, make in CLASSIFIERS.items()}
    return kept, accuracy


def expected_by_chance(size, n_variables):
    shared = np.arange(size + 1)
    return float(np.sum(hypergeom(n_variables, size, size).pmf(shared) * shared / (2 * size - shared)))


def main():
    variables, outcome = load_data()
    development, _ = split_rows(outcome)
    names = variable_sets(variables)["B (32)"]
    variables, outcome = variables.iloc[development][names], outcome[development]

    jobs = [(seed, fold, train, valid) for seed in FOLD_SEEDS
            for fold, (train, valid) in enumerate(folds(outcome, seed))]
    results = Parallel(n_jobs=-2)(delayed(select_in_fold)(variables, outcome, train, valid)
                                  for _, _, train, valid in jobs)
    subsets = [kept for kept, _ in results]
    rfe_rf = pd.DataFrame([{"variables": "B (32)", "treatment": "log", "fold_seed": seed, "fold": fold,
                            "method": "RFE-RF", "size": 3, "classifier": name, "accuracy": value}
                           for (seed, fold, _, _), (_, accuracy) in zip(jobs, results)
                           for name, value in accuracy.items()])
    whole, _ = prepare("log", variables, variables)
    final = select(whole, outcome)

    rows, frequency = [], pd.DataFrame(index=pd.Index(names, name="variable"))
    for method in SELECTION:
        for size in SIZES:
            index = [len(a & b) / len(a | b) for seed in FOLD_SEEDS for a, b in combinations(
                [s[method, size] for (own, *_), s in zip(jobs, subsets) if own == seed], 2)]
            counts = np.array([sum(k in s[method, size] for s in subsets) for k in range(len(names))])
            frequency[f"{method}, {size}"] = counts
            frequency[f"{method}, {size}, development set"] = [k in final[method, size] for k in range(len(names))]
            rows.append({"method": method, "size": size, "pairs": len(index), "jaccard": np.mean(index),
                         "lowest": np.min(index), "highest": np.max(index),
                         "chance": expected_by_chance(size, len(names)),
                         "in_every_fold": int((counts == len(jobs)).sum()),
                         "in_any_fold": int((counts > 0).sum())})
    stability = pd.DataFrame(rows)
    heading("Jaccard index between folds, mean over ten fold assignments")
    print(stability.round(3).to_string(index=False))
    heading(f"Number of the {len(jobs)} training parts in which each variable is kept")
    shown = [f"{method}, {size}" for method in SELECTION for size in SIZES]
    print(frequency[shown].sort_values("RFE-LR, 3", ascending=False).to_string())
    for method in SELECTION:
        kept = [names[k] for k in sorted(final[method, 3])]
        print(f"{method}, 3 variables on the whole development set: {', '.join(kept)}")
    heading("Accuracy (%) with the three variables kept by RFE-RF, mean over 100 folds")
    print(rfe_rf.groupby("classifier", sort=False)["accuracy"].mean().round(1).to_string())
    stability.round(4).to_csv(TABLES / "selection_stability.csv", index=False)
    rfe_rf.round(6).to_csv(TABLES / "rfe_rf_three_perfold.csv", index=False)
    frequency.to_csv(TABLES / "selection_frequency.csv")


if __name__ == "__main__":
    main()
