"""Decision thresholds.

Every threshold of the two logistic models comes from the development set, from the predictions of the held-out
folds in the first fold assignment. The rules are those of the first analysis (scripts 05 and 06):
  default       0.5
  Youden        largest sum of sensitivity and specificity
  sensitivity   highest of 181 thresholds from 0.05 to 0.95 that still reaches a sensitivity of 85 % or 90 %
The thresholds are then applied to the test predictions of script 23, with 95 % bootstrap intervals.
Output: results/tables/thresholds.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from common import (
    CLASSIFIERS, CRP, HYPERLIPIDEMIA, LR, SEED, TABLES, VITAMIN_D, folds, heading, load_data, prepare, silence,
    split_rows, variable_sets,
)

MODELS = {"Logistic regression, 32 variables": None,
          "Logistic regression, 3 variables": [CRP, VITAMIN_D, HYPERLIPIDEMIA]}
GRID = np.linspace(0.05, 0.95, 181)
N_BOOTSTRAP = 2000


def held_out_predictions(variables, outcome):
    probability = np.zeros(len(outcome))
    for train, valid in folds(outcome, SEED):
        a, b = prepare("log", variables.iloc[train], variables.iloc[valid])
        probability[valid] = CLASSIFIERS[LR]().fit(a, outcome[train]).predict_proba(b)[:, 1]
    return probability


def rates(probability, outcome, threshold):
    """Sensitivity, specificity and accuracy in %."""
    positive = probability >= threshold
    return np.array([100 * positive[outcome == 1].mean(), 100 * (~positive[outcome == 0]).mean(),
                     100 * np.mean(positive == outcome)])


def choose(probability, outcome):
    false_positive, true_positive, thresholds = roc_curve(outcome, probability)
    chosen = {"default": 0.5, "Youden": thresholds[np.argmax(true_positive - false_positive)]}
    for target in (85, 90):
        reached = [t for t in GRID if rates(probability, outcome, t)[0] >= target]
        chosen[f"sensitivity {target} %"] = max(reached) if reached else np.nan
    return chosen


def main():
    silence()
    variables, outcome = load_data()
    development, _ = split_rows(outcome)
    variables, y = variables.iloc[development], outcome[development]
    test = pd.read_csv(TABLES / "final_test_predictions.csv")
    y_test = test["outcome"].to_numpy()
    random = np.random.RandomState(SEED)
    samples = [rows for rows in (random.randint(0, len(y_test), len(y_test)) for _ in range(N_BOOTSTRAP))
               if 0 < y_test[rows].sum() < len(y_test)]

    rows = []
    for name, columns in MODELS.items():
        columns = columns or variable_sets(variables)["B (32)"]
        held_out, probability = held_out_predictions(variables[columns], y), test[name].to_numpy()
        for rule, threshold in choose(held_out, y).items():
            on_test = rates(probability, y_test, threshold)
            low, high = np.percentile([rates(probability[s], y_test[s], threshold) for s in samples],
                                      [2.5, 97.5], axis=0)
            row = {"model": name, "rule": rule, "threshold": threshold}
            row.update(zip(("dev_sensitivity", "dev_specificity", "dev_accuracy"), rates(held_out, y, threshold)))
            for k, measure in enumerate(("sensitivity", "specificity", "accuracy")):
                row.update({measure: on_test[k], f"{measure}_low": low[k], f"{measure}_high": high[k]})
            row["referred"] = 100 * np.mean(probability >= threshold)
            rows.append(row)
    table = pd.DataFrame(rows)
    heading("Thresholds chosen on the development set and their results on the test patients (%)")
    print(table.round(3).T.to_string(header=False))
    table.round(4).to_csv(TABLES / "thresholds.csv", index=False)


if __name__ == "__main__":
    main()
