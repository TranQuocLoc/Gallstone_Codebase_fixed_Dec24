"""Summary tables of the main analysis, from the results of scripts 18, 20 and 23.

Accuracy is the mean and standard deviation over the 100 folds (ten assignments) at the size chosen on the
first assignment, as in the comparisons of scripts 18 and 20. Numbers are rounded half up.
Output: results/tables/paper_comparison.csv, paper_three_dimensions.csv, paper_logistic_minus_others.csv,
        paper_final_test.csv, paper_odds_ratios.csv
"""
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd

from common import CLASSIFIERS, LR, TABLES, corrected_interval, heading
from grid import NONE, METHODS


def rounded(value, digits=1):
    return str(Decimal(repr(float(value))).quantize(Decimal(10) ** -digits, rounding=ROUND_HALF_UP))


def accuracy(folds, classifier, configuration):
    method, size = configuration.rsplit("-", 1)
    values = folds[classifier, method, int(size)]
    return f"{configuration} {rounded(values.mean())} ± {rounded(values.std(ddof=1))}"


def interval(row, digits=1, value="difference"):
    return f"{rounded(row[value], digits)} ({rounded(row['low'], digits)} to {rounded(row['high'], digits)})"


def comparison_table(results, any_size, small):
    """Every classifier: all variables, best compression and selection, and their difference."""
    ordered = results.sort_values(["fold_seed", "fold"])
    folds = {key: part.to_numpy() for key, part in ordered.groupby(["classifier", "method", "size"])["accuracy"]}
    rows = []
    for classifier in CLASSIFIERS:
        every = folds[classifier, NONE, results["size"].max()]
        a = any_size.set_index("classifier").loc[classifier]
        s = small.set_index("classifier").loc[classifier]
        rows.append({
            "classifier": classifier,
            "all variables": f"{rounded(every.mean())} ± {rounded(every.std(ddof=1))}",
            "best compression": accuracy(folds, classifier, a["compression"]),
            "best selection": accuracy(folds, classifier, a["selection"]),
            "difference": interval(a),
            "compression, m <= 10": accuracy(folds, classifier, s["compression"]),
            "selection, m <= 10": accuracy(folds, classifier, s["selection"]),
            "difference, m <= 10": interval(s),
        })
    return pd.DataFrame(rows)


def logistic_minus_others(results):
    """Logistic regression minus every other classifier, all variables of each set, per treatment."""
    rows = []
    every = results[results["method"] == NONE].sort_values(["fold_seed", "fold"])
    for (variables, treatment), part in every.groupby(["variables", "treatment"], sort=False):
        wide = part.pivot_table(index=["fold_seed", "fold"], columns="classifier", values="accuracy")
        for classifier in CLASSIFIERS:
            if classifier != LR:
                mean, low, high, p = corrected_interval((wide[LR] - wide[classifier]).to_numpy())
                rows.append({"variables": variables, "treatment": treatment, "classifier": classifier,
                             "difference": mean, "low": low, "high": high, "p": p})
    return pd.DataFrame(rows)


def three_dimensions(results):
    """Mean accuracy (%) of every method at three dimensions (LDA at its single one) over the 100 folds."""
    sized = results[(results["size"] == 3) | (results["method"] == "LDA") | (results["method"] == NONE)]
    table = sized.groupby(["classifier", "method"])["accuracy"].mean().unstack()
    return table.loc[list(CLASSIFIERS), [m for m in METHODS if m in table]].reset_index()


def odds_ratios(coefficients):
    """Odds ratio per standard deviation, with the bootstrap interval of the coefficient."""
    table = coefficients[coefficients["variable"] != "Intercept"].copy()
    table[["odds_ratio", "low", "high"]] = np.exp(table[["coefficient", "low", "high"]])
    table = table.assign(size=table["coefficient"].abs()).sort_values(["model", "size"], ascending=[True, False])
    return table[["model", "variable", "odds_ratio", "low", "high"]]


def final_test_table(metrics):
    """Every model on the test patients, with 95 % bootstrap intervals."""
    digits = {"accuracy": 1, "sensitivity": 1, "specificity": 1, "auc": 3, "brier": 3, "slope": 2, "intercept": 2}
    metrics = metrics.assign(text=[interval(row, digits[row["measure"]], "value") for _, row in metrics.iterrows()])
    return metrics.pivot(index="model", columns="measure", values="text").loc[
        metrics["model"].unique(), list(digits)].reset_index()


def main():
    main_results = pd.read_csv(TABLES / "main_comparison_perfold.csv.gz", keep_default_na=False)
    extreme_results = pd.read_csv(TABLES / "extreme_values_perfold.csv.gz", keep_default_na=False)
    chosen = (main_results["variables"] == "B (32)") & (main_results["treatment"] == "log")
    def pick(table):
        return table[(table["variables"] == "B (32)") & (table["treatment"] == "log")]

    comparison = comparison_table(
        main_results[chosen],
        pick(pd.read_csv(TABLES / "main_comparison_any_size.csv")),
        pick(pd.read_csv(TABLES / "main_comparison_small_sizes.csv")),
    )
    heading("Set B, logarithm: accuracy (%) as mean ± SD over 100 folds, differences with 95 % intervals")
    print(comparison.to_string(index=False))

    three = three_dimensions(main_results[chosen])
    heading("Set B, logarithm: accuracy (%) at three dimensions, mean over 100 folds")
    print(three.round(1).to_string(index=False))

    differences = logistic_minus_others(pd.concat([main_results, extreme_results]))
    heading("Logistic regression minus each classifier, all variables of the set")
    print(differences.round(2).to_string(index=False))

    final_test = final_test_table(pd.read_csv(TABLES / "final_test_metrics.csv"))
    heading("Test patients, with 95 % bootstrap intervals")
    print(final_test.T.to_string(header=False))

    ratios = odds_ratios(pd.read_csv(TABLES / "final_model_coefficients.csv"))
    heading("Odds ratios per standard deviation, 95 % bootstrap intervals")
    print(ratios.round(2).to_string(index=False))

    comparison.to_csv(TABLES / "paper_comparison.csv", index=False)
    three.round(4).to_csv(TABLES / "paper_three_dimensions.csv", index=False)
    ratios.round(4).to_csv(TABLES / "paper_odds_ratios.csv", index=False)
    final_test.to_csv(TABLES / "paper_final_test.csv", index=False)
    differences.round(4).to_csv(TABLES / "paper_logistic_minus_others.csv", index=False)


if __name__ == "__main__":
    main()
