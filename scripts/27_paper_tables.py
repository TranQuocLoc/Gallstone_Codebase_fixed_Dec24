"""Tables of the paper, from the results of scripts 18 to 25.

Accuracies are the mean and standard deviation of the ten repetitions of 10-fold cross-validation, at the size
chosen on the first assignment, as in the comparisons of scripts 18 and 20. Numbers are rounded half up.
Output: results/tables/paper_{univariate_odds_ratios,comparison,differences,minus_all,logistic_minus_others,
        final_test,variables}.csv
"""
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from common import CATEGORICAL, CLASSIFIERS, LR, TABLES, corrected_interval, handle_extremes, heading, load_data
from grid import METHODS, NONE

MAIN, COMPACT = "Logistic regression, 32 variables", "Logistic regression, 3 variables"
THREE = 3


def rounded(value, digits=1):
    return str(Decimal(repr(float(value))).quantize(Decimal(10) ** -digits, rounding=ROUND_HALF_UP))


def interval(row, digits=1, value="difference"):
    return f"{rounded(row[value], digits)} ({rounded(row['low'], digits)} to {rounded(row['high'], digits)})"


def main_setting(table):
    return table[(table["variables"] == "B (32)") & (table["treatment"] == "log")]


def univariate_odds_ratios():
    """Odds ratio per standard deviation of every continuous variable, all 319 patients."""
    variables, outcome = load_data()
    values, _ = handle_extremes("log", variables, variables)
    rows = []
    for name in values.columns.drop(CATEGORICAL):
        standardized = (values[name] - values[name].mean()) / values[name].std()
        fit = sm.Logit(outcome, sm.add_constant(standardized)).fit(disp=0)
        low, high = np.exp(fit.conf_int().loc[name])
        rows.append({"variable": name, "odds_ratio": np.exp(fit.params[name]), "low": low, "high": high,
                     "p": fit.pvalues[name]})
    table = pd.DataFrame(rows)
    table["p_holm"] = multipletests(table["p"], method="holm")[1]
    return table.sort_values("p")


def comparison_table(results, best):
    """Accuracy of every method with every classifier at its best size and at three dimensions.

    The SD is that of the ten repetitions of 10-fold cross-validation.
    """
    repetitions = results.groupby(["classifier", "method", "size", "fold_seed"])["accuracy"].mean()
    summary = repetitions.groupby(["classifier", "method", "size"]).agg(["mean", "std"])
    sizes = best.set_index(["classifier", "method"])["size"]
    rows = []
    for block in ("best size", "three dimensions"):
        for method in METHODS:
            for classifier in CLASSIFIERS:
                size = sizes[classifier, method]
                if block == "three dimensions":
                    size = 1 if method == "LDA" else THREE
                    if (classifier, method, size) not in summary.index:
                        continue
                mean, sd = summary.loc[(classifier, method, size)]
                rows.append({"block": block, "method": method, "classifier": classifier, "size": size,
                             "mean": mean, "sd": sd, "text": f"{rounded(mean)} ± {rounded(sd)}"})
    return pd.DataFrame(rows)


def minus_all_variables(results):
    """What the reduction to three dimensions (one for LDA) costs, compared with all 32 variables."""
    folds = {key: part["accuracy"].to_numpy() for key, part in results.sort_values(["fold_seed", "fold"]).groupby(
        ["classifier", "method", "size"])}
    rows = []
    for method in METHODS:
        size = 1 if method == "LDA" else THREE
        for classifier in CLASSIFIERS:
            if (classifier, method, size) in folds:
                mean, low, high, p = corrected_interval(
                    folds[classifier, method, size] - folds[classifier, NONE, results["size"].max()])
                rows.append({"method": method, "size": size, "classifier": classifier, "difference": mean,
                             "low": low, "high": high, "p": p})
    table = pd.DataFrame(rows)
    table["p_holm"] = multipletests(table["p"], method="holm")[1]
    return table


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


def final_test_table(metrics):
    """Every model on the test patients, with 95 % bootstrap intervals."""
    digits = {"accuracy": 1, "sensitivity": 1, "specificity": 1, "auc": 3, "brier": 3, "slope": 2, "intercept": 2}
    metrics = metrics.assign(text=[interval(row, digits[row["measure"]], "value") for _, row in metrics.iterrows()])
    return metrics.pivot(index="model", columns="measure", values="text").loc[
        metrics["model"].unique(), list(digits)].reset_index()


def variables_table():
    """The 32 variables: overlap, content of the first five components, selection and odds ratios."""
    content = pd.read_csv(TABLES / "component_content.csv", index_col="variable")
    frequency = pd.read_csv(TABLES / "selection_frequency.csv", index_col="variable")
    coefficients = pd.read_csv(TABLES / "final_model_coefficients.csv").set_index(["model", "variable"])
    ratios = np.exp(coefficients).rename(columns={"coefficient": "odds_ratio"})
    table = pd.DataFrame({"vif": content["vif"], "five_components": content["5"]})
    for column in ("MDI, 10", "RFE-RF, 10", "RFE-LR, 10", "RFE-LR, 3"):
        table[column] = frequency[column]
    for model in (MAIN, COMPACT):
        for column in ("odds_ratio", "low", "high"):
            table[f"{model}, {column}"] = ratios.loc[model, column]
    order = coefficients.loc[MAIN, "coefficient"].abs()
    return table.loc[order.drop("Intercept").sort_values(ascending=False).index]


def main():
    main_results = pd.read_csv(TABLES / "main_comparison_perfold.csv.gz", keep_default_na=False)
    extreme_results = pd.read_csv(TABLES / "extreme_values_perfold.csv.gz", keep_default_na=False)
    three = pd.read_csv(TABLES / "rfe_rf_three_perfold.csv")

    univariate = univariate_odds_ratios()
    heading("Univariate odds ratios per standard deviation, 319 patients")
    print(univariate.round(3).to_string(index=False))

    comparison = comparison_table(pd.concat([main_setting(main_results), three]), main_setting(
        pd.read_csv(TABLES / "main_comparison_best.csv", keep_default_na=False)))
    heading("Accuracy (%), mean ± SD of ten repetitions, with the size in brackets")
    for block, part in comparison.groupby("block", sort=False):
        part = part.assign(text=part["text"] + " (" + part["size"].astype(str) + ")")
        print(f"\n{block}")
        print(part.pivot(index="method", columns="classifier", values="text")
              .reindex(index=[m for m in METHODS if m in set(part["method"])], columns=CLASSIFIERS).to_string())

    differences = pd.concat([main_setting(pd.read_csv(TABLES / f"main_comparison_{name}.csv")).assign(block=block)
                             for name, block in (("any_size", "any size"), ("small_sizes", "at most ten"))])
    differences["text"] = [interval(row) for _, row in differences.iterrows()]
    heading("Best selection minus best compression, percentage points with 95 % intervals")
    print(differences[["block", "classifier", "selection", "compression", "text"]].to_string(index=False))

    minus_all = minus_all_variables(pd.concat([main_setting(main_results), three]))
    minus_all["text"] = [interval(row) for _, row in minus_all.iterrows()]
    heading("Three dimensions minus all 32 variables, percentage points with 95 % intervals")
    print(minus_all.pivot(index="method", columns="classifier", values="text")
          .reindex(index=[m for m in METHODS if m in set(minus_all["method"])], columns=CLASSIFIERS).to_string())
    losses = minus_all[minus_all["high"] < 0]
    print(f"\nIntervals below zero, and those with p < 0.05 after Holm correction for {len(minus_all)} comparisons")
    for method, part in losses.groupby("method", sort=False):
        print(f"{method}: {len(part)}, {(part['p_holm'] < 0.05).sum()}")

    others = logistic_minus_others(pd.concat([main_results, extreme_results]))
    heading("Logistic regression minus each classifier, all variables of the set")
    print(others.round(2).to_string(index=False))

    final_test = final_test_table(pd.read_csv(TABLES / "final_test_metrics.csv"))
    heading("Test patients, with 95 % bootstrap intervals")
    print(final_test.T.to_string(header=False))

    variables = variables_table()
    heading("The 32 variables, sorted by the size of their coefficient in the main model")
    print(variables.round(2).to_string())

    univariate.round(6).to_csv(TABLES / "paper_univariate_odds_ratios.csv", index=False)
    comparison.round(4).to_csv(TABLES / "paper_comparison.csv", index=False)
    differences.to_csv(TABLES / "paper_differences.csv", index=False)
    minus_all.to_csv(TABLES / "paper_minus_all.csv", index=False)
    others.round(4).to_csv(TABLES / "paper_logistic_minus_others.csv", index=False)
    final_test.to_csv(TABLES / "paper_final_test.csv", index=False)
    variables.round(4).to_csv(TABLES / "paper_variables.csv")


if __name__ == "__main__":
    main()
