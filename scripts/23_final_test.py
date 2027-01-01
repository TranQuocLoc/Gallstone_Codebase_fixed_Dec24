"""Final test.

Evaluation on the 64 held-out patients, with every model fitted once on the development set.
Main model: logistic regression on the 32 variables of set B, without selection or tuning.
Compact model: logistic regression on C-reactive protein, vitamin D and hyperlipidemia.
Comparators: XGBoost on set B; XGBoost on the 25 variables ranked first by MDI among all 38, untransformed,
which was the final model of our first analysis and had already been evaluated on these 64 patients.
95 % intervals and paired differences come from 2000 bootstrap resamples of the test patients, and the
intervals of the coefficients from 2000 resamples of the development patients. Every model is also refitted
200 times without three random development patients, to show how far the test results depend on them.
Output: results/tables/final_test_*.csv, final_model_coefficients.csv
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from common import (
    CLASSIFIERS, CRP, HYPERLIPIDEMIA, LR, SEED, TABLES, VITAMIN_D, XGB, heading, load_data, prepare,
    recorded_differently, silence, split_rows, variable_sets,
)

MAIN, COMPACT = "Logistic regression, 32 variables", "Logistic regression, 3 variables"
REFERENCE, FIRST_ANALYSIS = "XGBoost, 32 variables", "MDI-25 + XGBoost, all variables"
THREE = [CRP, VITAMIN_D, HYPERLIPIDEMIA]
N_BOOTSTRAP, N_REFITS, N_LEFT_OUT = 2000, 200, 3
THRESHOLDS = np.round(np.arange(0.01, 0.501, 0.01), 2)


def fit_models(variables, outcome, development, test):
    """Return the predicted probabilities of the test patients."""
    y, set_b = outcome[development], variable_sets(variables)["B (32)"]
    probability = {}
    for name, model, columns in ((MAIN, LR, set_b), (COMPACT, LR, THREE), (REFERENCE, XGB, set_b)):
        a, b = prepare("log", variables.iloc[development][columns], variables.iloc[test][columns])
        probability[name] = CLASSIFIERS[model]().fit(a, y).predict_proba(b)[:, 1]
    uncorrected, _ = load_data(corrected=False)
    a, b = prepare("unchanged", uncorrected.iloc[development], uncorrected.iloc[test])
    forest = RandomForestClassifier(n_estimators=100, random_state=SEED).fit(a, y)
    top = np.argsort(forest.feature_importances_)[::-1][:25]
    probability[FIRST_ANALYSIS] = CLASSIFIERS[XGB]().fit(a[:, top], y).predict_proba(b[:, top])[:, 1]
    return probability


def logistic_coefficients(variables, outcome, development):
    """Coefficients of both logistic models per standard deviation, with bootstrap intervals."""
    tables, y = [], outcome[development]
    for name, columns in ((MAIN, variable_sets(variables)["B (32)"]), (COMPACT, THREE)):
        values, _ = prepare("log", variables.iloc[development][columns], variables.iloc[development][columns])
        fits = []
        for rows in [np.arange(len(y)), *resamples(y)]:
            model = CLASSIFIERS[LR]().fit(values[rows], y[rows])
            fits.append([model.intercept_[0], *model.coef_[0]])
        low, high = np.percentile(fits[1:], [2.5, 97.5], axis=0)
        tables.append(pd.DataFrame({"model": name, "variable": ["Intercept", *columns],
                                    "coefficient": fits[0], "low": low, "high": high}))
    return pd.concat(tables)


def refit_without_some(variables, outcome, development, test, seed):
    """Test accuracy and AUC of every model after leaving out a few random development patients."""
    silence()
    kept = np.random.RandomState(seed).permutation(len(development))[N_LEFT_OUT:]
    probability = fit_models(variables, outcome, development[np.sort(kept)], test)
    return [{"model": name, "accuracy": 100 * np.mean((p >= 0.5) == outcome[test]),
             "auc": roc_auc_score(outcome[test], p)} for name, p in probability.items()]


def calibration(probability, outcome):
    """Calibration slope, and intercept with the slope fixed at 1."""
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    log_odds, binomial = np.log(p / (1 - p)), sm.families.Binomial()
    slope = sm.GLM(outcome, sm.add_constant(log_odds), family=binomial).fit().params[1]
    intercept = sm.GLM(outcome, np.ones(len(outcome)), family=binomial, offset=log_odds).fit().params[0]
    return slope, intercept


def measures(probability, outcome):
    positive = probability >= 0.5
    slope, intercept = calibration(probability, outcome)
    return {
        "accuracy": 100 * np.mean(positive == outcome),
        "sensitivity": 100 * positive[outcome == 1].mean(),
        "specificity": 100 * (~positive[outcome == 0]).mean(),
        "auc": roc_auc_score(outcome, probability),
        "brier": np.mean((probability - outcome) ** 2),
        "slope": slope, "intercept": intercept,
    }


def resamples(outcome):
    random, drawn = np.random.RandomState(SEED), []
    while len(drawn) < N_BOOTSTRAP:
        rows = random.randint(0, len(outcome), len(outcome))
        if 0 < outcome[rows].sum() < len(outcome):
            drawn.append(rows)
    return drawn


def mcnemar(first, second):
    only_first, only_second = np.sum(first & ~second), np.sum(~first & second)
    n = only_first + only_second
    return only_first, only_second, stats.binomtest(only_first, n, 0.5).pvalue if n else 1.0


def net_benefit(probability, outcome, threshold):
    referred = probability >= threshold
    return (np.mean(referred & (outcome == 1))
            - np.mean(referred & (outcome == 0)) * threshold / (1 - threshold))


def main():
    silence()
    variables, outcome = load_data()
    development, test = split_rows(outcome)
    probability = fit_models(variables, outcome, development, test)
    coefficients = logistic_coefficients(variables, outcome, development)
    y, samples = outcome[test], resamples(outcome[test])
    point = {name: measures(p, y) for name, p in probability.items()}
    bootstrap = {name: pd.DataFrame([measures(p[s], y[s]) for s in samples])
                 for name, p in probability.items()}

    heading(f"{len(test)} test patients, {y.sum()} with gallstones; {len(development)} development patients")
    rows = []
    for name in probability:
        low, high = np.percentile(bootstrap[name], [2.5, 97.5], axis=0)
        rows.append(pd.DataFrame({"model": name, "measure": point[name].keys(),
                                  "value": point[name].values(), "low": low, "high": high}))
    metrics = pd.concat(rows)
    print(metrics.round(3).to_string(index=False))

    heading(f"Difference from {REFERENCE}")
    rows = []
    for name in (MAIN, COMPACT, FIRST_ANALYSIS):
        for measure in ("accuracy", "auc", "brier"):
            low, high = np.percentile(bootstrap[name][measure] - bootstrap[REFERENCE][measure], [2.5, 97.5])
            rows.append({"model": name, "measure": measure, "low": low, "high": high,
                         "difference": point[name][measure] - point[REFERENCE][measure]})
        correct = {key: (probability[key] >= 0.5) == y for key in (name, REFERENCE)}
        first, second, p = mcnemar(correct[name], correct[REFERENCE])
        print(f"{name}: right alone {first}, {REFERENCE} right alone {second}, McNemar p = {p:.3f}")
        rows.append({"model": name, "measure": "McNemar p", "difference": p})
    differences = pd.DataFrame(rows)[["model", "measure", "difference", "low", "high"]]
    print(differences.round(3).to_string(index=False))

    differently = np.logical_or(*recorded_differently())[test]
    heading("AUC against the healthy group, by recording of the gallstone patients")
    rows = []
    for name, p in probability.items():
        for label, group in (("alike", ~differently), ("differently", differently)):
            kept = (y == 0) | group
            rows.append({"model": name, "recorded": label, "patients": int(y[group].sum()),
                         "auc": roc_auc_score(y[kept], p[kept])})
    by_recording = pd.DataFrame(rows)
    print(by_recording.round(3).to_string(index=False))

    strategies = {"Refer all": np.ones(len(y)), **probability}
    benefit = pd.DataFrame({"threshold": THRESHOLDS, **{
        name: [net_benefit(p, y, t) for t in THRESHOLDS] for name, p in strategies.items()}})
    heading("Net benefit")
    print(benefit[benefit["threshold"].isin([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5])].round(3).to_string(index=False))
    for name in probability:
        below = benefit[name] <= np.maximum(benefit["Refer all"], 0)
        start = benefit.loc[below, "threshold"].max()
        print(f"{name}: above both default strategies at every threshold after {start:.2f}")

    refits = pd.DataFrame(sum(Parallel(n_jobs=-2)(
        delayed(refit_without_some)(variables, outcome, development, test, seed) for seed in range(N_REFITS)), []))
    stability = refits.groupby("model", sort=False).describe(percentiles=[0.025, 0.5, 0.975])
    stability = stability.loc[:, (slice(None), ["min", "2.5%", "50%", "97.5%", "max"])]
    stability.columns = [" ".join(column) for column in stability.columns]
    heading(f"Test results of {N_REFITS} refits without {N_LEFT_OUT} random development patients")
    print(stability.round(3).T.to_string())

    predictions = pd.DataFrame({"row": test, "outcome": y, **probability})
    for table, name in ((metrics, "final_test_metrics"), (differences, "final_test_differences"),
                        (by_recording, "final_test_by_recording"), (benefit, "final_test_net_benefit"),
                        (predictions, "final_test_predictions"), (coefficients, "final_model_coefficients"),
                        (stability.reset_index(), "final_test_stability")):
        table.round(6).to_csv(TABLES / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
