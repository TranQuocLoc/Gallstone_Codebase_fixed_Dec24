"""Every reduction method with every classifier, evaluated by repeated cross-validation."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA, FactorAnalysis, KernelPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from statsmodels.stats.multitest import multipletests

from common import (
    CLASSIFIERS, FOLD_SEEDS, SEED, corrected_interval, eliminate_by_coefficient, folds, heading,
    prepare, silence,
)

NONE = "None"
UNSUPERVISED = ["PCA", "Kernel PCA", "FA"]
COMPRESSION = [*UNSUPERVISED, "LDA"]
SELECTION = ["MDI", "RFE-RF", "RFE-LR"]
METHODS = [NONE, *COMPRESSION, *SELECTION]
SMALL = 10
THREE = 3
REDUCERS = {
    "PCA": lambda m: PCA(n_components=m, random_state=SEED),
    "Kernel PCA": lambda m: KernelPCA(n_components=m, kernel="rbf", random_state=SEED),
    "FA": lambda m: FactorAnalysis(n_components=m, max_iter=200, random_state=SEED),
    "LDA": lambda m: LinearDiscriminantAnalysis(n_components=m),
}


def reduced_versions(train, outcome, valid):
    """Yield (method, size, reduced training part, reduced validation part)."""
    n_variables = train.shape[1]
    yield NONE, n_variables, train, valid
    for method, make in REDUCERS.items():
        for size in [1] if method == "LDA" else range(1, n_variables + 1):
            reducer = make(size)
            yield method, size, reducer.fit_transform(train, outcome), reducer.transform(valid)
    forest = RandomForestClassifier(n_estimators=100, random_state=SEED).fit(train, outcome)
    order = np.argsort(forest.feature_importances_)[::-1]
    for size in range(1, n_variables + 1):
        yield "MDI", size, train[:, order[:size]], valid[:, order[:size]]
    for size in sorted(s for s in {2, 4, 6, 8, 10, 12, 16, 20, 26, 32, n_variables} if s <= n_variables):
        selector = RFE(RandomForestClassifier(n_estimators=50, random_state=SEED),
                       n_features_to_select=size, step=2).fit(train, outcome)
        yield "RFE-RF", size, selector.transform(train), selector.transform(valid)
    for size, subset in eliminate_by_coefficient(train, outcome).items():
        yield "RFE-LR", size, train[:, subset], valid[:, subset]


def evaluate_fold(variables, outcome, treatment, train_rows, valid_rows):
    silence()
    train, valid = prepare(treatment, variables.iloc[train_rows], variables.iloc[valid_rows])
    y_train, y_valid = outcome[train_rows], outcome[valid_rows]
    return [
        (method, size, name, 100 * np.mean(make().fit(a, y_train).predict(b) == y_valid))
        for method, size, a, b in reduced_versions(train, y_train, valid)
        for name, make in CLASSIFIERS.items()
    ]


def run_grid(variables, outcome, sets, treatments):
    """Return the accuracy (%) of every configuration in every fold."""
    jobs = [
        (set_name, treatment, seed, fold, train_rows, valid_rows)
        for set_name in sets
        for treatment in treatments
        for seed in FOLD_SEEDS
        for fold, (train_rows, valid_rows) in enumerate(folds(outcome, seed))
    ]
    results = Parallel(n_jobs=-2)(
        delayed(evaluate_fold)(variables[sets[job[0]]], outcome, job[1], job[4], job[5])
        for job in jobs
    )
    return pd.DataFrame(
        [(*job[:4], *record) for job, records in zip(jobs, results) for record in records],
        columns=["variables", "treatment", "fold_seed", "fold", "method", "size", "classifier",
                 "accuracy"],
    )


class Summary:
    """Best configurations and their comparison for one variable set and one treatment."""

    def __init__(self, results):
        ordered = results.sort_values(["fold_seed", "fold"])
        self.folds = {
            key: part.to_numpy()
            for key, part in ordered.groupby(["classifier", "method", "size"])["accuracy"]
        }
        self.means = (
            results.groupby(["fold_seed", "classifier", "method", "size"])["accuracy"]
            .mean().round(10).reset_index()
        )

    def best(self, seed, classifier, methods, largest=np.inf):
        """Highest mean accuracy in one fold assignment; the smallest size if several tie."""
        m = self.means
        chosen = m[(m["fold_seed"] == seed) & (m["classifier"] == classifier)
                   & m["method"].isin(methods) & (m["size"] <= largest)]
        return chosen.sort_values(["accuracy", "size"], ascending=[False, True]).iloc[0]

    def best_table(self):
        rows = []
        for classifier in CLASSIFIERS:
            for method in METHODS:
                first = self.best(SEED, classifier, [method])
                every = [self.best(s, classifier, [method])["accuracy"] for s in FOLD_SEEDS]
                rows.append({"classifier": classifier, "method": method, "size": first["size"],
                             "accuracy": first["accuracy"], "mean_of_ten": np.mean(every)})
        return pd.DataFrame(rows)

    def compare(self, compression, largest=np.inf):
        """Best selection method minus best compression method for every classifier."""
        rows = []
        for classifier in CLASSIFIERS:
            s = self.best(SEED, classifier, SELECTION, largest)
            c = self.best(SEED, classifier, compression, largest)
            mean, low, high, p = corrected_interval(
                self.folds[classifier, s["method"], s["size"]]
                - self.folds[classifier, c["method"], c["size"]]
            )
            gaps = np.array([
                self.best(seed, classifier, SELECTION, largest)["accuracy"]
                - self.best(seed, classifier, compression, largest)["accuracy"]
                for seed in FOLD_SEEDS
            ])
            rows.append({
                "classifier": classifier,
                "selection": f"{s['method']}-{s['size']}",
                "compression": f"{c['method']}-{c['size']}",
                "difference": mean, "low": low, "high": high, "p": p,
                "selection_ahead": int((gaps > 1e-9).sum()),
                "compression_ahead": int((gaps < -1e-9).sum()),
            })
        return pd.DataFrame(rows)


def minus_all_variables(results):
    """What the reduction to three dimensions (one for LDA) costs, compared with all variables."""
    folds = {key: part["accuracy"].to_numpy() for key, part in results.sort_values(["fold_seed", "fold"]).groupby(
        ["classifier", "method", "size"])}
    n_variables = results.loc[results["method"] == NONE, "size"].max()
    rows = []
    for method in METHODS:
        size = 1 if method == "LDA" else THREE
        for classifier in CLASSIFIERS:
            if (classifier, method, size) in folds:
                mean, low, high, p = corrected_interval(
                    folds[classifier, method, size] - folds[classifier, NONE, n_variables])
                rows.append({"method": method, "size": size, "classifier": classifier, "difference": mean,
                             "low": low, "high": high, "p": p})
    table = pd.DataFrame(rows)
    table["p_holm"] = multipletests(table["p"], method="holm")[1]
    return table


def summarize(results, prefix, tables):
    """Print the summary of every setting and save it as CSV files."""
    best, any_size, small = [], [], []
    for (set_name, treatment), part in results.groupby(["variables", "treatment"], sort=False):
        summary = Summary(part)
        parts = summary.best_table(), summary.compare(COMPRESSION), summary.compare(UNSUPERVISED, SMALL)
        heading(f"Variables: {set_name}; extreme values: {treatment}")
        for value, text in (("accuracy", "original folds"), ("mean_of_ten", "mean of ten fold assignments")):
            print(f"Best accuracy (%), {text}")
            print(parts[0].pivot(index="classifier", columns="method", values=value)
                  .loc[list(CLASSIFIERS), METHODS].round(2).to_string())
        print("Best selection minus best compression, any size")
        print(parts[1].round(2).to_string(index=False))
        print(f"Best selection minus best unsupervised compression, at most {SMALL} dimensions")
        print(parts[2].round(2).to_string(index=False))
        for rows, table in zip((best, any_size, small), parts):
            rows.append(table.assign(variables=set_name, treatment=treatment))
    for rows, name in ((best, "best"), (any_size, "any_size"), (small, "small_sizes")):
        pd.concat(rows).round(4).to_csv(tables / f"{prefix}_{name}.csv", index=False)
    results.round(6).to_csv(tables / f"{prefix}_perfold.csv.gz", index=False,
                            compression={"method": "gzip", "mtime": 0})
