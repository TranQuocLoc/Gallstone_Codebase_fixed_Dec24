"""Accuracy and cost of logistic regression with every compression and selection method.

Two sizes per method: the best size on the first fold assignment (script 20) and three dimensions.
Accuracy is the mean and SD over the 100 folds of script 20. Training time is the whole pipeline
(logarithm and scaling, reduction, classifier) fitted on the 252 development patients, median of 5 runs;
inference time is the batch-amortized time per patient on the test set repeated 800 times, median of 7 runs.
Times depend on the computer and on what else is running, so run_all.py runs this script only with --timing.
Output: results/tables/cost.csv
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

from common import CLASSIFIERS, LR, SEED, TABLES, XGB, heading, load_data, prepare, split_rows, variable_sets
from grid import COMPRESSION, NONE, REDUCERS, SELECTION

THREE = 3
RFE_RF_SIZES = {2, 4, 6, 8, 10, 12, 16, 20, 26, 32}


class Pipeline:
    """Logarithm and scaling, then one reduction method, then a classifier."""

    def __init__(self, method, size, classifier=LR):
        self.method, self.size, self.classifier = method, size, classifier

    def fit(self, train, outcome):
        self.train = train
        values, _ = prepare("log", train, train)
        if self.method in REDUCERS:
            self.reducer = REDUCERS[self.method](self.size).fit(values, outcome)
            values = self.reducer.transform(values)
        elif self.method == "MDI":
            forest = RandomForestClassifier(n_estimators=100, random_state=SEED).fit(values, outcome)
            self.columns = np.argsort(forest.feature_importances_)[::-1][:self.size]
        elif self.method == "RFE-RF":
            selector = RFE(RandomForestClassifier(n_estimators=50, random_state=SEED),
                           n_features_to_select=self.size, step=2).fit(values, outcome)
            self.columns = np.flatnonzero(selector.support_)
        elif self.method == "RFE-LR":
            self.columns = list(range(values.shape[1]))
            while len(self.columns) > self.size:
                coefficients = CLASSIFIERS[LR]().fit(values[:, self.columns], outcome).coef_[0]
                self.columns.pop(int(np.argmin(np.abs(coefficients))))
        if self.method in SELECTION:
            values = values[:, self.columns]
        self.model = CLASSIFIERS[self.classifier]().fit(values, outcome)
        return self

    def predict_proba(self, new):
        _, values = prepare("log", self.train, new)
        if self.method in REDUCERS:
            values = self.reducer.transform(values)
        elif self.method in SELECTION:
            values = values[:, self.columns]
        return self.model.predict_proba(values)[:, 1]


def timed(pipeline, train, outcome, new):
    fits = []
    for _ in range(5):
        start = time.perf_counter()
        pipeline.fit(train, outcome)
        fits.append(1000 * (time.perf_counter() - start))
    pipeline.predict_proba(new.iloc[:100])
    predictions = []
    for _ in range(7):
        start = time.perf_counter()
        pipeline.predict_proba(new)
        predictions.append(1e6 * (time.perf_counter() - start) / len(new))
    return np.median(fits), np.median(predictions)


def configurations():
    best = pd.read_csv(TABLES / "main_comparison_best.csv", keep_default_na=False)
    best = best[(best["variables"] == "B (32)") & (best["treatment"] == "log") & (best["classifier"] == LR)]
    sizes = dict(zip(best["method"], best["size"]))
    yield "Best size", NONE, sizes[NONE], LR
    for method in [*COMPRESSION, *SELECTION]:
        yield "Best size", method, sizes[method], LR
    yield "Best size", NONE, sizes[NONE], XGB
    for method in [*COMPRESSION, *SELECTION]:
        size = 1 if method == "LDA" else THREE
        if method == "RFE-RF" and size not in RFE_RF_SIZES:
            continue
        yield "Three dimensions", method, size, LR


def main():
    variables, outcome = load_data()
    development, test = split_rows(outcome)
    names = variable_sets(variables)["B (32)"]
    train, y = variables.iloc[development][names], outcome[development]
    new = pd.concat([variables.iloc[test][names]] * 800, ignore_index=True)
    folds = pd.read_csv(TABLES / "main_comparison_perfold.csv.gz", keep_default_na=False)
    folds = folds[(folds["variables"] == "B (32)") & (folds["treatment"] == "log")]

    rows = []
    for part, method, size, classifier in configurations():
        accuracy = folds[(folds["method"] == method) & (folds["size"] == size)
                         & (folds["classifier"] == classifier)]["accuracy"]
        training, inference = timed(Pipeline(method, size, classifier), train, y, new)
        rows.append({
            "part": part, "classifier": classifier, "method": method, "size": size,
            "variables_measured": size if method in SELECTION else len(names),
            "accuracy": accuracy.mean(), "sd": accuracy.std(ddof=1),
            "training_ms": training, "inference_us": inference,
        })
    table = pd.DataFrame(rows)
    heading("Accuracy (%, mean and SD over 100 folds) and cost, 252 development patients")
    print(table.round(2).to_string(index=False))
    table.round(4).to_csv(TABLES / "cost.csv", index=False)


if __name__ == "__main__":
    main()
