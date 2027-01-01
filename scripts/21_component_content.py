"""Component content.

For every variable of set B, the share of its variance reproduced by the first m principal components, averaged
over the training parts of the ten folds, next to its variance inflation factor. The same share is then
computed for three components of every method that does not use the class labels, by linear regression of the
variables on the components.
Output: results/tables/component_content.csv, component_content_three.csv
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from statsmodels.stats.outliers_influence import variance_inflation_factor

from common import (
    CRP, SEED, TABLES, VITAMIN_D, folds, heading, load_data, prepare, split_rows, variable_sets,
)
from grid import REDUCERS, THREE, UNSUPERVISED

SHOWN = [1, 3, 5, 10, 15, 20, 25]


def reproduced_share(values):
    """Share of each standardized variable's variance reproduced by the first m components, m = 1, 2, ..."""
    model = PCA(random_state=SEED).fit(values)
    contributions = model.components_**2 * model.explained_variance_[:, None]
    return np.cumsum(contributions, axis=0) / contributions.sum(axis=0)


def recovered_share(values, method):
    """Share of each variable's variance recovered by linear regression on three components of a method."""
    components = REDUCERS[method](THREE).fit_transform(values)
    design = np.column_stack([np.ones(len(components)), components])
    fitted = design @ np.linalg.lstsq(design, values, rcond=None)[0]
    return 1 - np.var(values - fitted, axis=0) / np.var(values, axis=0)


def main():
    variables, outcome = load_data()
    development, _ = split_rows(outcome)
    names = variable_sets(variables)["B (32)"]
    variables, outcome = variables.iloc[development][names], outcome[development]

    shares, inflation, three = [], [], {method: [] for method in UNSUPERVISED}
    for train, _ in folds(outcome, SEED):
        values, _ = prepare("log", variables.iloc[train], variables.iloc[train])
        shares.append(reproduced_share(values))
        inflation.append([variance_inflation_factor(values, k) for k in range(len(names))])
        for method in UNSUPERVISED:
            three[method].append(recovered_share(values, method))
    share = pd.DataFrame(100 * np.mean(shares, axis=0).T, index=names, columns=range(1, len(names) + 1))
    share.insert(0, "vif", np.mean(inflation, axis=0))

    heading("Share of variance reproduced by the first m components (%), set B, logarithm")
    print(share.sort_values("vif", ascending=False)[["vif", *SHOWN]].round(1).to_string())
    redundant = share["vif"] > 10
    print(f"\nMedian of the {redundant.sum()} variables with VIF > 10, then CRP and vitamin D")
    print(pd.DataFrame({"VIF > 10": share.loc[redundant, SHOWN].median(), CRP: share.loc[CRP, SHOWN],
                        VITAMIN_D: share.loc[VITAMIN_D, SHOWN]}).T.round(1).to_string())
    share.round(4).to_csv(TABLES / "component_content.csv", index_label="variable")

    three = pd.DataFrame({method: 100 * np.mean(parts, axis=0) for method, parts in three.items()}, index=names)
    heading("Share of variance recovered from three components of each method (%)")
    print(pd.DataFrame({"VIF > 10": three[redundant].median(), CRP: three.loc[CRP],
                        VITAMIN_D: three.loc[VITAMIN_D]}).T.round(1).to_string())
    three.round(4).to_csv(TABLES / "component_content_three.csv", index_label="variable")


if __name__ == "__main__":
    main()
