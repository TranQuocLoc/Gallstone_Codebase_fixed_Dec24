"""Data, preprocessing, models and statistics shared by scripts 18 to 30."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "gallstone_uci.csv"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

SEED = 42
N_FOLDS = 10
FOLD_SEEDS = [SEED, *range(1, 10)]

TARGET = "Gallstone Status"
CRP, VITAMIN_D, HYPERLIPIDEMIA = "C-Reactive Protein (CRP)", "Vitamin D", "Hyperlipidemia"
BMI, OBESITY = "Body Mass Index (BMI)", "Obesity (%)"
HEPATIC_FAT = "Hepatic Fat Accumulation (HFA)"
ECF_RATIO = "Extracellular Fluid/Total Body Water (ECF/TBW)"
ECW, ICW, BONE = "Extracellular Water (ECW)", "Intracellular Water (ICW)", "Bone Mass (BM)"

CATEGORICAL = [
    "Gender", "Comorbidity", "Coronary Artery Disease (CAD)", "Hypothyroidism",
    HYPERLIPIDEMIA, "Diabetes Mellitus (DM)", HEPATIC_FAT,
]
# The blood tests with skewness above 1 after leaving out the three highest values.
SKEWED = [
    CRP, "Glucose", "Alanin Aminotransferaz (ALT)", "Aspartat Aminotransferaz (AST)", "Triglyceride",
]
# Rows that repeat the record of another patient (32 to 34 of 38 identical values, see script 19).
DUPLICATES = [215, 230, 296]

XGB, LGBM, RF, LR = "XGBoost", "LightGBM", "Random Forest", "Logistic Regression"
CLASSIFIERS = {
    XGB: lambda: XGBClassifier(n_estimators=50, random_state=SEED, eval_metric="logloss", n_jobs=1),
    LGBM: lambda: LGBMClassifier(n_estimators=50, random_state=SEED, n_jobs=1, verbose=-1),
    RF: lambda: RandomForestClassifier(n_estimators=50, random_state=SEED),
    LR: lambda: LogisticRegression(max_iter=2000, random_state=SEED),
    "SVC": lambda: SVC(random_state=SEED),
    "KNN": KNeighborsClassifier,
}


def load_data(corrected=True):
    """Return the variables and the outcome (1 = gallstones)."""
    data = pd.read_csv(DATA)
    if corrected:
        # 19.54 with a lost decimal point: (BMI / 24.5 - 1) x 100 = 19.55 for this patient.
        data.loc[data[OBESITY] > 1000, OBESITY] = 19.54
    return data.drop(columns=TARGET).astype(float), data[TARGET].to_numpy()


def split_rows(outcome):
    """Return the row numbers of the development set, without duplicates, and of the test set."""
    development, test = train_test_split(
        np.arange(len(outcome)), test_size=0.2, stratify=outcome, random_state=SEED
    )
    return development[~np.isin(development, DUPLICATES)], test


def variable_sets(variables):
    """Return all variables, the 36 without hepatic fat and Obesity (A) and the 32 of the main set (B)."""
    set_a = [v for v in variables if v not in (HEPATIC_FAT, OBESITY)]
    set_b = [v for v in set_a if v not in (ECW, ICW, ECF_RATIO, BONE)]
    return {"All 38": list(variables), "A (36)": set_a, "B (32)": set_b}


def recorded_differently():
    """Flag the patients whose body composition was not recorded like that of the healthy group.

    First flag: Obesity (%) follows a reference BMI that rises with age instead of 22.
    Second flag: total body fat ratio, visceral fat area or ECF/TBW is stored with two decimals.
    """
    text = pd.read_csv(DATA, dtype=str)
    values, _ = load_data()
    bmi = values["Weight"] / (values["Height"] / 100) ** 2
    by_age = pd.cut(values["Age"], [0, 24, 34, 44, 54, 65, np.inf],
                    labels=[21.5, 22.5, 23.5, 24.5, 25.5, 26.5]).astype(float)
    gap = {name: (values[OBESITY] - ((bmi / reference - 1) * 100).abs()).abs()
           for name, reference in (("fixed", 22), ("by age", by_age))}
    other_formula = (gap["by age"] < 0.1) & (gap["fixed"] > 0.5)
    two_decimals = pd.Series(False, index=values.index)
    for name in ("Total Body Fat Ratio (TBFR) (%)", "Visceral Fat Area (VFA)", ECF_RATIO):
        decimals = text[name].str.split(".").str[1].fillna("").str.rstrip("0").str.len()
        two_decimals |= decimals >= 2
    return other_formula.to_numpy(), two_decimals.to_numpy()


def handle_extremes(method, train, valid):
    """Apply one treatment of extreme values; everything estimated comes from the training part."""
    train, valid = train.copy(), valid.copy()
    continuous = [v for v in train.columns if v not in CATEGORICAL]
    if method == "log":
        skewed = [v for v in SKEWED if v in train.columns]
        train[skewed], valid[skewed] = np.log1p(train[skewed]), np.log1p(valid[skewed])
    elif method in ("Tukey", "1-99 %"):
        if method == "Tukey":
            q1, q3 = train[continuous].quantile(0.25), train[continuous].quantile(0.75)
            low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        else:
            low, high = train[continuous].quantile(0.01), train[continuous].quantile(0.99)
        train[continuous] = train[continuous].clip(low, high, axis=1)
        valid[continuous] = valid[continuous].clip(low, high, axis=1)
    elif method == "Yeo-Johnson":
        power = PowerTransformer(standardize=False).fit(train[continuous].to_numpy())
        train[continuous] = power.transform(train[continuous].to_numpy())
        valid[continuous] = power.transform(valid[continuous].to_numpy())
    elif method != "unchanged":
        raise ValueError(f"unknown treatment: {method}")
    return train, valid


def prepare(method, train, valid):
    """Handle extreme values and standardize, fitted on the training part; return arrays."""
    train, valid = handle_extremes(method, train, valid)
    scaler = StandardScaler().fit(train.to_numpy())
    return scaler.transform(train.to_numpy()), scaler.transform(valid.to_numpy())


def folds(outcome, seed):
    return StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(outcome, outcome)


def eliminate_by_coefficient(train, outcome):
    """Drop the variable with the smallest logistic coefficient, one at a time.

    Return the remaining column numbers for every size.
    """
    remaining, subsets = list(range(train.shape[1])), {}
    while remaining:
        subsets[len(remaining)] = list(remaining)
        coefficients = CLASSIFIERS[LR]().fit(train[:, remaining], outcome).coef_[0]
        remaining.pop(int(np.argmin(np.abs(coefficients))))
    return subsets


def corrected_interval(differences):
    """Mean of paired per-fold differences, 95 % interval and p value.

    Variance corrected for overlapping training parts (Nadeau and Bengio, 2003).
    """
    n = len(differences)
    mean = np.mean(differences)
    error = np.sqrt((1 / n + 1 / (N_FOLDS - 1)) * np.var(differences, ddof=1))
    if error == 0:
        return mean, mean, mean, 1.0
    margin = stats.t.ppf(0.975, n - 1) * error
    return mean, mean - margin, mean + margin, 2 * stats.t.sf(abs(mean / error), n - 1)


def silence():
    """Hide library warnings, also inside worker processes."""
    warnings.filterwarnings("ignore")


def heading(text):
    print(f"\n{text}\n{'-' * len(text)}")
