"""Figures of the main analysis, in the layout of the earlier version of the paper.

Journal format: 84 mm (one column) or 174 mm (two columns) wide, Arial 8 pt, no titles inside.
Standard deviations are those of the ten repetitions of 10-fold cross-validation.
Output: results/figures/fig_{odds_ratios,recording,accuracy_vs_m,pca_tsne,confusion_roc,thresholds,
        calibration_benefit,shap,efficiency}.pdf (and .png previews)
"""
from decimal import ROUND_HALF_UP, Decimal

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from statsmodels.stats.proportion import proportion_confint

from common import (
    BMI, BONE, CLASSIFIERS, CRP, ECF_RATIO, ECW, FIGURES, ICW, LR, SEED, TABLES, VITAMIN_D, load_data, prepare,
    split_rows, variable_sets,
)
from grid import NONE

matplotlib.use("Agg")

MM = 1 / 25.4
ONE_COLUMN, TWO_COLUMNS = 84 * MM, 174 * MM
BLUE, ORANGE, GREEN = "#2B6CB0", "#DD6B20", "#2F855A"
INK, MUTED, LIGHT, GRID, BAND = "#191919", "#5F6B7A", "#A0AEC0", "#E2E8F0", "#F0F2F5"
MAIN, COMPACT = "Logistic regression, 32 variables", "Logistic regression, 3 variables"
XGB_32 = "XGBoost, 32 variables"
MODELS = {MAIN: (BLUE, 1.7), COMPACT: (ORANGE, 1.2), XGB_32: (LIGHT, 1.2)}
PANELS = [("PCA", "PCA"), ("LDA", "LDA"), ("FA", "Factor Analysis"),
          ("Kernel PCA", "Kernel PCA"), ("RFE", "RFE"), ("MDI", "MDI")]
N_BINS, N_SHOWN = 5, 12
LABELS = {
    CRP: "C-reactive protein", VITAMIN_D: "Vitamin D", BMI: "Body mass index", BONE: "Bone mass",
    ECW: "Extracellular water", ICW: "Intracellular water", ECF_RATIO: "ECF/TBW",
    "Hepatic Fat Accumulation (HFA)": "Hepatic fat", "Obesity (%)": "Obesity",
    "Coronary Artery Disease (CAD)": "Coronary artery disease", "Gender": "Female sex",
    "Diabetes Mellitus (DM)": "Diabetes", "Total Body Water (TBW)": "Total body water",
    "Total Body Fat Ratio (TBFR) (%)": "Body fat ratio", "Lean Mass (LM) (%)": "Lean mass",
    "Body Protein Content (Protein) (%)": "Protein", "Visceral Fat Rating (VFR)": "Visceral fat rating",
    "Muscle Mass (MM)": "Muscle mass", "Total Fat Content (TFC)": "Total fat",
    "Visceral Fat Area (VFA)": "Visceral fat area", "Visceral Muscle Area (VMA) (Kg)": "Visceral muscle area",
    "Total Cholesterol (TC)": "Total cholesterol", "Low Density Lipoprotein (LDL)": "LDL",
    "High Density Lipoprotein (HDL)": "HDL", "Aspartat Aminotransferaz (AST)": "AST",
    "Alanin Aminotransferaz (ALT)": "ALT", "Alkaline Phosphatase (ALP)": "ALP", "Triglyceride": "Triglycerides",
    "Glomerular Filtration Rate (GFR)": "GFR", "Hemoglobin (HGB)": "Hemoglobin",
}


def rounded(value, digits):
    return str(Decimal(repr(float(value))).quantize(Decimal(10) ** -digits, rounding=ROUND_HALF_UP))


def set_style():
    plt.rcParams.update({
        "font.family": "Arial", "mathtext.fontset": "custom", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False,
    })


def save(figure, name):
    figure.savefig(FIGURES / f"{name}.pdf")
    figure.savefig(FIGURES / f"{name}.png", dpi=300)
    plt.close(figure)


def letter(axis, text):
    axis.set_title(text, loc="left", fontsize=9, weight="bold")


def grid_lines(axis, which="y"):
    axis.grid(axis=which, color=GRID, lw=0.5)
    axis.set_axisbelow(True)


def development_values():
    variables, outcome = load_data()
    development, _ = split_rows(outcome)
    names = variable_sets(variables)["B (32)"]
    values, _ = prepare("log", variables.iloc[development][names], variables.iloc[development][names])
    return values, outcome[development], names


def draw_odds_ratios():
    """Univariate odds ratios of the 12 continuous variables with the smallest p values."""
    table = pd.read_csv(TABLES / "paper_univariate_odds_ratios.csv").head(N_SHOWN).iloc[::-1]
    figure, axis = plt.subplots(figsize=(ONE_COLUMN, 64 * MM), layout="constrained")
    axis.axvline(1, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    for row, (_, item) in enumerate(table.iterrows()):
        color = GREEN if item["odds_ratio"] < 1 else ORANGE
        axis.plot([item["low"], item["high"]], [row, row], color=color, lw=2, solid_capstyle="round")
        axis.plot(item["odds_ratio"], row, "o", color=color, ms=5, mec="white", mew=0.7)
    axis.set_yticks(range(len(table)), [LABELS.get(v, v) for v in table["variable"]])
    axis.tick_params(axis="y", length=0)
    axis.set_xscale("log")
    axis.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
    axis.minorticks_off()
    axis.set_xlim(0.25, 10)
    axis.set_xlabel("Odds ratio per standard deviation (95% CI)")
    grid_lines(axis, "x")
    axis.spines["left"].set_visible(False)
    save(figure, "fig_odds_ratios")


def draw_recording():
    """Shift of each variable in both gallstone groups; shaded rows are left out of set B."""
    shifts = pd.read_csv(TABLES / "recording_shift.csv")
    shifts["left_out"] = shifts["variable"].isin([ECW, ICW, ECF_RATIO, BONE])
    shifts["gap"] = (shifts["differently"] - shifts["alike"]).abs()
    shifts = shifts.sort_values(["left_out", "gap"], ascending=False).reset_index(drop=True)
    figure, axis = plt.subplots(figsize=(ONE_COLUMN, 112 * MM), layout="constrained")
    axis.axhspan(-0.5, shifts["left_out"].sum() - 0.5, color=BAND, lw=0)
    axis.axvline(0, color=MUTED, lw=0.8)
    for group, color, marker, offset in (("alike", BLUE, "o", -0.17), ("differently", ORANGE, "D", 0.17)):
        rows = shifts.index + offset
        axis.hlines(rows, shifts[f"{group}_low"], shifts[f"{group}_high"], color=color, lw=0.9, alpha=0.6)
        axis.plot(shifts[group], rows, marker, color=color, ms=3.6, mec="white", mew=0.4,
                  label=f"Recorded {group}")
    axis.set_yticks(shifts.index, [LABELS.get(v, v) for v in shifts["variable"]])
    axis.tick_params(axis="y", length=0)
    axis.set_ylim(len(shifts) - 0.4, -0.6)
    axis.set_xlabel("Shift from the healthy group (SD)")
    grid_lines(axis, "x")
    axis.spines["left"].set_visible(False)
    figure.legend(loc="outside upper center", ncols=2, handletextpad=0.3, columnspacing=1.2)
    save(figure, "fig_recording")


def draw_accuracy_vs_m():
    """Accuracy of logistic regression by the number of dimensions, one panel per method."""
    results = pd.read_csv(TABLES / "main_comparison_perfold.csv.gz", keep_default_na=False)
    results = results[(results["variables"] == "B (32)") & (results["treatment"] == "log")
                      & (results["classifier"] == LR)]
    repetitions = results.groupby(["method", "size", "fold_seed"])["accuracy"].mean()
    curves = repetitions.groupby(["method", "size"]).agg(["mean", "std"])
    best = pd.read_csv(TABLES / "main_comparison_best.csv", keep_default_na=False)
    best = best[(best["variables"] == "B (32)") & (best["treatment"] == "log") & (best["classifier"] == LR)]
    best = best.set_index("method")["size"]
    reference = curves.loc[NONE, "mean"].iloc[0]

    figure, axes = plt.subplots(2, 3, figsize=(TWO_COLUMNS, 90 * MM), sharex=True, sharey=True,
                                layout="constrained")
    for axis, (method, label), panel in zip(axes.flat, PANELS, "abcdef"):
        axis.axhline(reference, color=MUTED, lw=0.9, ls=(0, (4, 3)), label="All 32 variables")
        lines = [("RFE-RF", "#F6A469"), ("RFE-LR", BLUE)] if method == "RFE" else [(method, BLUE)]
        for name, color in lines:
            curve = curves.loc[name]
            axis.fill_between(curve.index, curve["mean"] - curve["std"], curve["mean"] + curve["std"],
                              color=color, alpha=0.2, lw=0, label="± 1 SD" if name != "RFE-RF" else None)
            axis.plot(curve.index, curve["mean"], "-o", color=color, lw=1.2, ms=2.4,
                      label="Mean accuracy" if name != "RFE-RF" else None)
            axis.axvline(best[name], color=ORANGE, lw=1, ls=":", label="Best size" if name != "RFE-RF" else None)
        if method == "RFE":
            axis.text(31, 71.5, "RFE-LR", color=BLUE, ha="right")
            axis.text(31, 66.5, "RFE-RF", color="#E0823C", ha="right")
            axis.text(best["RFE-LR"] - 0.8, 46.5, f"$m$ = {best['RFE-LR']} (LR), {best['RFE-RF']} (RF)", color=ORANGE,
                      ha="right", va="bottom")
        else:
            right = best[method] < 5
            axis.text(best[method] + (0.8 if right else -0.8), 46.5, f"$m$ = {best[method]}", color=ORANGE,
                      ha="left" if right else "right", va="bottom")
        axis.set_title(f"$\\bf{{{panel}}}$  {label}", loc="left", fontsize=8)
        axis.set_xlim(0, 33)
        axis.set_ylim(45, 85)
        axis.set_xticks([1, 5, 10, 15, 20, 25, 32])
        grid_lines(axis)
    figure.supxlabel("Number of components or variables kept, $m$", fontsize=8)
    figure.supylabel("Cross-validated accuracy (%)", fontsize=8)
    handles = dict(zip(*axes.flat[0].get_legend_handles_labels()[::-1]))
    order = ["Mean accuracy", "± 1 SD", "All 32 variables", "Best size"]
    figure.legend([handles[name] for name in order], order, loc="outside upper center", ncols=4, handlelength=2,
                  columnspacing=1.8)
    save(figure, "fig_accuracy_vs_m")


def draw_pca_tsne():
    """Development patients on the first two principal components and on a t-SNE map."""
    values, outcome, _ = development_values()
    model = PCA(n_components=2, random_state=SEED).fit(values)
    explained = 100 * model.explained_variance_ratio_
    maps = [(model.transform(values), f"PC 1 ({explained[0]:.1f}%)", f"PC 2 ({explained[1]:.1f}%)"),
            (TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(values),
             "Dimension 1", "Dimension 2")]
    print(f"First two components: {explained[0]:.1f} % and {explained[1]:.1f} % of the variance")
    figure, axes = plt.subplots(2, 1, figsize=(ONE_COLUMN, 100 * MM), layout="constrained")
    for axis, (scores, x, y), panel in zip(axes, maps, "ab"):
        for group, name, color in ((0, "Healthy", GREEN), (1, "Gallstones", ORANGE)):
            axis.scatter(*scores[outcome == group].T, s=11, color=color, alpha=0.7, lw=0, label=name)
        axis.set(xlabel=x, ylabel=y)
        letter(axis, panel)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, handletextpad=0.1,
                  columnspacing=1.2, scatterpoints=1)
    save(figure, "fig_pca_tsne")


def draw_confusion_roc(predictions):
    """Confusion matrix of the main model and ROC curves on the test patients."""
    outcome = predictions["outcome"].to_numpy()
    counts = confusion_matrix(outcome, predictions[MAIN] >= 0.5)
    figure, (matrix, roc) = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 60 * MM), layout="constrained")
    image = matrix.imshow(counts, cmap="Oranges", vmin=0, vmax=32)
    for (row, column), count in np.ndenumerate(counts):
        matrix.text(column, row, count, ha="center", va="center", fontsize=11,
                    color="white" if count > 16 else INK)
    matrix.set_xticks([0, 1], ["Healthy", "Gallstones"])
    matrix.set_yticks([0, 1], ["Healthy", "Gallstones"], rotation=90, va="center")
    matrix.tick_params(length=0)
    matrix.set(xlabel="Predicted", ylabel="Actual")
    matrix.spines[:].set_visible(False)
    bar = figure.colorbar(image, ax=matrix, shrink=0.9, ticks=[0, 8, 16, 24, 32])
    bar.outline.set_visible(False)
    bar.set_label("Patients")
    roc.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=(0, (4, 3)))
    for name, (color, width) in reversed(MODELS.items()):
        x, y, _ = roc_curve(outcome, predictions[name], drop_intermediate=False)
        roc.plot(x, y, color=color, lw=width, label=f"{name} (AUC {roc_auc_score(outcome, predictions[name]):.3f})")
    handles, labels = roc.get_legend_handles_labels()
    roc.legend(handles[::-1], labels[::-1], loc="lower right", handlelength=1.6, labelspacing=0.3, fontsize=7.5,
               borderaxespad=0.1, frameon=True, facecolor="white", framealpha=1, edgecolor="none")
    roc.set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    grid_lines(roc, "both")
    letter(matrix, "a")
    letter(roc, "b")
    save(figure, "fig_confusion_roc")


def draw_thresholds(predictions):
    """Operating points of the main model on the test patients, as in the earlier version of the paper."""
    outcome, probability = predictions["outcome"].to_numpy(), predictions[MAIN].to_numpy()
    chosen = pd.read_csv(TABLES / "thresholds.csv")
    chosen = chosen[(chosen["model"] == MAIN) & chosen["rule"].isin(["default", "Youden", "sensitivity 85 %"])]
    marks = dict(zip(["default", "Youden", "sensitivity 85 %"], [MUTED, GREEN, ORANGE]))
    names = {"default": "Default", "Youden": "Youden", "sensitivity 85 %": "Screening"}
    figure, (roc, curve) = plt.subplots(2, 1, figsize=(ONE_COLUMN, 100 * MM), layout="constrained")
    x, y, _ = roc_curve(outcome, probability, drop_intermediate=False)
    roc.plot([0, 1], [0, 1], color=LIGHT, lw=0.8, ls=(0, (4, 3)))
    roc.plot(x, y, color=BLUE, lw=1.5)
    grid = np.linspace(0, 1, 501)
    sensitivity = [100 * np.mean(probability[outcome == 1] >= t) for t in grid]
    specificity = [100 * np.mean(probability[outcome == 0] < t) for t in grid]
    curve.plot(grid, sensitivity, color=ORANGE, lw=1.4, label="Sensitivity")
    curve.plot(grid, specificity, color=BLUE, lw=1.4, label="Specificity")
    for _, row in chosen.iterrows():
        color, label = marks[row["rule"]], names[row["rule"]]
        text = f"{label} {rounded(row['threshold'], 2)}: Se {rounded(row['sensitivity'], 0)}%, Sp {rounded(row['specificity'], 0)}%"
        roc.plot(1 - row["specificity"] / 100, row["sensitivity"] / 100, "o", color=color, ms=6, mec="white",
                 mew=0.8, label=text, zorder=3)
        curve.axvline(row["threshold"], color=color, lw=0.9, ls=":")
    roc.set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    roc.legend(loc="lower right", handletextpad=0.3, labelspacing=0.3, borderaxespad=0.1)
    curve.set(xlabel="Decision threshold", ylabel="Percentage (%)", xlim=(0, 1), ylim=(0, 102))
    curve.legend(loc="lower center", handlelength=1.6)
    for axis, panel in ((roc, "a"), (curve, "b")):
        grid_lines(axis, "both")
        letter(axis, panel)
    save(figure, "fig_thresholds")


def draw_calibration_benefit(predictions):
    """Calibration of the main model and net benefit of the three models on the test patients."""
    outcome, probability = predictions["outcome"].to_numpy(), predictions[MAIN]
    metrics = pd.read_csv(TABLES / "final_test_metrics.csv").set_index(["model", "measure"])["value"]
    benefit = pd.read_csv(TABLES / "final_test_net_benefit.csv")
    figure, (calibration, decision) = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 74 * MM), layout="constrained",
                                                   width_ratios=[1, 1.35])
    ticks, names = [0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"]
    calibration.plot([0, 1], [0, 1], color=LIGHT, lw=0.9, ls=(0, (4, 3)), label="Ideal")
    log_odds = np.log(probability / (1 - probability))
    fit = sm.GLM(outcome, sm.add_constant(log_odds), family=sm.families.Binomial()).fit()
    line = np.linspace(probability.min(), probability.max(), 200)
    calibration.plot(line, fit.predict(sm.add_constant(np.log(line / (1 - line)))), color=BLUE, lw=1.6,
                     label="Logistic fit")
    for k, (_, members) in enumerate(predictions.groupby(pd.qcut(probability, N_BINS), observed=True)):
        observed, expected = members["outcome"].mean(), members[MAIN].mean()
        low, high = proportion_confint(members["outcome"].sum(), len(members), method="wilson")
        calibration.errorbar(expected, observed, [[max(observed - low, 0)], [max(high - observed, 0)]], fmt="o",
                             color=BLUE, ms=4.6, mec="white", mew=0.6, elinewidth=0.9, capsize=1.8,
                             label="Groups (95% CI)" if k == 0 else None)
    calibration.text(0.04, 0.97, f"Slope {metrics[MAIN, 'slope']:.2f}\nBrier score {metrics[MAIN, 'brier']:.3f}",
                     transform=calibration.transAxes, va="top")
    calibration.set(xlabel="Predicted probability", ylabel="Observed proportion", xlim=(0, 1.02), ylim=(0, 1.02))
    calibration.set_xticks(ticks, names)
    calibration.set_yticks(ticks, names)
    calibration.legend(loc="lower right", handlelength=1.6, labelspacing=0.3, borderaxespad=0.1)
    decision.axhline(0, color=INK, lw=0.8, ls=(0, (4, 3)), label="Ultrasound for none")
    decision.plot(benefit["threshold"], benefit["Refer all"], color=MUTED, lw=1, label="Ultrasound for all")
    for name, (color, width) in reversed(MODELS.items()):
        decision.plot(benefit["threshold"], benefit[name], color=color, lw=width, label=name)
    marks = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
    decision.set(xlabel="Threshold probability", ylabel="Net benefit", xlim=(0, 0.5), ylim=(-0.02, 0.52))
    decision.set_xticks(marks, ["0", "0.1", "0.2", "0.3", "0.4", "0.5"])
    decision.set_yticks(marks, ["0", "0.1", "0.2", "0.3", "0.4", "0.5"])
    grid_lines(decision)
    handles, labels = decision.get_legend_handles_labels()
    decision.legend(handles[::-1], labels[::-1], loc="lower left", bbox_to_anchor=(0, 0.05), handlelength=1.6,
                    labelspacing=0.3, borderaxespad=0.2)
    scans = decision.secondary_xaxis(-0.24)
    scans.set_xticks([0.05, 0.1, 0.2, 1 / 3, 0.5], ["19", "9", "4", "2", "1"])
    scans.set_xlabel("Unnecessary scans accepted per case found")
    letter(calibration, "a")
    letter(decision, "b")
    save(figure, "fig_calibration_benefit")


def draw_shap(predictions):
    """SHAP values of the main model for the test patients, 12 variables with the largest mean absolute value."""
    variables, outcome = load_data()
    development, test = split_rows(outcome)
    names = variable_sets(variables)["B (32)"]
    train, valid = prepare("log", variables.iloc[development][names], variables.iloc[test][names])
    model = CLASSIFIERS[LR]().fit(train, outcome[development])
    assert np.allclose(model.predict_proba(valid)[:, 1], predictions[MAIN], atol=1e-5)
    values = shap.LinearExplainer(model, train).shap_values(valid)
    order = np.argsort(np.abs(values).mean(axis=0))[::-1][:N_SHOWN]
    print("Mean absolute SHAP value:", ", ".join(f"{names[k]} {np.abs(values[:, k]).mean():.2f}" for k in order))
    colors = LinearSegmentedColormap.from_list("value", ["#1E88E5", "#7B4FB4", "#FF0D57"])
    random = np.random.RandomState(SEED)
    figure, axis = plt.subplots(figsize=(ONE_COLUMN, 74 * MM), layout="constrained")
    axis.axvline(0, color=MUTED, lw=0.8)
    for row, k in enumerate(order):
        scaled = pd.Series(valid[:, k]).rank(pct=True).to_numpy()
        jitter = random.uniform(-0.25, 0.25, len(scaled))
        points = axis.scatter(values[:, k], row + jitter, c=scaled, cmap=colors, s=8, lw=0, vmin=0, vmax=1)
    axis.set_yticks(range(len(order)), [LABELS.get(names[k], names[k]) for k in order])
    axis.set_ylim(len(order) - 0.5, -0.5)
    axis.tick_params(axis="y", length=0)
    axis.set_xlabel("SHAP value (effect on the log-odds)")
    grid_lines(axis, "x")
    axis.spines["left"].set_visible(False)
    bar = figure.colorbar(points, ax=axis, ticks=[0, 1], aspect=30, pad=0.02)
    bar.set_ticklabels(["Low", "High"])
    bar.outline.set_visible(False)
    bar.set_label("Value of the variable")
    pd.DataFrame({"variable": [names[k] for k in order], "mean_abs_shap": np.abs(values[:, order]).mean(axis=0)}).to_csv(
        TABLES / "shap_main_model.csv", index=False)
    save(figure, "fig_shap")


def draw_efficiency():
    """Cross-validated accuracy against training and prediction time of logistic regression with every method."""
    cost = pd.read_csv(TABLES / "cost.csv", keep_default_na=False)
    cost = cost[(cost["part"] == "Best size") | (cost["method"].isin(["PCA", "RFE-LR"]))]
    cost = cost[~((cost["method"] == NONE) & (cost["classifier"] != LR))]
    names = {NONE: "All", "Kernel PCA": "KPCA"}
    labels = [f"{names.get(m, m)} ({s})" for m, s in zip(cost["method"], cost["size"])]
    figure, bars = plt.subplots(figsize=(ONE_COLUMN, 64 * MM), layout="constrained")
    colors = [LIGHT if m == NONE else ORANGE if m in ("MDI", "RFE-RF", "RFE-LR") else BLUE for m in cost["method"]]
    bars.bar(range(len(cost)), cost["accuracy"], color=colors, alpha=0.75, width=0.7)
    bars.set_ylim(50, 95)
    bars.set_yticks(range(50, 90, 10))
    bars.set_ylabel("Cross-validated accuracy (%)")
    bars.set_xticks(range(len(cost)), labels, rotation=40, ha="right", rotation_mode="anchor")
    times = bars.twinx()
    times.spines["right"].set_visible(True)
    times.plot(range(len(cost)), cost["training_ms"], "-s", color=INK, lw=1, ms=3.5, label="Training (ms)")
    times.plot(range(len(cost)), cost["inference_us"], "--o", color=GREEN, lw=1, ms=3.5,
               label="Prediction per patient (µs)")
    times.set_yscale("log")
    times.set_ylim(0.1, 10000)
    times.set_yticks([0.1, 1, 10, 100])
    times.set_ylabel("Time, log scale")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, alpha=0.75) for color in (LIGHT, BLUE, ORANGE)]
    times.legend(handles + times.get_legend_handles_labels()[0],
                 ["All variables", "Compression", "Selection", *times.get_legend_handles_labels()[1]], loc="upper left", ncols=2,
                 handlelength=1.5, columnspacing=1, fontsize=7)
    save(figure, "fig_efficiency")


def main():
    set_style()
    draw_odds_ratios()
    draw_recording()
    draw_accuracy_vs_m()
    draw_pca_tsne()
    predictions = pd.read_csv(TABLES / "final_test_predictions.csv")
    draw_confusion_roc(predictions)
    draw_thresholds(predictions)
    draw_calibration_benefit(predictions)
    draw_shap(predictions)
    draw_efficiency()


if __name__ == "__main__":
    main()
