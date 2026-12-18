"""Figures of the main analysis, drawn from the tables of scripts 19, 20, 21 and 23.

Journal format: 84 mm (one column) or 174 mm (two columns) wide, Arial 8 pt, no titles inside.
Output: results/figures/fig_{recording,dimensions,components,coefficients,final_test}.pdf (and .png previews)
"""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.stats.proportion import proportion_confint

from common import BMI, BONE, CLASSIFIERS, CRP, ECF_RATIO, ECW, FIGURES, ICW, TABLES, VITAMIN_D
from grid import NONE, SMALL

matplotlib.use("Agg")

ONE_COLUMN, TWO_COLUMNS = 84 / 25.4, 174 / 25.4
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e4e4e4", "#f1f1f1"
METHOD_COLORS = {
    "PCA": "#0c4a94", "Kernel PCA": BLUE, "FA": "#8dbdf2",
    "MDI": "#a33b08", "RFE-RF": ORANGE, "RFE-LR": "#f7b690",
}
MAIN, COMPACT = "Logistic regression, 32 variables", "Logistic regression, 3 variables"
XGB_32 = "XGBoost, 32 variables"
N_BINS = 5
LABELS = {
    CRP: "C-reactive protein", VITAMIN_D: "Vitamin D", BMI: "Body mass index", BONE: "Bone mass",
    ECW: "Extracellular water", ICW: "Intracellular water", ECF_RATIO: "ECF/TBW",
    "Hepatic Fat Accumulation (HFA)": "Hepatic fat",
    "Coronary Artery Disease (CAD)": "Coronary artery disease",
    "Diabetes Mellitus (DM)": "Diabetes", "Total Body Water (TBW)": "Total body water",
    "Total Body Fat Ratio (TBFR) (%)": "Body fat ratio", "Lean Mass (LM) (%)": "Lean mass",
    "Body Protein Content (Protein) (%)": "Protein", "Visceral Fat Rating (VFR)": "Visceral fat rating",
    "Muscle Mass (MM)": "Muscle mass", "Total Fat Content (TFC)": "Total fat",
    "Visceral Fat Area (VFA)": "Visceral fat area", "Visceral Muscle Area (VMA) (Kg)": "Visceral muscle area",
    "Total Cholesterol (TC)": "Total cholesterol", "Low Density Lipoprotein (LDL)": "LDL",
    "High Density Lipoprotein (HDL)": "HDL", "Aspartat Aminotransferaz (AST)": "AST",
    "Alanin Aminotransferaz (ALT)": "ALT", "Alkaline Phosphatase (ALP)": "ALP",
    "Glomerular Filtration Rate (GFR)": "GFR", "Hemoglobin (HGB)": "Hemoglobin",
}


def set_style():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False,
    })


def save(figure, name):
    figure.savefig(FIGURES / f"{name}.pdf")
    figure.savefig(FIGURES / f"{name}.png", dpi=300)
    plt.close(figure)


def draw_recording():
    """Shift of each variable in both gallstone groups; shaded rows are left out of set B."""
    shifts = pd.read_csv(TABLES / "recording_shift.csv")
    shifts["left_out"] = shifts["variable"].isin([ECW, ICW, ECF_RATIO, BONE])
    shifts["gap"] = (shifts["differently"] - shifts["alike"]).abs()
    shifts = shifts.sort_values(["left_out", "gap"], ascending=False).reset_index(drop=True)

    figure, axis = plt.subplots(figsize=(ONE_COLUMN, 150 / 25.4), layout="constrained")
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
    axis.grid(axis="x", color=GRID, lw=0.5)
    axis.set_axisbelow(True)
    axis.spines["left"].set_visible(False)
    figure.legend(loc="outside upper center", ncols=2, handletextpad=0.3, columnspacing=1.2)
    save(figure, "fig_recording")


def draw_dimensions():
    """Accuracy of every method by the number of dimensions kept, one panel per classifier."""
    results = pd.read_csv(TABLES / "main_comparison_perfold.csv.gz", keep_default_na=False)
    results = results[(results["variables"] == "B (32)") & (results["treatment"] == "log")]
    means = results.groupby(["classifier", "method", "size"])["accuracy"].mean()

    figure, axes = plt.subplots(2, 3, figsize=(TWO_COLUMNS, 105 / 25.4), sharex=True, sharey=True,
                                layout="constrained")
    for axis, classifier in zip(axes.flat, CLASSIFIERS):
        axis.axvspan(0, SMALL + 0.5, color=BAND, lw=0)
        axis.axhline(means[classifier, NONE].iloc[0], color=INK, lw=0.8, ls=(0, (4, 3)), label="All variables")
        for method, color in METHOD_COLORS.items():
            line = means[classifier, method]
            axis.plot(line.index, line, color=color, lw=1.2, label=method)
        axis.plot(1, means[classifier, "LDA", 1], "D", color=BLUE, ms=4.5, mec="white", mew=0.5, label="LDA")
        axis.text(0.98, 0.04, classifier, transform=axis.transAxes, ha="right", va="bottom", weight="bold")
        axis.grid(axis="y", color=GRID, lw=0.5)
        axis.set_axisbelow(True)
        axis.set_xlim(0, 32.5)
        axis.set_xticks([1, 10, 20, 32])
    figure.supxlabel("Number of dimensions kept, $m$", fontsize=8)
    figure.supylabel("Cross-validated accuracy (%)", fontsize=8)
    handles = dict(zip(*axes.flat[0].get_legend_handles_labels()[::-1]))
    order = ["PCA", "MDI", "Kernel PCA", "RFE-RF", "FA", "RFE-LR", "LDA", "All variables"]
    figure.legend([handles[name] for name in order], order, loc="outside upper center", ncols=4,
                  handlelength=2, columnspacing=1.8)
    save(figure, "fig_dimensions")


def draw_components():
    """Share of the variance of CRP, vitamin D and the redundant variables in the first m components."""
    share = pd.read_csv(TABLES / "component_content.csv", index_col="variable")
    redundant = share.index[share["vif"] > 10]
    share = share.drop(columns="vif").T
    share.index = share.index.astype(int)

    figure, axis = plt.subplots(figsize=(ONE_COLUMN, 62 / 25.4), layout="constrained")
    for variable in redundant:
        axis.plot(share.index, share[variable], color="#c4c4c4", lw=0.7,
                  label=f"{len(redundant)} variables with VIF > 10" if variable == redundant[0] else None)
    axis.plot(share.index, share[redundant].median(axis=1), color=INK, lw=1.4, label="Their median")
    axis.plot(share.index, share[CRP], color=ORANGE, lw=1.6, label=LABELS[CRP])
    axis.plot(share.index, share[VITAMIN_D], color=BLUE, lw=1.6, label=LABELS[VITAMIN_D])
    axis.set_xlim(0.5, len(share) + 0.5)
    axis.set_xticks([1, 5, 10, 15, 20, 25, 32])
    axis.set_ylim(0, 103)
    axis.set_xlabel("Number of principal components kept, $m$")
    axis.set_ylabel("Variance reproduced (%)")
    axis.grid(axis="y", color=GRID, lw=0.5)
    axis.set_axisbelow(True)
    axis.legend(loc="lower right", handlelength=1.6, labelspacing=0.35, borderaxespad=0.2)
    save(figure, "fig_components")


def draw_coefficients():
    """Odds ratios of both logistic models, sorted by their size in the main model."""
    table = pd.read_csv(TABLES / "final_model_coefficients.csv")
    table = table[table["variable"] != "Intercept"].set_index(["model", "variable"])
    main = table.loc[MAIN].sort_values("coefficient", key=abs, ascending=False)
    rows = pd.Series(range(len(main)), index=main.index)

    figure, axis = plt.subplots(figsize=(ONE_COLUMN, 140 / 25.4), layout="constrained")
    axis.axvline(1, color=MUTED, lw=0.8)
    for model, color, marker, offset in ((MAIN, BLUE, "o", 0), (COMPACT, ORANGE, "D", 0.38)):
        part = table.loc[model]
        heights = rows[part.index] + offset
        axis.hlines(heights, np.exp(part["low"]), np.exp(part["high"]), color=color, lw=0.9, alpha=0.6)
        axis.plot(np.exp(part["coefficient"]), heights, marker, color=color, ms=3.6, mec="white", mew=0.4,
                  label=model.removeprefix("Logistic regression, ").capitalize())
    axis.set_xscale("log")
    axis.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
    axis.minorticks_off()
    axis.set_yticks(rows, [LABELS.get(v, v) for v in rows.index])
    axis.tick_params(axis="y", length=0)
    axis.set_ylim(len(rows) - 0.4, -0.7)
    axis.set_xlabel("Odds ratio per standard deviation")
    axis.grid(axis="x", color=GRID, lw=0.5)
    axis.set_axisbelow(True)
    axis.spines["left"].set_visible(False)
    figure.legend(loc="outside upper center", ncols=2, handletextpad=0.3, columnspacing=1.2)
    save(figure, "fig_coefficients")


def draw_final_test():
    """ROC curves, calibration of the main model and net benefit on the test patients."""
    predictions = pd.read_csv(TABLES / "final_test_predictions.csv")
    benefit = pd.read_csv(TABLES / "final_test_net_benefit.csv")
    outcome = predictions["outcome"].to_numpy()
    styles = {XGB_32: ("#a8a8a8", 1.2), COMPACT: (ORANGE, 1.2), MAIN: (BLUE, 1.7)}

    figure, (roc, calibration, decision) = plt.subplots(
        1, 3, figsize=(TWO_COLUMNS, 66 / 25.4), layout="constrained")
    roc.plot([0, 1], [0, 1], color=MUTED, lw=0.7, ls=(0, (4, 3)))
    for name, (color, width) in styles.items():
        x, y, _ = roc_curve(outcome, predictions[name], drop_intermediate=False)
        roc.plot(x, y, color=color, lw=width, label=name)
    for k, name in enumerate(reversed(styles)):
        roc.plot(0.47, 0.265 - 0.085 * k, "s", color=styles[name][0], ms=4)
        roc.text(0.52, 0.265 - 0.085 * k, f"AUC {roc_auc_score(outcome, predictions[name]):.2f}", va="center")
    roc.set(xlabel="1 − specificity", ylabel="Sensitivity")

    calibration.plot([0, 1], [0, 1], color=MUTED, lw=0.7, ls=(0, (4, 3)))
    probability = predictions[MAIN]
    for _, members in predictions.groupby(pd.qcut(probability, N_BINS), observed=True):
        observed, expected = members["outcome"].mean(), members[MAIN].mean()
        low, high = proportion_confint(members["outcome"].sum(), len(members), method="wilson")
        calibration.plot([expected, expected], [low, high], color=BLUE, lw=0.9, alpha=0.6)
        calibration.plot(expected, observed, "o", color=BLUE, ms=4.2, mec="white", mew=0.5)
    log_odds = np.log(probability / (1 - probability))
    fit = sm.GLM(outcome, sm.add_constant(log_odds), family=sm.families.Binomial()).fit()
    line = np.linspace(probability.min(), probability.max(), 200)
    calibration.plot(line, fit.predict(sm.add_constant(np.log(line / (1 - line)))), color=BLUE, lw=1.7)
    calibration.set(xlabel="Predicted probability", ylabel="Observed proportion")
    for axis in (roc, calibration):
        axis.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        axis.set_box_aspect(1)

    decision.axhline(0, color=MUTED, lw=0.7)
    decision.plot(benefit["threshold"], benefit["Refer all"], color=MUTED, lw=0.9, ls=(0, (4, 3)))
    for name, (color, width) in styles.items():
        decision.plot(benefit["threshold"], benefit[name], color=color, lw=width)
    decision.text(0.365, 0.135, "Ultrasound\nfor all", ha="right", va="center", color=MUTED)
    decision.text(0.01, 0.012, "Ultrasound for none", va="bottom", color=MUTED)
    decision.set(xlabel="Threshold probability", ylabel="Net benefit", xlim=(0, 0.5), ylim=(-0.02, 0.52),
                 xticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5], yticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5])
    decision.set_box_aspect(1)
    for axis, letter in zip((roc, calibration, decision), "abc"):
        axis.set_title(letter, loc="left", fontsize=9, weight="bold")
    handles, labels = roc.get_legend_handles_labels()
    figure.legend(handles[::-1], labels[::-1], loc="outside upper center", ncols=3, handlelength=2,
                  columnspacing=1.8)
    save(figure, "fig_final_test")


def main():
    set_style()
    draw_recording()
    draw_dimensions()
    draw_components()
    draw_coefficients()
    draw_final_test()


if __name__ == "__main__":
    main()
