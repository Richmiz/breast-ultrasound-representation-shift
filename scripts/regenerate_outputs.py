"""Rebuild selected tables and publication figures from the included aggregate estimates."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"

IDS = [
    "radiomics_original_intratumoral_bin8",
    "dinov2_small_block12_lesion_patch_mean_full_frame",
    "dinov2_small_block12_global_patch_mean_full_frame",
]

# Publication palette & styling (classic serif boxed axes)
COBALT = "#3B52B5"
EMERALD = "#009E5B"
AMBER = "#EC962A"
CORAL = "#D65A5A"
BAND_GRAY = "#F1F3F6"
GRID_GRAY = "#C8CED6"
INK = "#111111"
MUTED = "#555555"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.0,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.95,
        "axes.axisbelow": True,
        "axes.grid": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.fontsize": 8.2,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "legend.framealpha": 0.96,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "savefig.dpi": 300,
    }
)


def style_box_axis(ax: plt.Axes, *, grid_axis: str = "x") -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(INK)
        spine.set_linewidth(0.95)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=GRID_GRAY, linestyle="--", linewidth=0.7, alpha=0.9)


def save(fig: plt.Figure, n: int, output: Path) -> None:
    fig.savefig(output / f"figure_{n}.png", dpi=300)
    plt.close(fig)


def build_tables(output: Path) -> None:
    intervals = pd.read_csv(TABLES / "clean_performance_intervals_v1.csv")
    clean_all = pd.read_csv(TABLES / "table2_clean_primary_performance_v1.csv")
    clean = clean_all[
        ["representation_id", "representation_label", "n_cases", "repeat_estimates_json"]
    ]
    report = clean.merge(intervals, on=["representation_id", "n_cases"], validate="one_to_many")
    primary_metrics = ["roc_auc", "pr_auc", "brier_score", "calibration_slope", "aug_rc"]
    report = report.loc[report["metric_id"].isin(primary_metrics)]
    report = report[
        ["representation_label", "metric_id", "estimate", "ci_low", "ci_high", "n_cases"]
    ]
    report.to_csv(output / "table_2_clean.csv", index=False, float_format="%.4f")

    cohort = pd.read_csv(TABLES / "table1_cohort_device_composition_v1.csv")
    cohort[
        [
            "held_out_device",
            "n_cases",
            "n_benign",
            "n_malignant",
            "malignancy_prevalence",
            "mean_view_count",
        ]
    ].to_csv(output / "table_1_cohort.csv", index=False, float_format="%.3f")

    hypotheses = pd.read_csv(TABLES / "table3_hypothesis_summary_v1.csv")
    hypotheses.to_csv(output / "table_3_hypotheses.csv", index=False, float_format="%.4f")

    transport = pd.read_csv(TABLES / "device_transport_expanded_v1.csv")
    ge_metrics = ["roc_auc", "brier_score", "calibration_intercept", "calibration_slope"]
    transport.loc[transport["metric_id"].isin(ge_metrics)].to_csv(
        output / "table_4_ge_devices.csv", index=False, float_format="%.4f"
    )

    pd.read_csv(TABLES / "secondary_device_results.csv").to_csv(
        output / "supplement_s5_devices.csv", index=False, float_format="%.3f"
    )


def build_figures(output: Path) -> None:
    # --- Figure 2: Confirmatory contrasts (H1-H3) ---
    effects = (
        pd.read_csv(TABLES / "table3_hypothesis_summary_v1.csv")
        .set_index("hypothesis_id")
        .loc[["H1", "H2", "H3"]]
    )
    fig2_specs = [
        ("H1", "(a)", "H1: Contour jitter\n(Radiomics \u2212 Local)", "Difference in mean absolute probability drift", (-0.008, 0.138), COBALT, "D", "Null = 0"),
        ("H2", "(b)", "H2: Outside-ring mask\n(Global \u2212 Local)", "Difference in mean absolute probability drift", (-0.003, 0.040), EMERALD, "s", "Null = 0"),
        ("H3", "(c)", "H3: Clean AUROC\n(Local \u2212 Global)", "Difference in case-level AUROC", (-0.030, 0.138), AMBER, "o", "Margin = \u22120.020"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 4.55), layout="constrained")
    for ax, (hid, panel, ylabel, xlabel, xlim, col, mk, nlab) in zip(axes, fig2_specs):
        row = effects.loc[hid]
        est, lo, hi, null_b = (
            float(row["estimate"]),
            float(row["ci_low"]),
            float(row["ci_high"]),
            float(row["null_boundary"]),
        )
        style_box_axis(ax, grid_axis="x")
        ax.set_ylim(-0.62, 0.72)
        ax.set_xlim(*xlim)
        ax.axhspan(-0.22, 0.22, color=BAND_GRAY, zorder=0)
        ax.set_yticks([0.0])
        ax.set_yticklabels([ylabel], fontsize=8.5)
        if hid == "H3":
            ax.axvline(0.0, color=MUTED, linestyle=":", linewidth=0.9, zorder=1)
        ax.axvline(null_b, color=INK, linestyle="--", linewidth=1.25, zorder=2, label=nlab)
        ax.errorbar(
            est, 0.0, xerr=[[est - lo], [hi - est]], fmt=mk, color=col, ecolor=INK,
            elinewidth=1.4, capsize=4.0, capthick=1.2, markersize=7.2,
            markeredgecolor=INK, markeredgewidth=0.85, zorder=4,
        )
        x_span = xlim[1] - xlim[0]
        text_x = min(est, xlim[1] - 0.33 * x_span)
        ax.text(
            text_x, 0.31,
            f"{est:+.4f} (95% CI: {lo:.4f}\u2013{hi:.4f}; Holm p = 0.0015)",
            ha="center", va="bottom", fontsize=8.2, color=INK,
        )
        ax.legend(loc="lower right", fontsize=7.8, handlelength=2.0)
        ax.set_title(panel, loc="left", pad=5)
        ax.set_xlabel(xlabel, labelpad=3)
    save(fig, 2, output)

    # --- Figure 4: Multi-dimensional performance & transport profile ---
    clean_df = pd.read_csv(TABLES / "clean_performance_intervals_v1.csv")
    matrix = pd.read_csv(TABLES / "representation_reliability_matrix_v1.csv").set_index("representation_id").loc[IDS]
    dt_df = pd.read_csv(TABLES / "device_transport_expanded_v1.csv")
    h4_df = pd.read_csv(TABLES / "representation_transport_associations.csv").set_index("representation_id")

    rep_labels = ["Radiomics", "Lesion-local\nDINOv2-S", "Global\nDINOv2-S"]
    rep_colors = [COBALT, EMERALD, AMBER]
    rep_markers = ["D", "s", "o"]
    y_pos = np.array([2, 1, 0])

    auroc_est, auroc_lo, auroc_hi = [], [], []
    ge5_brier, ge7_brier, mean_ge_brier = [], [], []
    dd_est, dd_lo, dd_hi = [], [], []
    has_dd_ci = {"device_decoding_ci_low", "device_decoding_ci_high"}.issubset(h4_df.columns)

    for rid in IDS:
        r = clean_df[(clean_df["representation_id"] == rid) & (clean_df["metric_id"] == "roc_auc")].iloc[0]
        auroc_est.append(float(r["estimate"]))
        auroc_lo.append(float(r["ci_low"]))
        auroc_hi.append(float(r["ci_high"]))

        sub = dt_df[(dt_df["representation_id"] == rid) & (dt_df["metric_id"] == "brier_score")]
        v5 = float(sub[sub["held_out_device"].str.contains("5")]["degradation"].iloc[0])
        v7 = float(sub[sub["held_out_device"].str.contains("7")]["degradation"].iloc[0])
        ge5_brier.append(v5)
        ge7_brier.append(v7)
        mean_ge_brier.append(0.5 * (v5 + v7))

        dd_val = float(matrix.loc[rid, "device_decoding_balanced_accuracy"])
        dd_est.append(dd_val)
        if has_dd_ci:
            dd_lo.append(float(h4_df.loc[rid, "device_decoding_ci_low"]))
            dd_hi.append(float(h4_df.loc[rid, "device_decoding_ci_high"]))
        else:
            dd_lo.append(dd_val)
            dd_hi.append(dd_val)

    contour_drift = [float(matrix.loc[IDS[0], "contour_probability_drift"]), float(matrix.loc[IDS[1], "contour_probability_drift"]), np.nan]
    mask_drift = [np.nan, float(matrix.loc[IDS[1], "context_probability_drift"]), float(matrix.loc[IDS[2], "context_probability_drift"])]

    fig = plt.figure(figsize=(10.2, 3.35))
    gs = GridSpec(1, 5, figure=fig, wspace=0.14, bottom=0.28, top=0.88, left=0.11, right=0.985)
    axes = [fig.add_subplot(gs[0, i]) for i in range(5)]
    panel_meta = [
        ("(a)", "Clean AUROC\n(95% CI)", (0.75, 0.96)),
        ("(b)", "Contour drift\n(mean |Δp|)", (-0.008, 0.140)),
        ("(c)", "Masking drift\n(mean |Δp|)", (0.222, 0.262)),
        ("(d)", "GE excess Brier\n(held-out \u2212 int.)", (-0.008, 0.155)),
        ("(e)", "Device decoding\n(balanced acc.)", (0.20, 1.05)),
    ]
    for idx, (ax, (plab, xlab, xlim)) in enumerate(zip(axes, panel_meta)):
        style_box_axis(ax, grid_axis="x")
        ax.set_ylim(-0.55, 2.55)
        ax.set_xlim(*xlim)
        for y in y_pos:
            ax.axhspan(y - 0.24, y + 0.24, color=BAND_GRAY, zorder=0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(rep_labels if idx == 0 else [], fontsize=8.6)
        ax.set_title(plab, loc="left", pad=6)
        ax.set_xlabel(xlab, labelpad=4)

    for y, est, lo, hi, col, mk in zip(y_pos, auroc_est, auroc_lo, auroc_hi, rep_colors, rep_markers):
        axes[0].errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt=mk, color=col, ecolor=INK, elinewidth=1.2, capsize=3.0, capthick=1.0, markersize=6.8, markeredgecolor=INK, markeredgewidth=0.8, zorder=4)

    axes[1].axvline(0.0, color=INK, linestyle="--", linewidth=1.0, zorder=2)
    for y, val, col, mk in zip(y_pos, contour_drift, rep_colors, rep_markers):
        if np.isnan(val):
            axes[1].text(0.065, y, "N/A", ha="center", va="center", fontsize=8.2, style="italic", color=MUTED)
        else:
            axes[1].scatter(val, y, s=58, color=col, marker=mk, edgecolor=INK, linewidth=0.8, zorder=4)

    for y, val, col, mk in zip(y_pos, mask_drift, rep_colors, rep_markers):
        if np.isnan(val):
            axes[2].text(0.242, y, "N/A", ha="center", va="center", fontsize=8.2, style="italic", color=MUTED)
        else:
            axes[2].scatter(val, y, s=58, color=col, marker=mk, edgecolor=INK, linewidth=0.8, zorder=4)

    axes[3].axvline(0.0, color=INK, linestyle="--", linewidth=1.0, zorder=2)
    for y, mval, v5, v7, col, mk in zip(y_pos, mean_ge_brier, ge5_brier, ge7_brier, rep_colors, rep_markers):
        axes[3].hlines(y, min(v5, v7), max(v5, v7), color=INK, linewidth=1.1, zorder=2)
        axes[3].scatter(v5, y, s=28, facecolor="white", edgecolor=INK, linewidth=0.9, marker="o", zorder=3)
        axes[3].scatter(v7, y, s=30, facecolor="white", edgecolor=INK, linewidth=0.9, marker="^", zorder=3)
        axes[3].scatter(mval, y, s=62, color=col, marker=mk, edgecolor=INK, linewidth=0.8, zorder=4)

    axes[4].axvline(0.25, color=INK, linestyle="--", linewidth=1.15, zorder=2)
    for y, est, lo, hi, col, mk in zip(y_pos, dd_est, dd_lo, dd_hi, rep_colors, rep_markers):
        axes[4].errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt=mk, color=col, ecolor=INK, elinewidth=1.2, capsize=3.0, capthick=1.0, markersize=6.8, markeredgecolor=INK, markeredgewidth=0.8, zorder=4)

    handles = [
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=COBALT, markeredgecolor=INK, markeredgewidth=0.8, markersize=7.0, label="Radiomics"),
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=EMERALD, markeredgecolor=INK, markeredgewidth=0.8, markersize=7.0, label="Lesion-local DINOv2-S"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=AMBER, markeredgecolor=INK, markeredgewidth=0.8, markersize=7.0, label="Global DINOv2-S"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.9, markersize=5.5, label="GE Logiq 5"),
        plt.Line2D([0], [0], marker="^", color="none", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.9, markersize=5.8, label="GE Logiq 7"),
        plt.Line2D([0], [0], color=INK, linestyle="--", linewidth=1.15, label="Null / chance (0.25)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.02), ncol=6, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.0, handletextpad=0.4, columnspacing=1.1)
    save(fig, 4, output)

    # --- Figure 5: Representation-level transport associations (n = 15) ---
    h4 = pd.read_csv(TABLES / "representation_transport_associations.csv")
    families = [
        ("radiomics", "Radiomics", COBALT, "D", 68),
        ("dinov2", "DINOv2", EMERALD, "s", 56),
        ("biomedclip", "BiomedCLIP", AMBER, "^", 74),
        ("efficientnet", "EfficientNet-B0", CORAL, "P", 74),
    ]
    fig = plt.figure(figsize=(8.8, 4.05))
    gs = GridSpec(1, 2, figure=fig, wspace=0.10, bottom=0.24, top=0.90, left=0.10, right=0.98)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)

    style_box_axis(ax_a, grid_axis="both")
    for prefix, _, col, mk, sz in families:
        sub = h4[h4["representation_id"].str.startswith(prefix)]
        ax_a.scatter(sub["mean_training_source_drift"], sub["mean_ge_excess_brier"], s=sz, color=col, marker=mk, edgecolor=INK, linewidth=0.8, zorder=4)
    ax_a.text(
        0.96, 0.56, "Spearman $\\rho$ = 0.257\n(95% CI: \u22120.379 to 0.854)",
        transform=ax_a.transAxes, ha="right", va="center", fontsize=8.0, color=INK,
        bbox=dict(boxstyle="square,pad=0.3", facecolor="white", edgecolor="#CCCCCC", linewidth=0.8),
    )
    ax_a.set_xlim(0.04, 0.34)
    ax_a.set_ylim(0.010, 0.112)
    ax_a.set_xlabel("Training-only source perturbation drift")
    ax_a.set_ylabel("Mean GE excess Brier score")
    ax_a.set_title("(a)", loc="left", pad=6)

    style_box_axis(ax_b, grid_axis="both")
    plt.setp(ax_b.get_yticklabels(), visible=False)
    for prefix, _, col, mk, sz in families:
        sub = h4[h4["representation_id"].str.startswith(prefix)]
        xv = sub["device_decoding_balanced_accuracy"].to_numpy()
        yv = sub["mean_ge_excess_brier"].to_numpy()
        if {"device_decoding_ci_low", "device_decoding_ci_high"}.issubset(sub.columns):
            xlo = np.maximum(0.0, xv - sub["device_decoding_ci_low"].to_numpy())
            xhi = np.maximum(0.0, sub["device_decoding_ci_high"].to_numpy() - xv)
            ax_b.errorbar(xv, yv, xerr=[xlo, xhi], fmt=mk, color=col, ecolor=INK, elinewidth=0.9, capsize=2.2, capthick=0.8, markersize=np.sqrt(sz), markeredgecolor=INK, markeredgewidth=0.8, zorder=4)
        else:
            ax_b.scatter(xv, yv, s=sz, color=col, marker=mk, edgecolor=INK, linewidth=0.8, zorder=4)
    ax_b.text(
        0.04, 0.94, "Chance = 0.250 (off-scale left)",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=8.0, style="italic", color=MUTED,
        bbox=dict(boxstyle="square,pad=0.3", facecolor="white", edgecolor="#CCCCCC", linewidth=0.8),
    )
    ax_b.set_xlim(0.78, 1.012)
    ax_b.set_xlabel("Device-decoding balanced accuracy (95% CI)")
    ax_b.set_title("(b)", loc="left", pad=6)

    handles = [
        plt.Line2D([0], [0], marker=mk, color="none", markerfacecolor=col, markeredgecolor=INK, markeredgewidth=0.8, markersize=7.2, label=f"{label} (n={int(h4['representation_id'].str.startswith(prefix).sum())})")
        for prefix, label, col, mk, _ in families
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.02), ncol=4, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.2, handletextpad=0.4, columnspacing=1.3)
    save(fig, 5, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced")
    args = parser.parse_args()
    table_out = args.output / "tables"
    figure_out = args.output / "figures"
    if args.output.resolve().is_relative_to((ROOT / "results").resolve()):
        parser.error("Choose an output directory outside the shipped results.")
    table_out.mkdir(parents=True, exist_ok=True)
    figure_out.mkdir(parents=True, exist_ok=True)
    build_tables(table_out)
    build_figures(figure_out)
    print(f"Rebuilt five table files and Figures 2, 4 and 5 in {args.output.name}/.")
    print("The supplied Figure 1 diagram and Figure 3 patch-grid image are in results/figures/.")


if __name__ == "__main__":
    main()
