"""Post-review sensitivity analyses for the final Paper 1 manuscript.

These analyses do not alter the frozen Phase 9 confirmatory artifacts. They
answer reviewer questions with BUS-BRA only and are reported as post-review
sensitivity or descriptive analyses.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bus_feature_reliability.phase6_metrics import (
    calibration_intercept_slope,
    integrate_risk_curve,
    tie_block_risk_curve,
)
from bus_feature_reliability.perturbations import apply_condition, condition_catalog
from bus_feature_reliability.preprocessing import letterbox_rgb
from bus_feature_reliability.representation_pilot import (
    letterbox_mask,
    patch_overlap_weights,
)


RADIOMICS = "radiomics_original_intratumoral_bin8"
DINO_LOCAL = "dinov2_small_block12_lesion_patch_mean_full_frame"
DINO_GLOBAL = "dinov2_small_block12_global_patch_mean_full_frame"
DINO_RING = "dinov2_small_block12_lesion_plus_relative_ring_mean_full_frame"
DINO_CLS = "dinov2_small_block12_cls_full_frame"
H1_CONDITION = "signed_distance_boundary_jitter_0.10_req"
H2_CONDITION = "zero_outside_lesion_plus_0.25_req_ring"
PRIMARY_REPRESENTATIONS = (RADIOMICS, DINO_LOCAL, DINO_GLOBAL)
REPEATS = ("r1_official", "r2_seed1703", "r3_seed1702")


def _seed(material: str) -> int:
    return int(hashlib.sha256(material.encode("utf-8")).hexdigest()[:8], 16)


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def _write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=lambda key: (p_values[key], key))
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for index, key in enumerate(ordered):
        value = min(1.0, (count - index) * p_values[key])
        running = max(running, value)
        adjusted[key] = running
    return adjusted


def _entropy(probability: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def _probability_metrics(labels: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.int8)
    p = np.asarray(probability, dtype=np.float64)
    intercept, slope = calibration_intercept_slope(y, p)
    loss = (p - y) ** 2
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier_score": float(np.mean(loss)),
        "calibration_intercept": float(intercept),
        "calibration_slope": float(slope),
        "aug_rc": float(integrate_risk_curve(tie_block_risk_curve(_entropy(p), loss))),
    }


def _stratified_case_sample(
    rng: np.random.Generator,
    case_ids: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    return np.concatenate(
        [
            rng.choice(case_ids[labels == value], size=int(np.sum(labels == value)), replace=True)
            for value in (0, 1)
        ]
    )


def patch_grid_diagnostics(root: Path, output_dir: Path) -> dict[str, Any]:
    """Quantify how native contour jitter propagates to DINOv2 token weights."""

    manifest = pd.read_parquet(root / "data" / "manifests" / "busbra_manifest_v1.parquet")
    with (root / "protocol" / "frozen_config_v1" / "perturbations.yaml").open(
        encoding="utf-8"
    ) as handle:
        perturbation_config = yaml.safe_load(handle)
    conditions = [
        item
        for item in condition_catalog(perturbation_config)
        if item["condition_id"] == H1_CONDITION
    ]
    if len(conditions) != 3:
        raise RuntimeError("The registered H1 condition must have exactly three replicates.")

    rows: list[dict[str, Any]] = []
    for source in manifest.itertuples(index=False):
        with Image.open(root / str(source.mask_relative_path)) as handle:
            mask = np.asarray(handle.convert("L"), dtype=np.uint8)
        height, width = mask.shape
        blank = np.zeros((height, width), dtype=np.uint8)
        _, transform = letterbox_rgb(Image.new("RGB", (width, height)), target_size=224)
        clean_transformed = letterbox_mask(mask, transform)
        clean_weights = patch_overlap_weights(clean_transformed).astype(np.float64)
        clean_active = clean_weights > 0
        clean_normalized = clean_weights / clean_weights.sum()
        native_clean = mask > 0
        for condition in conditions:
            result = apply_condition(
                blank,
                mask,
                condition,
                image_id=str(source.image_id),
                base_seed=1729,
            )
            if not result.valid:
                continue
            perturbed_native = result.mask > 0
            perturbed_transformed = letterbox_mask(result.mask, transform)
            perturbed_weights = patch_overlap_weights(perturbed_transformed).astype(np.float64)
            perturbed_active = perturbed_weights > 0
            perturbed_normalized = perturbed_weights / perturbed_weights.sum()
            active_union = np.logical_or(clean_active, perturbed_active).sum()
            native_union = np.logical_or(native_clean, perturbed_native).sum()
            weight_union = np.maximum(clean_weights, perturbed_weights).sum()
            rows.append(
                {
                    "image_id": str(source.image_id),
                    "case_id": int(source.case_id),
                    "replicate": int(condition["replicate"]),
                    "lesion_area_fraction": float(source.lesion_area_fraction),
                    "native_mask_jaccard": float(
                        np.logical_and(native_clean, perturbed_native).sum() / native_union
                    ),
                    "active_patch_jaccard": float(
                        np.logical_and(clean_active, perturbed_active).sum() / active_union
                    ),
                    "fractional_weight_jaccard": float(
                        np.minimum(clean_weights, perturbed_weights).sum() / weight_union
                    ),
                    "normalized_weight_total_variation": float(
                        0.5 * np.abs(clean_normalized - perturbed_normalized).sum()
                    ),
                    "clean_active_patches": int(clean_active.sum()),
                    "perturbed_active_patches": int(perturbed_active.sum()),
                    "active_patch_membership_unchanged": bool(
                        np.array_equal(clean_active, perturbed_active)
                    ),
                }
            )
    image_frame = pd.DataFrame(rows)
    if len(image_frame) != len(manifest) * 3:
        raise RuntimeError("Patch-grid diagnostics did not cover every image-replicate pair.")
    _write_csv(image_frame, output_dir / "tables" / "patch_grid_image_diagnostics_v1.csv")

    case_frame = (
        image_frame.groupby("case_id", sort=True)
        .agg(
            lesion_area_fraction=("lesion_area_fraction", "mean"),
            native_mask_jaccard=("native_mask_jaccard", "mean"),
            active_patch_jaccard=("active_patch_jaccard", "mean"),
            fractional_weight_jaccard=("fractional_weight_jaccard", "mean"),
            normalized_weight_total_variation=("normalized_weight_total_variation", "mean"),
            mean_clean_active_patches=("clean_active_patches", "mean"),
            mean_perturbed_active_patches=("perturbed_active_patches", "mean"),
            unchanged_fraction=("active_patch_membership_unchanged", "mean"),
        )
        .reset_index()
    )
    case_frame["lesion_size_quartile"] = pd.qcut(
        case_frame["lesion_area_fraction"],
        q=4,
        labels=["Q1 smallest", "Q2", "Q3", "Q4 largest"],
    ).astype(str)
    drift = pd.read_parquet(
        root / "artifacts" / "results" / "phase7" / "paired_prediction_drift_v1.parquet",
        columns=[
            "case_id",
            "repeat_id",
            "representation_id",
            "condition_id",
            "absolute_probability_drift",
        ],
    )
    h1 = drift.loc[
        drift["condition_id"].eq(H1_CONDITION)
        & drift["representation_id"].isin([RADIOMICS, DINO_LOCAL])
    ]
    case_drift = (
        h1.groupby(["case_id", "representation_id"], sort=True)[
            "absolute_probability_drift"
        ]
        .mean()
        .unstack("representation_id")
        .reset_index()
        .rename(columns={RADIOMICS: "radiomics_drift", DINO_LOCAL: "dino_local_drift"})
    )
    case_frame = case_frame.merge(case_drift, on="case_id", how="left", validate="one_to_one")
    case_frame["h1_case_effect"] = case_frame["radiomics_drift"] - case_frame["dino_local_drift"]
    _write_csv(case_frame, output_dir / "tables" / "patch_grid_case_diagnostics_v1.csv")

    summary_rows: list[dict[str, Any]] = []
    for level, part in [("All cases", case_frame), *case_frame.groupby("lesion_size_quartile")]:
        summary_rows.append(
            {
                "lesion_size_group": str(level),
                "n_cases": int(len(part)),
                "mean_native_mask_jaccard": float(part["native_mask_jaccard"].mean()),
                "mean_active_patch_jaccard": float(part["active_patch_jaccard"].mean()),
                "mean_fractional_weight_jaccard": float(
                    part["fractional_weight_jaccard"].mean()
                ),
                "mean_normalized_weight_total_variation": float(
                    part["normalized_weight_total_variation"].mean()
                ),
                "median_unchanged_fraction": float(part["unchanged_fraction"].median()),
                "cases_all_active_sets_unchanged": int(np.sum(part["unchanged_fraction"] == 1.0)),
                "mean_dino_local_probability_drift": float(part["dino_local_drift"].mean()),
                "mean_h1_case_effect": float(part["h1_case_effect"].mean()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    _write_csv(summary, output_dir / "tables" / "patch_grid_summary_v1.csv")

    rho, p_value = spearmanr(
        case_frame["normalized_weight_total_variation"],
        case_frame["dino_local_drift"],
    )
    association = pd.DataFrame(
        [
            {
                "association": "normalized token-weight change vs local DINOv2 probability drift",
                "spearman_rho": float(rho),
                "p_value_descriptive": float(p_value),
                "n_cases": int(len(case_frame)),
                "inference_role": "post_review_descriptive",
            }
        ]
    )
    _write_csv(association, output_dir / "tables" / "patch_grid_association_v1.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    axes[0].hist(case_frame["native_mask_jaccard"], bins=30, alpha=0.75, label="Native mask")
    axes[0].hist(
        case_frame["fractional_weight_jaccard"],
        bins=30,
        alpha=0.75,
        label="Fractional token weights",
    )
    axes[0].set_xlabel("Jaccard similarity")
    axes[0].set_ylabel("Cases")
    axes[0].set_title("A. Native and token-grid overlap")
    axes[0].legend(frameon=False, fontsize=8)
    order = ["Q1 smallest", "Q2", "Q3", "Q4 largest"]
    box_values = [
        case_frame.loc[case_frame["lesion_size_quartile"].eq(level), "unchanged_fraction"]
        for level in order
    ]
    axes[1].boxplot(box_values, tick_labels=["Q1", "Q2", "Q3", "Q4"], showfliers=False)
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].set_xlabel("Lesion-area quartile")
    axes[1].set_ylabel("Fraction of replicates\nwith unchanged active patches")
    axes[1].set_title("B. Patch membership stability")
    axes[2].scatter(
        case_frame["normalized_weight_total_variation"],
        case_frame["dino_local_drift"],
        s=12,
        alpha=0.45,
        edgecolors="none",
    )
    axes[2].set_xlabel("Normalized token-weight change")
    axes[2].set_ylabel("Local DINOv2 probability drift")
    axes[2].set_title(f"C. Downstream association (rho={rho:.2f})")
    fig.tight_layout()
    _save_figure(fig, output_dir / "figures" / "patch_grid_diagnostics_v1.png")
    return {
        "image_rows": int(len(image_frame)),
        "case_rows": int(len(case_frame)),
        "spearman_rho": float(rho),
        "cases_all_active_sets_unchanged": int(np.sum(case_frame["unchanged_fraction"] == 1.0)),
    }


def _mean_case_drift_effect(
    drift: pd.DataFrame,
    condition: str,
    left: str,
    right: str,
) -> pd.Series:
    selected = drift.loc[
        drift["condition_id"].eq(condition)
        & drift["representation_id"].isin([left, right])
    ]
    wide = selected.pivot_table(
        index=["repeat_id", "case_id"],
        columns="representation_id",
        values="absolute_probability_drift",
        aggfunc="mean",
    ).reset_index()
    wide["effect"] = wide[left] - wide[right]
    return wide.groupby("case_id", sort=True)["effect"].mean()


def _sign_flip_p_value(effect: pd.Series, replicates: int, seed: int) -> float:
    values = effect.to_numpy(dtype=np.float64)
    observed = float(values.mean())
    rng = np.random.default_rng(seed)
    count = 0
    remaining = replicates
    while remaining:
        batch = min(1000, remaining)
        signs = rng.integers(0, 2, size=(batch, len(values)), dtype=np.int8) * 2 - 1
        count += int(np.sum((signs * values).mean(axis=1) >= observed))
        remaining -= batch
    return float((1 + count) / (replicates + 1))


def _h3_swap_p_value(clean: pd.DataFrame, replicates: int, seed: int) -> float:
    selected = clean.loc[
        clean["probe_id"].eq("l2_logistic")
        & clean["representation_id"].isin([DINO_LOCAL, DINO_GLOBAL])
        & clean["valid_case"]
    ]
    wide = selected.pivot(
        index=["repeat_id", "case_id", "pathology_true"],
        columns="representation_id",
        values="calibrated_probability",
    ).reset_index()
    cases = np.asarray(sorted(wide["case_id"].unique()), dtype=np.int32)
    indexed = {
        repeat: part.set_index("case_id").loc[cases]
        for repeat, part in wide.groupby("repeat_id", sort=True)
    }
    observed = float(
        np.mean(
            [
                roc_auc_score(part["pathology_true"].eq("malignant"), part[DINO_LOCAL])
                - roc_auc_score(part["pathology_true"].eq("malignant"), part[DINO_GLOBAL])
                for part in indexed.values()
            ]
        )
    )
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(replicates):
        swap = rng.integers(0, 2, size=len(cases), dtype=np.int8).astype(bool)
        estimates = []
        for part in indexed.values():
            y = part["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
            local = part[DINO_LOCAL].to_numpy(dtype=np.float64).copy()
            global_ = part[DINO_GLOBAL].to_numpy(dtype=np.float64).copy()
            left = np.where(swap, global_, local)
            right = np.where(swap, local, global_)
            estimates.append(roc_auc_score(y, left) - roc_auc_score(y, right))
        if float(np.mean(estimates)) >= observed:
            count += 1
    return float((1 + count) / (replicates + 1))


def confirmatory_inference_sensitivity(root: Path, output_dir: Path) -> dict[str, Any]:
    drift = pd.read_parquet(
        root / "artifacts" / "results" / "phase7" / "paired_prediction_drift_v1.parquet"
    )
    clean = pd.read_parquet(
        root / "artifacts" / "results" / "phase6" / "case_predictions_clean_v1.parquet"
    )
    registered = pd.read_parquet(
        root / "artifacts" / "results" / "phase7" / "confirmatory_inference_v1.parquet"
    ).set_index("hypothesis_id")
    h1_effect = _mean_case_drift_effect(drift, H1_CONDITION, RADIOMICS, DINO_LOCAL)
    h2_effect = _mean_case_drift_effect(drift, H2_CONDITION, DINO_GLOBAL, DINO_LOCAL)
    replicates = 10_000
    raw = {
        "H1": _sign_flip_p_value(h1_effect, replicates, _seed("review|H1|sign_flip")),
        "H2": _sign_flip_p_value(h2_effect, replicates, _seed("review|H2|sign_flip")),
        "H3": _h3_swap_p_value(clean, replicates, _seed("review|H3|paired_swap")),
    }
    adjusted = _holm_adjust(raw)
    rows = []
    tests = {
        "H1": "paired case sign-flip randomization",
        "H2": "paired case sign-flip randomization",
        "H3": "paired case model-label swap test against equal AUROC",
    }
    for hypothesis in ("H1", "H2", "H3"):
        source = registered.loc[hypothesis]
        rows.append(
            {
                "hypothesis_id": hypothesis,
                "effect_estimate": float(source["effect_estimate"]),
                "ci_low": float(source["ci_low"]),
                "ci_high": float(source["ci_high"]),
                "registered_boundary": float(source["null_boundary"]),
                "randomization_test": tests[hypothesis],
                "randomization_replicates": replicates,
                "raw_p_value": raw[hypothesis],
                "holm_adjusted_p_value": adjusted[hypothesis],
                "reporting_precision": f"p <= {adjusted[hypothesis]:.6f} at Monte Carlo resolution"
                if adjusted[hypothesis] <= 3 / (replicates + 1)
                else f"p = {adjusted[hypothesis]:.6f}",
                "analysis_role": "post_review_inference_sensitivity",
            }
        )
    inference = pd.DataFrame(rows)
    _write_csv(inference, output_dir / "tables" / "confirmatory_randomization_v1.csv")

    h3 = registered.loc["H3"]
    margin_rows = []
    for margin in (-0.01, -0.02, -0.03):
        margin_rows.append(
            {
                "margin": margin,
                "effect_estimate": float(h3["effect_estimate"]),
                "ci_low": float(h3["ci_low"]),
                "ci_high": float(h3["ci_high"]),
                "lower_ci_above_margin": bool(float(h3["ci_low"]) > margin),
                "conclusion": "supported_by_interval_inversion"
                if float(h3["ci_low"]) > margin
                else "not_supported",
            }
        )
    margins = pd.DataFrame(margin_rows)
    _write_csv(margins, output_dir / "tables" / "h3_margin_sensitivity_v1.csv")

    h2_global = float(
        drift.loc[
            drift["condition_id"].eq(H2_CONDITION)
            & drift["representation_id"].eq(DINO_GLOBAL),
            "absolute_probability_drift",
        ].mean()
    )
    h2_local = float(
        drift.loc[
            drift["condition_id"].eq(H2_CONDITION)
            & drift["representation_id"].eq(DINO_LOCAL),
            "absolute_probability_drift",
        ].mean()
    )
    practical = pd.DataFrame(
        [
            {
                "global_absolute_probability_drift": h2_global,
                "local_absolute_probability_drift": h2_local,
                "absolute_reduction": h2_global - h2_local,
                "relative_reduction_percent": 100.0 * (h2_global - h2_local) / h2_global,
                "interpretation": "statistically clear but modest relative reduction",
            }
        ]
    )
    _write_csv(practical, output_dir / "tables" / "h2_practical_effect_v1.csv")
    return {
        "randomization_replicates": replicates,
        "maximum_adjusted_p_value": float(max(adjusted.values())),
        "h2_relative_reduction_percent": float(practical.iloc[0]["relative_reduction_percent"]),
    }


def clean_performance_intervals(root: Path, output_dir: Path) -> pd.DataFrame:
    clean = pd.read_parquet(
        root / "artifacts" / "results" / "phase6" / "case_predictions_clean_v1.parquet"
    )
    representations = (RADIOMICS, DINO_LOCAL, DINO_GLOBAL, DINO_RING, DINO_CLS)
    selected = clean.loc[
        clean["representation_id"].isin(representations)
        & clean["probe_id"].eq("l2_logistic")
        & clean["valid_case"]
    ].copy()
    case_meta = (
        selected[["case_id", "pathology_true"]]
        .drop_duplicates()
        .sort_values("case_id")
    )
    case_ids = case_meta["case_id"].to_numpy(dtype=np.int32)
    labels = case_meta["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
    rows: list[dict[str, Any]] = []
    replicates = 2000
    for representation in representations:
        by_repeat = {
            repeat: part.set_index("case_id").loc[case_ids]
            for repeat, part in selected.loc[
                selected["representation_id"].eq(representation)
            ].groupby("repeat_id", sort=True)
        }
        observed_by_repeat = [
            _probability_metrics(
                part["pathology_true"].eq("malignant").to_numpy(dtype=np.int8),
                part["calibrated_probability"].to_numpy(dtype=np.float64),
            )
            for part in by_repeat.values()
        ]
        rng = np.random.default_rng(_seed(f"review|clean|{representation}"))
        draws = {metric: np.empty(replicates) for metric in observed_by_repeat[0]}
        for bootstrap_id in range(replicates):
            sampled = _stratified_case_sample(rng, case_ids, labels)
            values = []
            for part in by_repeat.values():
                sample = part.loc[sampled]
                values.append(
                    _probability_metrics(
                        sample["pathology_true"].eq("malignant").to_numpy(dtype=np.int8),
                        sample["calibrated_probability"].to_numpy(dtype=np.float64),
                    )
                )
            for metric in draws:
                draws[metric][bootstrap_id] = float(np.mean([item[metric] for item in values]))
        for metric in draws:
            low, high = np.nanpercentile(draws[metric], [2.5, 97.5])
            rows.append(
                {
                    "representation_id": representation,
                    "metric_id": metric,
                    "estimate": float(np.mean([item[metric] for item in observed_by_repeat])),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "n_cases": int(len(case_ids)),
                    "bootstrap_replicates": replicates,
                }
            )
    output = pd.DataFrame(rows)
    _write_csv(output, output_dir / "tables" / "clean_performance_intervals_v1.csv")
    return output


def _standardized_brier(labels: np.ndarray, probability: np.ndarray, prevalence: float) -> float:
    y = np.asarray(labels, dtype=np.int8)
    p = np.asarray(probability, dtype=np.float64)
    loss = (p - y) ** 2
    positive = float(np.mean(loss[y == 1]))
    negative = float(np.mean(loss[y == 0]))
    return float(prevalence * positive + (1.0 - prevalence) * negative)


def device_transport_sensitivity(root: Path, output_dir: Path) -> dict[str, Any]:
    holdout = pd.read_parquet(
        root / "artifacts" / "results" / "phase8" / "device_holdout_predictions_v1.parquet"
    )
    clean = pd.read_parquet(
        root / "artifacts" / "results" / "phase6" / "case_predictions_clean_v1.parquet"
    )
    manifest = pd.read_parquet(
        root / "data" / "manifests" / "busbra_manifest_v1.parquet",
        columns=["case_id", "metadata_pathology", "metadata_device"],
    )
    case_meta = manifest.drop_duplicates("case_id").set_index("case_id")
    overall_prevalence = float(case_meta["metadata_pathology"].eq("malignant").mean())
    transport = pd.read_parquet(
        root / "artifacts" / "results" / "phase8" / "device_transport_v1.parquet"
    )
    device_metrics = pd.read_parquet(
        root / "artifacts" / "results" / "phase8" / "device_metrics_v1.parquet"
    )

    expanded = transport.loc[
        transport["representation_id"].isin(PRIMARY_REPRESENTATIONS)
        & transport["held_out_device"].isin(["GE Logiq 5", "GE Logiq 7"])
        & transport["metric_id"].isin(
            ["roc_auc", "brier_score", "calibration_intercept", "calibration_slope", "aug_rc"]
        )
    ].copy()
    held_ci = device_metrics[
        ["representation_id", "held_out_device", "metric_id", "ci_low", "ci_high"]
    ].rename(columns={"ci_low": "held_out_ci_low", "ci_high": "held_out_ci_high"})
    expanded = expanded.merge(
        held_ci,
        on=["representation_id", "held_out_device", "metric_id"],
        how="left",
        validate="one_to_one",
    )
    expanded["internal_reference_definition"] = (
        "mean of three case-grouped BUS-BRA outer-test OOF estimates; models differ from device-holdout fits"
    )
    _write_csv(expanded, output_dir / "tables" / "device_transport_expanded_v1.csv")

    rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    replicates = 2000
    for representation in PRIMARY_REPRESENTATIONS:
        internal_rep = clean.loc[
            clean["representation_id"].eq(representation)
            & clean["probe_id"].eq("l2_logistic")
            & clean["valid_case"]
        ].copy()
        internal_rep["device_exact"] = internal_rep["case_id"].map(
            case_meta["metadata_device"]
        )
        for device in ("GE Logiq 5", "GE Logiq 7"):
            held = holdout.loc[
                holdout["representation_id"].eq(representation)
                & holdout["held_out_device"].eq(device)
                & holdout["valid_case"]
            ].copy()
            exact = str(held["held_out_device_exact"].iloc[0])
            source = internal_rep.loc[~internal_rep["device_exact"].eq(exact)].copy()
            held_y = held["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
            held_p = held["calibrated_probability"].to_numpy(dtype=np.float64)
            held_prev = float(held_y.mean())
            source_metrics = []
            source_standard_overall = []
            source_standard_held = []
            for _, part in source.groupby("repeat_id", sort=True):
                y = part["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
                p = part["calibrated_probability"].to_numpy(dtype=np.float64)
                source_metrics.append(float(np.mean((p - y) ** 2)))
                source_standard_overall.append(_standardized_brier(y, p, overall_prevalence))
                source_standard_held.append(_standardized_brier(y, p, held_prev))
            held_raw = float(np.mean((held_p - held_y) ** 2))
            held_standard_overall = _standardized_brier(held_y, held_p, overall_prevalence)
            held_bss = float(1.0 - held_raw / (held_prev * (1.0 - held_prev)))
            rows.append(
                {
                    "representation_id": representation,
                    "held_out_device": device,
                    "held_out_n_cases": int(len(held)),
                    "held_out_prevalence": held_prev,
                    "overall_busbra_prevalence": overall_prevalence,
                    "held_out_raw_brier": held_raw,
                    "held_out_brier_skill_score": held_bss,
                    "held_out_standardized_brier_overall_prevalence": held_standard_overall,
                    "source_oof_raw_brier": float(np.mean(source_metrics)),
                    "source_oof_standardized_brier_overall_prevalence": float(
                        np.mean(source_standard_overall)
                    ),
                    "source_oof_standardized_brier_heldout_prevalence": float(
                        np.mean(source_standard_held)
                    ),
                    "standardized_delta_overall_prevalence": held_standard_overall
                    - float(np.mean(source_standard_overall)),
                    "pathology_matched_delta": held_raw - float(np.mean(source_standard_held)),
                    "comparator_definition": (
                        "source-device cases from repeated case-grouped outer-test OOF predictions; "
                        "standardized by class-conditional Brier loss"
                    ),
                }
            )

            held_case_ids = held["case_id"].to_numpy(dtype=np.int32)
            held_labels = held_y
            source_case_meta = (
                source[["case_id", "pathology_true"]]
                .drop_duplicates()
                .sort_values("case_id")
            )
            source_case_ids = source_case_meta["case_id"].to_numpy(dtype=np.int32)
            source_labels = source_case_meta["pathology_true"].eq("malignant").to_numpy(
                dtype=np.int8
            )
            held_indexed = held.set_index("case_id")
            source_indexed = {
                repeat: part.set_index("case_id")
                for repeat, part in source.groupby("repeat_id", sort=True)
            }
            rng = np.random.default_rng(_seed(f"review|device|{representation}|{device}"))
            draw_overall = np.empty(replicates)
            draw_matched = np.empty(replicates)
            for bootstrap_id in range(replicates):
                sampled_held = _stratified_case_sample(rng, held_case_ids, held_labels)
                sampled_source = _stratified_case_sample(rng, source_case_ids, source_labels)
                held_part = held_indexed.loc[sampled_held]
                hy = held_part["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
                hp = held_part["calibrated_probability"].to_numpy(dtype=np.float64)
                source_overall = []
                source_held = []
                for part in source_indexed.values():
                    sampled = part.loc[sampled_source]
                    sy = sampled["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
                    sp = sampled["calibrated_probability"].to_numpy(dtype=np.float64)
                    source_overall.append(_standardized_brier(sy, sp, overall_prevalence))
                    source_held.append(_standardized_brier(sy, sp, held_prev))
                draw_overall[bootstrap_id] = _standardized_brier(
                    hy, hp, overall_prevalence
                ) - float(np.mean(source_overall))
                draw_matched[bootstrap_id] = float(np.mean((hp - hy) ** 2)) - float(
                    np.mean(source_held)
                )
            for analysis_id, draws in (
                ("overall_prevalence_standardized_delta", draw_overall),
                ("heldout_prevalence_matched_delta", draw_matched),
            ):
                low, high = np.percentile(draws, [2.5, 97.5])
                bootstrap_rows.append(
                    {
                        "representation_id": representation,
                        "held_out_device": device,
                        "analysis_id": analysis_id,
                        "estimate": float(np.mean(draws)),
                        "ci_low": float(low),
                        "ci_high": float(high),
                        "bootstrap_replicates": replicates,
                    }
                )
    standardized = pd.DataFrame(rows)
    intervals = pd.DataFrame(bootstrap_rows)
    _write_csv(standardized, output_dir / "tables" / "device_brier_standardization_v1.csv")
    _write_csv(intervals, output_dir / "tables" / "device_brier_standardization_intervals_v1.csv")
    return {
        "expanded_rows": int(len(expanded)),
        "standardized_rows": int(len(standardized)),
        "bootstrap_replicates": replicates,
    }


def context_intervention_summary(root: Path, output_dir: Path) -> pd.DataFrame:
    drift = pd.read_parquet(
        root / "artifacts" / "results" / "phase7" / "paired_prediction_drift_v1.parquet"
    )
    conditions = [
        H2_CONDITION,
        *sorted(
            value
            for value in drift["condition_id"].unique()
            if str(value).startswith("lesion_centered_crop_margin_")
        ),
    ]
    selected = drift.loc[
        drift["condition_id"].isin(conditions)
        & drift["representation_id"].isin([DINO_GLOBAL, DINO_LOCAL])
    ]
    case = (
        selected.groupby(["condition_id", "case_id", "representation_id"], sort=True)[
            "absolute_probability_drift"
        ]
        .mean()
        .unstack("representation_id")
        .reset_index()
    )
    case["global_minus_local"] = case[DINO_GLOBAL] - case[DINO_LOCAL]
    rows = []
    for condition, part in case.groupby("condition_id", sort=True):
        rng = np.random.default_rng(_seed(f"review|context|{condition}"))
        values = part["global_minus_local"].to_numpy(dtype=np.float64)
        draws = np.empty(2000)
        for index in range(len(draws)):
            draws[index] = float(np.mean(rng.choice(values, size=len(values), replace=True)))
        low, high = np.percentile(draws, [2.5, 97.5])
        rows.append(
            {
                "condition_id": condition,
                "intervention_label": "registered outside-ring zeroing"
                if condition == H2_CONDITION
                else "lesion-centred crop re-encoded as complete input",
                "global_mean_absolute_probability_drift": float(part[DINO_GLOBAL].mean()),
                "local_mean_absolute_probability_drift": float(part[DINO_LOCAL].mean()),
                "global_minus_local": float(part["global_minus_local"].mean()),
                "ci_low": float(low),
                "ci_high": float(high),
                "n_cases": int(len(part)),
                "analysis_role": "registered_primary" if condition == H2_CONDITION else "supporting",
            }
        )
    output = pd.DataFrame(rows)
    _write_csv(output, output_dir / "tables" / "context_intervention_summary_v1.csv")
    return output


def _representation_family(representation_id: str) -> str:
    value = str(representation_id)
    if value.startswith("radiomics"):
        return "Radiomics"
    if value.startswith("dinov2"):
        return "DINOv2"
    if value.startswith("biomedclip"):
        return "BiomedCLIP"
    if value.startswith("efficientnet"):
        return "EfficientNet"
    return "Other"


def h4_family_sensitivity(root: Path, output_dir: Path) -> dict[str, Any]:
    source = pd.read_parquet(
        root / "artifacts" / "results" / "phase8" / "h4_source_drift_transport_v1.parquet"
    ).copy()
    source["family"] = source["representation_id"].map(_representation_family)
    original = spearmanr(source["mean_training_source_drift"], source["mean_ge_excess_brier"])
    representatives = {
        "Radiomics": RADIOMICS,
        "DINOv2": DINO_LOCAL,
        "BiomedCLIP": "biomedclip_projected_global_embedding",
        "EfficientNet": "efficientnet_b0_global_average_pool",
    }
    representative = source.loc[
        source.apply(
            lambda row: representatives.get(str(row["family"])) == row["representation_id"],
            axis=1,
        )
    ]
    rep_corr = spearmanr(
        representative["mean_training_source_drift"],
        representative["mean_ge_excess_brier"],
    )
    family = (
        source.groupby("family", sort=True)
        .agg(
            n_representations=("representation_id", "count"),
            median_source_drift=("mean_training_source_drift", "median"),
            median_ge_excess_brier=("mean_ge_excess_brier", "median"),
            median_device_decoding=("device_decoding_balanced_accuracy", "median"),
        )
        .reset_index()
    )
    family_corr = spearmanr(family["median_source_drift"], family["median_ge_excess_brier"])
    correlation = pd.DataFrame(
        [
            {
                "analysis": "registered correlated representations",
                "n_units": int(len(source)),
                "spearman_rho": float(original.statistic),
                "p_value_descriptive": float(original.pvalue),
            },
            {
                "analysis": "one prespecified representative per family",
                "n_units": int(len(representative)),
                "spearman_rho": float(rep_corr.statistic),
                "p_value_descriptive": float(rep_corr.pvalue),
            },
            {
                "analysis": "family medians",
                "n_units": int(len(family)),
                "spearman_rho": float(family_corr.statistic),
                "p_value_descriptive": float(family_corr.pvalue),
            },
        ]
    )
    _write_csv(correlation, output_dir / "tables" / "h4_family_sensitivity_v1.csv")
    _write_csv(family, output_dir / "tables" / "h4_family_medians_v1.csv")

    applicability = source[["representation_id", "family"]].copy()
    applicability["contour_condition_applicable"] = applicability["representation_id"].map(
        lambda value: bool(str(value).startswith("radiomics") or "lesion_" in str(value))
    )
    applicability["context_condition_applicable"] = applicability["representation_id"].map(
        lambda value: not str(value).startswith("radiomics")
    )
    applicability["structural_zero_policy"] = "report_not_applicable_not_perfect_robustness"
    _write_csv(applicability, output_dir / "tables" / "perturbation_applicability_v1.csv")
    return {
        "registered_rho": float(original.statistic),
        "representative_rho": float(rep_corr.statistic),
        "family_median_rho": float(family_corr.statistic),
    }


def _evaluate_case_features(
    feature_sets: dict[str, pd.DataFrame],
    case_meta: pd.DataFrame,
    splits: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    outer = splits.loc[
        splits["partition_scope"].eq("outer")
        & splits["phase2_eligible"]
        & splits["role"].isin(["train", "test"])
    ]
    for feature_id, features in feature_sets.items():
        features = features.sort_index()
        columns = list(features.columns)
        for partition, part in outer.groupby("partition_id", sort=True):
            train_ids = part.loc[part["role"].eq("train"), "case_id"].astype(int).to_numpy()
            test_ids = part.loc[part["role"].eq("test"), "case_id"].astype(int).to_numpy()
            train_ids = np.asarray([value for value in train_ids if value in features.index])
            test_ids = np.asarray([value for value in test_ids if value in features.index])
            x_train = features.loc[train_ids, columns].to_numpy(dtype=np.float64)
            x_test = features.loc[test_ids, columns].to_numpy(dtype=np.float64)
            for task in ("malignancy", "device"):
                if task == "malignancy":
                    y_train = case_meta.loc[train_ids, "pathology"].eq("malignant").to_numpy()
                    y_test = case_meta.loc[test_ids, "pathology"].eq("malignant").to_numpy()
                    model = make_pipeline(
                        SimpleImputer(strategy="median"),
                        StandardScaler(),
                        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=0),
                    )
                    model.fit(x_train, y_train)
                    probability = model.predict_proba(x_test)[:, 1]
                    metric = float(roc_auc_score(y_test, probability))
                    metric_id = "roc_auc"
                else:
                    y_train = case_meta.loc[train_ids, "device"].astype(str).to_numpy()
                    y_test = case_meta.loc[test_ids, "device"].astype(str).to_numpy()
                    model = make_pipeline(
                        SimpleImputer(strategy="median"),
                        StandardScaler(),
                        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=0),
                    )
                    model.fit(x_train, y_train)
                    predicted = model.predict(x_test)
                    metric = float(balanced_accuracy_score(y_test, predicted))
                    metric_id = "balanced_accuracy"
                rows.append(
                    {
                        "feature_control": feature_id,
                        "partition_id": str(partition),
                        "repeat_id": str(part["repeat_id"].iloc[0]),
                        "outer_fold": int(part["outer_fold"].iloc[0]),
                        "task": task,
                        "metric_id": metric_id,
                        "estimate": metric,
                        "n_features": int(len(columns)),
                        "n_train_cases": int(len(train_ids)),
                        "n_test_cases": int(len(test_ids)),
                    }
                )
    return pd.DataFrame(rows)


def dimension_and_radiomics_controls(root: Path, output_dir: Path) -> dict[str, Any]:
    manifest = pd.read_parquet(root / "data" / "manifests" / "busbra_manifest_v1.parquet")
    case_meta = (
        manifest.groupby("case_id", sort=True)
        .agg(
            pathology=("metadata_pathology", "first"),
            device=("metadata_device", "first"),
        )
    )
    dimensions = (
        manifest.assign(
            image_pixels=manifest["decoded_image_width"] * manifest["decoded_image_height"],
            aspect_ratio=manifest["decoded_image_width"] / manifest["decoded_image_height"],
        )
        .groupby("case_id", sort=True)
        .agg(
            mean_width=("decoded_image_width", "mean"),
            mean_height=("decoded_image_height", "mean"),
            mean_image_pixels=("image_pixels", "mean"),
            mean_aspect_ratio=("aspect_ratio", "mean"),
        )
    )
    dimensions_views = dimensions.copy()
    dimensions_views["view_count"] = manifest.groupby("case_id").size()

    primary = pd.read_parquet(
        root / "artifacts" / "features" / "phase5" / "radiomics_primary_v1.parquet"
    )
    feature_columns = [column for column in primary.columns if column.startswith("original_")]
    clean = primary.loc[
        primary["condition_id"].eq("clean_reference")
        & primary["representation_id"].eq(RADIOMICS)
    ]
    primary_case = clean.groupby("case_id", sort=True)[feature_columns].mean()
    no_shape_columns = [column for column in feature_columns if "shape2D" not in column]
    invariant_shape_columns = [column for column in feature_columns if "shape2D" in column]

    shape = pd.read_parquet(
        root
        / "artifacts"
        / "features"
        / "phase5"
        / "radiomics_shape_sensitivity_v1.parquet"
    )
    shape_columns = [column for column in shape.columns if column.startswith("original_shape2D")]
    shape_case = shape.loc[shape["condition_id"].eq("clean_reference")].groupby(
        "case_id", sort=True
    )[shape_columns].mean()
    feature_sets: dict[str, pd.DataFrame] = {
        "image_dimensions_only": dimensions,
        "image_dimensions_plus_view_count": dimensions_views,
        "pixel_size_shape_only": shape_case,
        "scale_invariant_shape_only": primary_case[invariant_shape_columns],
        "primary_radiomics_without_shape": primary_case[no_shape_columns],
        "primary_radiomics_all_registered_features": primary_case,
    }
    variant_specs = [
        (condition, representation)
        for condition, representation in primary[["condition_id", "representation_id"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
        if str(condition).startswith("radiomics_bin_width_")
        or str(condition).startswith("radiomics_normalization_")
    ]
    for condition, representation in variant_specs:
        part = primary.loc[
            primary["condition_id"].eq(condition)
            & primary["representation_id"].eq(representation)
        ]
        if len(part):
            feature_sets[f"{condition}_case_mean"] = part.groupby("case_id", sort=True)[
                feature_columns
            ].mean()

    splits = pd.read_parquet(root / "splits" / "paper1_outer_inner_v2.parquet")
    fold_results = _evaluate_case_features(feature_sets, case_meta, splits)
    summary = (
        fold_results.groupby(["feature_control", "task", "metric_id", "n_features"], sort=True)[
            "estimate"
        ]
        .agg(["mean", "min", "max", "std"])
        .reset_index()
        .rename(
            columns={
                "mean": "estimate",
                "min": "minimum_partition_estimate",
                "max": "maximum_partition_estimate",
                "std": "partition_standard_deviation",
            }
        )
    )
    summary["analysis_role"] = "post_review_fixed_probe_control"
    _write_csv(fold_results, output_dir / "tables" / "dimension_radiomics_control_folds_v1.csv")
    _write_csv(summary, output_dir / "tables" / "dimension_radiomics_controls_v1.csv")
    return {"feature_controls": int(summary["feature_control"].nunique()), "rows": int(len(summary))}


def revised_main_figures(root: Path, output_dir: Path) -> dict[str, str]:
    hypothesis = pd.read_csv(
        root / "artifacts" / "results" / "phase9" / "tables" / "table3_hypothesis_summary_v1.csv"
    ).set_index("hypothesis_id")
    matrix = pd.read_csv(
        root / "artifacts" / "results" / "phase9" / "representation_reliability_matrix_v1.csv"
    )
    h4 = pd.read_parquet(
        root / "artifacts" / "results" / "phase8" / "h4_source_drift_transport_v1.parquet"
    )
    h4["family"] = h4["representation_id"].map(_representation_family)

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.4))
    specs = [
        ("H1", "Radiomics minus local DINOv2\nprobability drift", 0.0),
        ("H2", "Global minus local DINOv2\noutside-ring masking drift", 0.0),
        ("H3", "Local minus global DINOv2\nclean AUROC", -0.02),
    ]
    for ax, (hypothesis_id, label, boundary) in zip(axes, specs):
        row = hypothesis.loc[hypothesis_id]
        estimate = float(row["estimate"])
        low = float(row["ci_low"])
        high = float(row["ci_high"])
        ax.errorbar(
            estimate,
            0,
            xerr=np.array([[estimate - low], [high - estimate]]),
            fmt="o",
            color="#1f4e79",
            capsize=4,
        )
        ax.axvline(boundary, color="#8a8a8a", linestyle="--", linewidth=1)
        ax.set_yticks([])
        ax.set_xlabel(label)
        ax.set_title(hypothesis_id)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Confirmatory effects with case-bootstrap 95% confidence intervals", y=1.03)
    fig.tight_layout()
    figure1 = output_dir / "figures" / "confirmatory_evidence_summary_v2.png"
    _save_figure(fig, figure1)

    labels = {
        "Radiomics": "Radiomics",
        "DINOv2 lesion-local": "DINOv2 lesion-local",
        "DINOv2 global": "DINOv2 global",
    }
    if "representation_label" not in matrix:
        raise RuntimeError("Reliability matrix lacks representation labels.")
    selected = matrix.loc[matrix["representation_label"].isin(labels)].copy()
    selected["label"] = selected["representation_label"].map(labels)
    selected = selected.set_index("label").loc[list(labels.values())].reset_index()
    panels = [
        ("contour_probability_drift", "A. Contour drift", {"DINOv2 global"}),
        ("context_probability_drift", "B. Outside-ring masking drift", {"Radiomics"}),
        ("clean_roc_auc", "C. Clean AUROC", set()),
        ("mean_ge_excess_brier", "D. GE excess Brier", set()),
        ("device_decoding_balanced_accuracy", "E. Device decoding", set()),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 4.0), sharey=True)
    y = np.arange(len(selected))
    for ax, (column, title, not_applicable) in zip(axes, panels):
        for index, row in selected.iterrows():
            label = str(row["label"])
            if label in not_applicable:
                ax.text(0.5, index, "NA", transform=ax.get_yaxis_transform(), ha="center", va="center")
            else:
                ax.scatter(float(row[column]), index, s=42, color="#1f4e79")
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", alpha=0.2)
        if column == "device_decoding_balanced_accuracy":
            ax.set_xlim(0.25, 1.0)
            ax.axvline(0.25, color="#8a8a8a", linestyle="--", linewidth=1)
        if column == "clean_roc_auc":
            ax.set_xlim(0.75, 0.95)
    axes[0].set_yticks(y, selected["label"])
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    fig.suptitle("Representation audit; structural non-applicability is shown as NA", y=1.02)
    fig.tight_layout()
    figure2 = output_dir / "figures" / "primary_reliability_matrix_v2.png"
    _save_figure(fig, figure2)

    colors = {
        "Radiomics": "#1f77b4",
        "DINOv2": "#d62728",
        "BiomedCLIP": "#2ca02c",
        "EfficientNet": "#9467bd",
        "Other": "#7f7f7f",
    }
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.1), sharey=True)
    for family, part in h4.groupby("family", sort=True):
        axes[0].scatter(
            part["mean_training_source_drift"],
            part["mean_ge_excess_brier"],
            label=family,
            color=colors.get(family, "#7f7f7f"),
            s=38,
            alpha=0.85,
        )
        axes[1].scatter(
            part["device_decoding_balanced_accuracy"],
            part["mean_ge_excess_brier"],
            label=family,
            color=colors.get(family, "#7f7f7f"),
            s=38,
            alpha=0.85,
        )
    axes[0].set_xlabel("Registered source perturbation summary")
    axes[0].set_ylabel("Mean GE excess Brier")
    axes[0].set_title("A. Limited H4 representation analysis")
    axes[1].set_xlabel("Device-decoding balanced accuracy")
    axes[1].set_xlim(0.25, 1.0)
    axes[1].axvline(0.25, color="#8a8a8a", linestyle="--", linewidth=1)
    axes[1].set_title("B. Device encoding and transport")
    for ax in axes:
        ax.grid(alpha=0.2)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    figure3 = output_dir / "figures" / "device_encoding_transport_v2.png"
    _save_figure(fig, figure3)
    return {
        "figure1": str(figure1.relative_to(root)).replace("\\", "/"),
        "figure2": str(figure2.relative_to(root)).replace("\\", "/"),
        "figure3": str(figure3.relative_to(root)).replace("\\", "/"),
    }


def run_manuscript_revision_analyses(root: Path) -> dict[str, Any]:
    root = root.resolve()
    output_dir = root / "artifacts" / "results" / "manuscript_revision"
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "analysis_version": "paper1_post_review_sensitivity_v1",
        "scope": {
            "dataset": "BUS-BRA only",
            "external_datasets_opened": False,
            "frozen_phase9_artifacts_modified": False,
            "optimized_fusion_introduced": False,
            "analysis_role": "post-review sensitivity and descriptive clarification",
        },
    }
    results["patch_grid"] = patch_grid_diagnostics(root, output_dir)
    results["inference"] = confirmatory_inference_sensitivity(root, output_dir)
    clean = clean_performance_intervals(root, output_dir)
    results["clean_intervals"] = {"rows": int(len(clean))}
    results["device"] = device_transport_sensitivity(root, output_dir)
    context = context_intervention_summary(root, output_dir)
    results["context"] = {"rows": int(len(context))}
    results["h4"] = h4_family_sensitivity(root, output_dir)
    results["controls"] = dimension_and_radiomics_controls(root, output_dir)
    results["figures"] = revised_main_figures(root, output_dir)
    _write_json(results, output_dir / "manuscript_revision_analysis_v1.json")
    return results

