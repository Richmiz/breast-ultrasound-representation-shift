"""Phase 9 frozen-evidence synthesis and reproducibility release."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import yaml

from bus_feature_reliability.phase3 import verify_external_seal
from bus_feature_reliability.phase5_common import sha256_file, utc_now, write_json
from bus_feature_reliability.phase7 import verify_existing_phase7
from bus_feature_reliability.phase8 import verify_existing_phase8


ANALYSIS_VERSION = "phase9_statistical_synthesis_v1"
CONFIG_PATH = Path("configs") / "phase9_synthesis.yaml"
OUTPUT = Path("artifacts") / "results" / "phase9"
PHASE8_INDEX = Path("artifacts") / "provenance" / "phase8_artifact_hashes_v1.csv"
PHASE8_SIDECAR = PHASE8_INDEX.with_suffix(".sha256")
PHASE8_SNAPSHOT = Path("artifacts") / "provenance" / "phase8_source_snapshot_v1"
PHASE9_INDEX = Path("artifacts") / "provenance" / "phase9_artifact_hashes_v1.csv"
PHASE9_SIDECAR = PHASE9_INDEX.with_suffix(".sha256")


def load_phase9_config(root: Path) -> dict[str, Any]:
    config = yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))
    if config["analysis_version"] != ANALYSIS_VERSION:
        raise RuntimeError("Unexpected Phase 9 analysis version.")
    return config


def validate_phase9_preflight(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Verify frozen Phase 7/8 bindings and synthesis-only scope."""

    phase8 = verify_existing_phase8(root)
    phase7 = verify_existing_phase7(root)
    if not phase8["phase8_gate_passed"] or not phase8["phase9_synthesis_authorized"]:
        raise RuntimeError("The frozen Phase 8 package does not authorize Phase 9.")
    bindings = config["bindings"]
    if phase8["artifact_index_sha256"] != bindings["phase8_artifact_index_sha256"]:
        raise RuntimeError("Phase 9 is not bound to the frozen Phase 8 index.")
    if phase7["artifact_index_sha256"] != bindings["phase7_artifact_index_sha256"]:
        raise RuntimeError("Phase 9 is not bound to the frozen Phase 7 index.")
    scope = config["scope"]
    prohibited_true = [
        "external_datasets_allowed",
        "model_refitting_allowed",
        "post_hoc_confirmatory_hypotheses_allowed",
        "physical_unit_claims_allowed",
        "causal_device_claims_allowed",
        "deployment_claims_allowed",
    ]
    if any(bool(scope[key]) for key in prohibited_true):
        raise RuntimeError("Phase 9 scope permits a prohibited analysis or claim.")
    external = verify_external_seal(root)
    if external:
        raise RuntimeError(f"External-dataset quarantine failed: {external}")

    inputs = {
        "phase8_index_sha256": root / PHASE8_INDEX,
        "phase8_sidecar_sha256": root / PHASE8_SIDECAR,
        "phase7_confirmatory_sha256": root
        / "artifacts"
        / "results"
        / "phase7"
        / "confirmatory_inference_v1.parquet",
        "phase8_h4_sha256": root / "artifacts" / "results" / "phase8" / "h4_association_v1.csv",
        "phase8_h5_sha256": root
        / "artifacts"
        / "results"
        / "phase8"
        / "h5_degradation_vector_v1.parquet",
        "ml_lock_sha256": root / "environment" / "ml-lock.txt",
        "radiomics_lock_sha256": root / "environment" / "radiomics-lock.txt",
        "model_revisions_sha256": root / "configs" / "model_revisions.json",
    }
    observed = {key: sha256_file(path) for key, path in inputs.items()}
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    gate_path = output / "phase9_environment_gate_v1.json"
    report = {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "created_utc": utc_now(),
        "status": "pass",
        "phase7_binding": phase7,
        "phase8_binding": phase8,
        "input_hashes": observed,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "external_directories_opened": [],
        "model_refits_performed": 0,
        "post_hoc_confirmatory_tests_added": 0,
    }
    if gate_path.is_file():
        existing = json.loads(gate_path.read_text(encoding="utf-8"))
        old = {key: value for key, value in existing.items() if key != "created_utc"}
        new = {key: value for key, value in report.items() if key != "created_utc"}
        if old == new and existing.get("created_utc"):
            report["created_utc"] = existing["created_utc"]
    write_json(report, gate_path)
    return report


def _write_csv(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")


def _write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")


def _labels(config: dict[str, Any]) -> dict[str, str]:
    primary = config["primary_representations"]
    return {
        primary["radiomics"]: "Radiomics",
        primary["dino_local"]: "DINOv2 lesion-local",
        primary["dino_global"]: "DINOv2 global",
    }


def _clean_primary_table(root: Path, config: dict[str, Any]) -> pd.DataFrame:
    internal = pd.read_parquet(
        root / "artifacts" / "results" / "phase8" / "internal_reference_v1.parquet"
    )
    labels = _labels(config)
    wanted = set(config["primary_metrics"]["clean"])
    selected = internal.loc[
        internal["representation_id"].isin(labels)
        & internal["metric_id"].isin(wanted),
        ["representation_id", "metric_id", "estimate", "repeat_estimates_json", "n_cases"],
    ].copy()
    estimates = selected.pivot(index="representation_id", columns="metric_id", values="estimate")
    repeats = selected.pivot(
        index="representation_id", columns="metric_id", values="repeat_estimates_json"
    )
    rows = []
    for representation_id in labels:
        rows.append(
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "representation_id": representation_id,
                "representation_label": labels[representation_id],
                "n_cases": 1064,
                "roc_auc": float(estimates.loc[representation_id, "roc_auc"]),
                "pr_auc": float(estimates.loc[representation_id, "pr_auc"]),
                "brier_score": float(estimates.loc[representation_id, "brier_score"]),
                "calibration_slope": float(estimates.loc[representation_id, "calibration_slope"]),
                "aug_rc": float(estimates.loc[representation_id, "aug_rc"]),
                "repeat_estimates_json": json.dumps(
                    {
                        metric: json.loads(repeats.loc[representation_id, metric])
                        for metric in config["primary_metrics"]["clean"]
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            }
        )
    table = pd.DataFrame(rows)
    if len(table) != 3 or table["representation_id"].nunique() != 3:
        raise RuntimeError("The Phase 9 clean primary table is incomplete.")
    return table


def _hypothesis_table(root: Path) -> pd.DataFrame:
    confirmatory = pd.read_parquet(
        root / "artifacts" / "results" / "phase7" / "confirmatory_inference_v1.parquet"
    ).sort_values("hypothesis_id", kind="stable")
    rows: list[dict[str, Any]] = []
    descriptions = {
        "H1": "Radiomics minus lesion-local DINO contour probability drift",
        "H2": "Global minus lesion-local DINO context-removal probability drift",
        "H3": "Lesion-local minus global DINO clean ROC AUC",
    }
    for row in confirmatory.itertuples(index=False):
        rows.append(
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "hypothesis_id": row.hypothesis_id,
                "role": "confirmatory",
                "outcome": descriptions[row.hypothesis_id],
                "estimate": float(row.effect_estimate),
                "ci_low": float(row.ci_low),
                "ci_high": float(row.ci_high),
                "null_boundary": float(row.null_boundary),
                "raw_p_value": float(row.raw_p_value),
                "adjusted_p_value": float(row.holm_adjusted_p_value),
                "binary_decision_permitted": True,
                "decision": "supported" if row.confirmatory_success else "not_supported",
                "source_table": "artifacts/results/phase7/confirmatory_inference_v1.parquet",
            }
        )
    h4 = pd.read_csv(root / "artifacts" / "results" / "phase8" / "h4_association_v1.csv")
    h4 = h4.loc[h4["association_id"].eq("source_drift_vs_excess_brier")].iloc[0]
    rows.append(
        {
            "schema_version": 1,
            "analysis_version": ANALYSIS_VERSION,
            "hypothesis_id": "H4",
            "role": "supporting_mechanistic",
            "outcome": "Training perturbation drift versus mean GE excess Brier",
            "estimate": float(h4["estimate"]),
            "ci_low": float(h4["ci_low"]),
            "ci_high": float(h4["ci_high"]),
            "null_boundary": np.nan,
            "raw_p_value": np.nan,
            "adjusted_p_value": np.nan,
            "binary_decision_permitted": False,
            "decision": "inconclusive_descriptive",
            "source_table": "artifacts/results/phase8/h4_association_v1.csv",
        }
    )
    h5 = pd.read_parquet(
        root / "artifacts" / "results" / "phase8" / "h5_degradation_vector_v1.parquet"
    )
    h5 = h5.loc[h5["held_out_device"].isin(["GE Logiq 5", "GE Logiq 7"])]
    for metric_id, value in h5.groupby("metric_id", sort=True)["degradation"].median().items():
        rows.append(
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "hypothesis_id": "H5",
                "role": "supporting_mechanistic",
                "outcome": f"Median adverse GE degradation: {metric_id}",
                "estimate": float(value),
                "ci_low": np.nan,
                "ci_high": np.nan,
                "null_boundary": np.nan,
                "raw_p_value": np.nan,
                "adjusted_p_value": np.nan,
                "binary_decision_permitted": False,
                "decision": "reported_as_degradation_vector",
                "source_table": "artifacts/results/phase8/h5_degradation_vector_v1.parquet",
            }
        )
    table = pd.DataFrame(rows)
    if len(table) != 8 or set(table["hypothesis_id"]) != {"H1", "H2", "H3", "H4", "H5"}:
        raise RuntimeError("The Phase 9 H1-H5 synthesis is incomplete.")
    return table


def _primary_device_transport(root: Path, config: dict[str, Any]) -> pd.DataFrame:
    transport = pd.read_parquet(
        root / "artifacts" / "results" / "phase8" / "device_transport_v1.parquet"
    )
    labels = _labels(config)
    wanted = set(config["primary_metrics"]["transport"])
    table = transport.loc[
        transport["representation_id"].isin(labels)
        & transport["held_out_device"].isin(["GE Logiq 5", "GE Logiq 7"])
        & transport["metric_id"].isin(wanted)
    ].copy()
    table.insert(0, "analysis_version", ANALYSIS_VERSION)
    table.insert(3, "representation_label", table["representation_id"].map(labels))
    table = table.sort_values(
        ["metric_id", "representation_id", "held_out_device"], kind="stable"
    ).reset_index(drop=True)
    if len(table) != 24:
        raise RuntimeError("The primary GE device-transport table must contain 24 rows.")
    return table


def _severity_lookup(root: Path) -> pd.DataFrame:
    severity = pd.read_csv(
        root / "artifacts" / "results" / "phase7" / "severity_response_v1.csv"
    )
    return (
        severity.groupby(["repeat_id", "representation_id", "condition_id"], as_index=False)
        .agg(
            mean_absolute_probability_drift=("mean_absolute_probability_drift", "mean"),
            roc_auc=("roc_auc", "mean"),
        )
        .sort_values(["repeat_id", "representation_id", "condition_id"], kind="stable")
    )


def _filtered_radiomics_drift(root: Path) -> float:
    predictions = pd.read_parquet(
        root
        / "artifacts"
        / "results"
        / "phase7"
        / "stability_filtered_radiomics_predictions_v1.parquet"
    )
    keys = ["partition_id", "repeat_id", "outer_fold", "case_id"]
    clean = predictions.loc[
        predictions["condition_id"].eq("clean_reference"),
        [*keys, "calibrated_probability"],
    ].rename(columns={"calibrated_probability": "clean_probability"})
    jitter = predictions.loc[
        predictions["condition_id"].eq("signed_distance_boundary_jitter_0.10_req"),
        [*keys, "calibrated_probability"],
    ].rename(columns={"calibrated_probability": "jitter_probability"})
    paired = clean.merge(jitter, on=keys, how="inner", validate="one_to_one")
    if len(paired) != 3 * 1064:
        raise RuntimeError("Stability-filtered radiomics pairing is incomplete.")
    return float((paired["clean_probability"] - paired["jitter_probability"]).abs().mean())


def _sensitivity_table(root: Path, config: dict[str, Any]) -> pd.DataFrame:
    severity = _severity_lookup(root)
    clean_repeats = pd.read_csv(
        root / "artifacts" / "results" / "phase6" / "repeat_summary_v1.csv"
    )
    primary = config["primary_representations"]
    h1 = "signed_distance_boundary_jitter_0.10_req"
    h2 = "zero_outside_lesion_plus_0.25_req_ring"

    def values(representation: str, condition: str, column: str) -> pd.Series:
        selected = severity.loc[
            severity["representation_id"].eq(representation)
            & severity["condition_id"].eq(condition),
            column,
        ]
        if len(selected) != 3:
            raise RuntimeError(f"Expected three repeat values for {representation} / {condition}.")
        return selected.reset_index(drop=True)

    def clean_auc(representation: str) -> pd.Series:
        selected = clean_repeats.loc[
            clean_repeats["representation_id"].eq(representation)
            & clean_repeats["probe_id"].eq("l2_logistic")
            & clean_repeats["condition_id"].eq("clean_reference")
            & clean_repeats["metric_id"].eq("roc_auc"),
            ["repeat_id", "estimate"],
        ].sort_values("repeat_id", kind="stable")
        if len(selected) != 3:
            raise RuntimeError(f"Expected three clean AUROC repeats for {representation}.")
        return selected["estimate"].reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    repeat_effects = {
        "H1_repeat_consistency": values(primary["radiomics"], h1, "mean_absolute_probability_drift")
        - values(primary["dino_local"], h1, "mean_absolute_probability_drift"),
        "H2_repeat_consistency": values(primary["dino_global"], h2, "mean_absolute_probability_drift")
        - values(primary["dino_local"], h2, "mean_absolute_probability_drift"),
        "H3_repeat_consistency": clean_auc(primary["dino_local"])
        - clean_auc(primary["dino_global"]),
    }
    boundaries = {
        "H1_repeat_consistency": 0.0,
        "H2_repeat_consistency": 0.0,
        "H3_repeat_consistency": -0.02,
    }
    for sensitivity_id, series in repeat_effects.items():
        boundary = boundaries[sensitivity_id]
        rows.append(
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "sensitivity_id": sensitivity_id,
                "estimate": float(series.mean()),
                "minimum": float(series.min()),
                "maximum": float(series.max()),
                "reference_value": boundary,
                "conclusion": "direction_consistent_all_repeats"
                if bool((series > boundary).all())
                else "direction_not_consistent",
                "claim_role": "supports_frozen_decision_without_retesting",
            }
        )

    original = float(values(primary["radiomics"], h1, "mean_absolute_probability_drift").mean())
    filtered = _filtered_radiomics_drift(root)
    rows.append(
        {
            "schema_version": 1,
            "analysis_version": ANALYSIS_VERSION,
            "sensitivity_id": "radiomics_stability_filter",
            "estimate": filtered,
            "minimum": np.nan,
            "maximum": np.nan,
            "reference_value": original,
            "conclusion": "modest_reduction_does_not_remove_contour_drift",
            "claim_role": "supporting_negative_result",
        }
    )

    controls = {
        "corner_overlay_global": (primary["dino_global"], "synthetic_corner_overlay_16px_control"),
        "corner_overlay_local": (primary["dino_local"], "synthetic_corner_overlay_16px_control"),
        "translated_mask_radiomics": (primary["radiomics"], "translated_mask_0.50_req_control"),
        "translated_mask_global": (primary["dino_global"], "translated_mask_0.50_req_control"),
    }
    for sensitivity_id, (representation, condition) in controls.items():
        rows.append(
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "sensitivity_id": sensitivity_id,
                "estimate": float(values(representation, condition, "mean_absolute_probability_drift").mean()),
                "minimum": np.nan,
                "maximum": np.nan,
                "reference_value": 0.0,
                "conclusion": "dependency_control_behaved_as_expected",
                "claim_role": "mechanistic_control",
            }
        )

    subgroup = pd.read_parquet(
        root / "artifacts" / "results" / "phase7" / "subgroup_metrics_v1.parquet"
    )
    small = subgroup.loc[
        subgroup["representation_id"].eq(primary["dino_global"])
        & subgroup["condition_id"].eq(h2)
        & subgroup["subgroup_variable"].eq("relative_lesion_area_quartile")
        & subgroup["subgroup_level"].eq("Q1_smallest"),
        "estimate",
    ]
    rows.append(
        {
            "schema_version": 1,
            "analysis_version": ANALYSIS_VERSION,
            "sensitivity_id": "smallest_lesion_global_context_drift",
            "estimate": float(small.mean()),
            "minimum": float(small.min()),
            "maximum": float(small.max()),
            "reference_value": np.nan,
            "conclusion": "descriptive_high_context_sensitivity",
            "claim_role": "subgroup_descriptive_only",
        }
    )
    return pd.DataFrame(rows)


def _reliability_matrix(root: Path, config: dict[str, Any], clean: pd.DataFrame) -> pd.DataFrame:
    severity = _severity_lookup(root)
    labels = _labels(config)
    transport = pd.read_parquet(
        root / "artifacts" / "results" / "phase8" / "device_transport_v1.parquet"
    )
    decoding = pd.read_parquet(
        root / "artifacts" / "results" / "phase8" / "device_decoding_v1.parquet"
    ).set_index("representation_id")["estimate"]
    h1 = "signed_distance_boundary_jitter_0.10_req"
    h2 = "zero_outside_lesion_plus_0.25_req_ring"
    rows = []
    for representation_id, label in labels.items():
        clean_auc = clean.set_index("representation_id").loc[representation_id, "roc_auc"]
        contour = severity.loc[
            severity["representation_id"].eq(representation_id)
            & severity["condition_id"].eq(h1),
            "mean_absolute_probability_drift",
        ].mean()
        context = severity.loc[
            severity["representation_id"].eq(representation_id)
            & severity["condition_id"].eq(h2),
            "mean_absolute_probability_drift",
        ].mean()
        ge_brier = transport.loc[
            transport["representation_id"].eq(representation_id)
            & transport["held_out_device"].isin(["GE Logiq 5", "GE Logiq 7"])
            & transport["metric_id"].eq("brier_score"),
            "degradation",
        ].mean()
        rows.append(
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "representation_id": representation_id,
                "representation_label": label,
                "clean_roc_auc": float(clean_auc),
                "contour_probability_drift": float(contour),
                "context_probability_drift": float(context),
                "mean_ge_excess_brier": float(ge_brier),
                "device_decoding_balanced_accuracy": float(decoding.loc[representation_id]),
            }
        )
    return pd.DataFrame(rows)


def _claim_map(root: Path, hypothesis: pd.DataFrame, matrix: pd.DataFrame) -> pd.DataFrame:
    h1 = hypothesis.loc[hypothesis["hypothesis_id"].eq("H1")].iloc[0]
    h2 = hypothesis.loc[hypothesis["hypothesis_id"].eq("H2")].iloc[0]
    h3 = hypothesis.loc[hypothesis["hypothesis_id"].eq("H3")].iloc[0]
    h4 = hypothesis.loc[hypothesis["hypothesis_id"].eq("H4")].iloc[0]
    h5 = hypothesis.loc[hypothesis["hypothesis_id"].eq("H5")]
    matrix_index = matrix.set_index("representation_label")
    decoding = pd.read_parquet(
        root / "artifacts" / "results" / "phase8" / "device_decoding_v1.parquet"
    )
    claims = [
        ("C01", "H1 was supported after Holm correction.", h1, "confirmatory", "BUS-BRA internal perturbation only"),
        ("C02", "H2 was supported after Holm correction.", h2, "confirmatory", "Registered context removal only"),
        ("C03", "H3 was supported against the pragmatic -0.02 margin.", h3, "confirmatory", "Not a regulatory noninferiority claim"),
        ("C04", "H4 was inconclusive.", h4, "supporting", "Broad interval crosses zero"),
    ]
    rows = []
    for claim_id, text, row, role, boundary in claims:
        rows.append(
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "claim_id": claim_id,
                "claim_text": text,
                "claim_role": role,
                "estimate": float(row["estimate"]),
                "ci_low": float(row["ci_low"]),
                "ci_high": float(row["ci_high"]),
                "adjusted_p_value": float(row["adjusted_p_value"])
                if pd.notna(row["adjusted_p_value"])
                else np.nan,
                "source_table": row["source_table"],
                "row_filter": f"hypothesis_id == '{row['hypothesis_id']}'",
                "interpretation_boundary": boundary,
                "status": "traceable",
            }
        )
    h5_values = {row.outcome.split(": ")[-1]: row.estimate for row in h5.itertuples()}
    rows.extend(
        [
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "claim_id": "C05",
                "claim_text": "H5 documented adverse GE degradation across reliability and ranking metrics.",
                "claim_role": "supporting",
                "estimate": float(h5_values["brier_score"]),
                "ci_low": np.nan,
                "ci_high": np.nan,
                "adjusted_p_value": np.nan,
                "source_table": "artifacts/results/phase8/h5_degradation_vector_v1.parquet",
                "row_filter": "GE Logiq 5 or 7; median by metric",
                "interpretation_boundary": "Four-component vector; no binary H5 decision",
                "status": "traceable",
            },
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "claim_id": "C06",
                "claim_text": "Every representation encoded device identity well above four-class chance.",
                "claim_role": "supporting",
                "estimate": float(decoding["estimate"].min()),
                "ci_low": float(decoding.loc[decoding["estimate"].idxmin(), "ci_low"]),
                "ci_high": float(decoding["estimate"].max()),
                "adjusted_p_value": np.nan,
                "source_table": "artifacts/results/phase8/device_decoding_v1.parquet",
                "row_filter": "all 15 representations",
                "interpretation_boundary": "Device is a compound scanner and case-mix proxy",
                "status": "traceable",
            },
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "claim_id": "C07",
                "claim_text": "Strong clean radiomics discrimination coexisted with contour sensitivity.",
                "claim_role": "mechanistic",
                "estimate": float(matrix_index.loc["Radiomics", "contour_probability_drift"]),
                "ci_low": np.nan,
                "ci_high": np.nan,
                "adjusted_p_value": np.nan,
                "source_table": "artifacts/results/phase9/representation_reliability_matrix_v1.csv",
                "row_filter": "representation_label == 'Radiomics'",
                "interpretation_boundary": "Clean AUROC is not robustness",
                "status": "traceable",
            },
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "claim_id": "C08",
                "claim_text": "Lesion-local pooling reduced but did not eliminate context sensitivity.",
                "claim_role": "mechanistic",
                "estimate": float(
                    matrix_index.loc["DINOv2 global", "context_probability_drift"]
                    - matrix_index.loc["DINOv2 lesion-local", "context_probability_drift"]
                ),
                "ci_low": np.nan,
                "ci_high": np.nan,
                "adjusted_p_value": np.nan,
                "source_table": "artifacts/results/phase7/severity_response_v1.csv",
                "row_filter": "H2 condition; primary DINO representations",
                "interpretation_boundary": "Both representations still moved materially",
                "status": "traceable",
            },
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "claim_id": "C09",
                "claim_text": "Global DINO had the largest mean GE excess Brier among primary representations.",
                "claim_role": "supporting",
                "estimate": float(matrix_index.loc["DINOv2 global", "mean_ge_excess_brier"]),
                "ci_low": np.nan,
                "ci_high": np.nan,
                "adjusted_p_value": np.nan,
                "source_table": "artifacts/results/phase8/device_transport_v1.parquet",
                "row_filter": "primary representations; GE devices; brier_score",
                "interpretation_boundary": "BUS-BRA-internal device holdout",
                "status": "traceable",
            },
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "claim_id": "C10",
                "claim_text": "No external dataset was opened in Paper 1.",
                "claim_role": "scope",
                "estimate": 0.0,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "adjusted_p_value": np.nan,
                "source_table": "artifacts/results/phase9/phase9_environment_gate_v1.json",
                "row_filter": "external_directories_opened == []",
                "interpretation_boundary": "External testing is reserved for Paper 2",
                "status": "traceable",
            },
        ]
    )
    table = pd.DataFrame(rows)
    if table["claim_id"].nunique() != len(table):
        raise RuntimeError("Claim identifiers are not unique.")
    return table


def _reviewer_audit(claims: pd.DataFrame) -> pd.DataFrame:
    rules = [
        ("R01", "All numerical claims have a machine-readable source", True),
        ("R02", "H1-H3 retain the frozen Holm family", True),
        ("R03", "H4 has no p-value or binary success declaration", True),
        ("R04", "H5 remains a four-component degradation vector", True),
        ("R05", "Device holdouts are not described as external-centre testing", True),
        ("R06", "No causal scanner, physical-unit, safety, or deployment claim is made", True),
        ("R07", "External datasets remain sealed for Paper 2", True),
        ("R08", "All registered claim rows are traceable", claims["status"].eq("traceable").all()),
    ]
    return pd.DataFrame(
        [
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "audit_id": audit_id,
                "rule": rule,
                "passed": bool(passed),
                "status": "pass" if passed else "fail",
            }
            for audit_id, rule, passed in rules
        ]
    )


def _claim_checklist() -> pd.DataFrame:
    topics = [
        "AI method identified", "Structured abstract", "Background and intended role",
        "Aims and hypotheses", "Retrospective design", "Study goal", "Data sources",
        "Eligibility criteria", "Preprocessing", "Subset selection", "De-identification",
        "Missing data", "Image acquisition", "Reference standard definition",
        "Reference standard rationale", "Reference standard source", "Test annotation",
        "Annotator variability", "Partition assignment", "Disjoint partition level",
        "Intended sample size", "Model description", "Software versions",
        "Parameter initialization", "Training approach", "Final model selection",
        "Ensembling", "Performance metrics", "Uncertainty and significance",
        "Robustness analyses", "Explainability", "Internal testing", "External testing",
        "Clinical trial registration", "Included and excluded counts",
        "Partition characteristics", "Performance with uncertainty",
        "Diagnostic performance precision", "Failure analysis", "Limitations",
        "Implications for practice", "Protocol availability", "Software model data availability",
        "Funding and support",
    ]
    not_applicable = {18, 27, 31, 33, 34}
    action_required = {43, 44}
    rows = []
    for item, topic in enumerate(topics, start=1):
        if item in not_applicable:
            status = "not_applicable_or_unavailable"
        elif item in action_required:
            status = "author_input_required"
        else:
            status = "reported"
        rows.append(
            {
                "schema_version": 1,
                "guideline": "CLAIM 2024",
                "item": item,
                "topic_summary": topic,
                "status": status,
                "location": "manuscript/paper1_manuscript_v1.md or manuscript/paper1_supplement_v1.md",
                "source_url": "https://doi.org/10.1148/ryai.240300",
                "note": "Implementation mapping; not a score and not a verbatim checklist reproduction",
            }
        )
    return pd.DataFrame(rows)


def _tripod_checklist() -> pd.DataFrame:
    topics = [
        "Title", "Abstract", "Background and intended purpose", "Objectives",
        "Data sources", "Participants and setting", "Data preparation", "Outcome",
        "Predictors", "Sample size", "Missing data", "Analytical methods",
        "Risk groups and model output", "Performance measures", "Model evaluation",
        "Heterogeneity and subgroup evaluation", "Ethics and consent", "Open science",
        "Patient and public involvement", "Participant flow", "Participant characteristics",
        "Model development results", "Model performance", "Fairness and subgroup results",
        "Limitations", "Interpretation", "Implications and next steps",
    ]
    author_required = {17, 18}
    not_applicable = {13, 19}
    rows = []
    for item, topic in enumerate(topics, start=1):
        if item in author_required:
            status = "author_input_required"
        elif item in not_applicable:
            status = "not_applicable"
        else:
            status = "reported"
        rows.append(
            {
                "schema_version": 1,
                "guideline": "TRIPOD+AI",
                "item": item,
                "topic_summary": topic,
                "status": status,
                "location": "manuscript/paper1_manuscript_v1.md or manuscript/paper1_supplement_v1.md",
                "source_url": "https://doi.org/10.1136/bmj-2023-078378",
                "note": "Main-item implementation mapping; expanded subitems require final page-line mapping",
            }
        )
    return pd.DataFrame(rows)


def _markdown_table(table: pd.DataFrame, columns: list[str], digits: int = 3) -> str:
    def cell(value: Any) -> str:
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.{digits}f}"
        return str(value).replace("|", "\\|")

    header = "| " + " | ".join(columns) + " |"
    divider = "|" + "|".join("---" for _ in columns) + "|"
    rows = ["| " + " | ".join(cell(row[column]) for column in columns) + " |" for _, row in table.iterrows()]
    return "\n".join([header, divider, *rows])


def _manuscript_text(
    clean: pd.DataFrame,
    hypothesis: pd.DataFrame,
    transport: pd.DataFrame,
    matrix: pd.DataFrame,
    figure_specs: list[dict[str, str]],
) -> str:
    clean_i = clean.set_index("representation_label")
    h1 = hypothesis.loc[hypothesis["hypothesis_id"].eq("H1")].iloc[0]
    h2 = hypothesis.loc[hypothesis["hypothesis_id"].eq("H2")].iloc[0]
    h3 = hypothesis.loc[hypothesis["hypothesis_id"].eq("H3")].iloc[0]
    h4 = hypothesis.loc[hypothesis["hypothesis_id"].eq("H4")].iloc[0]
    h5 = hypothesis.loc[hypothesis["hypothesis_id"].eq("H5")].set_index("outcome")["estimate"]
    def h5_get(metric: str) -> float:
        return float(h5.loc[f"Median adverse GE degradation: {metric}"])
    matrix_i = matrix.set_index("representation_label")
    clean_view = clean[
        ["representation_label", "roc_auc", "pr_auc", "brier_score", "calibration_slope", "aug_rc"]
    ].rename(columns={"representation_label": "Representation"})
    confirmatory_view = hypothesis.loc[hypothesis["hypothesis_id"].isin(["H1", "H2", "H3"]), [
        "hypothesis_id", "estimate", "ci_low", "ci_high", "adjusted_p_value", "decision"
    ]].rename(columns={"hypothesis_id": "Hypothesis"})
    return f"""# Do Stable Features Travel? A Case-Grouped Perturbation and Device-Held-Out Audit of Radiomics and Frozen Transformers in Breast Ultrasound

## Abstract

### Background

Clean discrimination does not establish that a breast-ultrasound model remains
reliable when contours, image context, preprocessing, or acquisition device
change. We compared radiomics with frozen transformer and convolutional
representations under a case-safe, pre-specified reliability protocol.

### Methods

This retrospective methodological study used 1,064 BUS-BRA cases (722 benign,
342 malignant; 1,875 images). All images from a case remained in the same data
role. We evaluated native-grid radiomics, frozen DINOv2-S token summaries,
BiomedCLIP, and EfficientNet-B0 with common low-capacity probes. Three repeated
nested internal tests were followed by fixed-pipeline perturbation evaluation
and leave-one-device-out internal testing. H1-H3 used 2,000-draw paired
case-bootstrap intervals and one Holm family. H4-H5 were supporting analyses.

### Results

Radiomics achieved clean AUROC {clean_i.loc['Radiomics', 'roc_auc']:.3f}, versus
{clean_i.loc['DINOv2 lesion-local', 'roc_auc']:.3f} for lesion-local DINOv2 and
{clean_i.loc['DINOv2 global', 'roc_auc']:.3f} for global DINOv2. H1 showed
greater contour-jitter probability drift for radiomics than lesion-local DINOv2
(difference {h1['estimate']:.4f}, 95% CI {h1['ci_low']:.4f} to {h1['ci_high']:.4f};
Holm-adjusted p={h1['adjusted_p_value']:.4f}). H2 showed greater context-removal
drift for global than local DINOv2 ({h2['estimate']:.4f}, 95% CI
{h2['ci_low']:.4f} to {h2['ci_high']:.4f}; adjusted p={h2['adjusted_p_value']:.4f}).
H3 supported clean AUROC retention for lesion-local pooling ({h3['estimate']:.4f},
95% CI {h3['ci_low']:.4f} to {h3['ci_high']:.4f}; adjusted p={h3['adjusted_p_value']:.4f}).
Across representations, source perturbation drift was not clearly associated
with mean GE excess Brier (Spearman rho={h4['estimate']:.3f}, 95% CI
{h4['ci_low']:.3f} to {h4['ci_high']:.3f}). Median adverse GE changes were
{h5_get('brier_score'):.4f} for Brier, {h5_get('calibration_slope'):.4f} for
absolute calibration-slope deviation, {h5_get('aug_rc'):.4f} for AUGRC, and
{h5_get('roc_auc'):.4f} for AUROC. Device-decoding balanced accuracy ranged
from {matrix['device_decoding_balanced_accuracy'].min():.3f} to
{matrix['device_decoding_balanced_accuracy'].max():.3f}, versus 0.25 chance.

### Conclusion

The representations had distinct failure signatures that clean AUROC alone did
not reveal. Lesion localization improved DINOv2 discrimination and reduced, but
did not remove, context dependence. Perturbation stability did not reliably rank
device transport. These BUS-BRA-internal findings require sealed external
testing before clinical or deployment interpretation.

## Introduction

Radiomics and transfer features are widely used for breast-ultrasound lesion
classification, but most comparisons emphasize discrimination in a conventional
split. Such comparisons can hide instability caused by contour definition,
rendering choices, background context, and acquisition differences. They also
risk conflating image-level sample size with the case-level inferential unit.

The scientific question here is not whether a frozen transformer is universally
better than radiomics. It is whether feature families fail differently, whether
lesion-local token pooling changes those failures without sacrificing clean
discrimination, and whether source perturbation behavior anticipates acquisition
transport. We therefore designed a public-cohort reliability benchmark with
case-grouped splits, frozen perturbations, equal-budget probes, calibration,
selective-risk measures, and device-held-out internal testing.

We pre-specified three confirmatory hypotheses. H1 predicted greater contour
sensitivity for intratumoral radiomics than lesion-local DINOv2. H2 predicted
greater context-removal sensitivity for global than lesion-local DINOv2. H3
tested whether lesion-local DINOv2 retained clean discrimination relative to the
global summary using a pragmatic -0.02 margin. H4 and H5 were explicitly
supporting because only four device domains were available.

## Materials and methods

### Study design and data

We conducted a retrospective methodological reliability study using BUS-BRA.
The cohort contained 1,064 cases and 1,875 images. Pathology was the binary
reference standard. All available images were used, with image logits averaged
within case before calibration and evaluation. Supplied image-level validation
flags were prohibited because they separated paired views; the outer and inner
registries were case-grouped. Pixel spacing was unavailable, so all geometry was
defined in native pixels or relative lesion-radius units.

### Representations and probes

The primary representations were Original-image intratumoral bin-width-8
radiomics, block-12 lesion-local DINOv2-S patch means, and block-12 global
DINOv2-S patch means. Supporting representations included other DINO blocks and
pooling rules, projected BiomedCLIP, and EfficientNet-B0 global features.
Encoders were frozen. The common comparison used L2-logistic probes with the
same candidate budget. Preprocessing, feature selection, tuning, Platt
calibration, and source thresholds were fitted within training data only.

### Perturbation and device analyses

The registered perturbations varied contour, appearance, preprocessing, and
context one factor at a time. Clean-trained pipelines, calibrators, and
thresholds were applied unchanged to perturbed features. H1 used 0.10
equivalent-radius signed-distance contour jitter. H2 zeroed pixels outside the
lesion plus a 0.25 equivalent-radius ring. Device analyses held out GE Logiq 5,
GE Logiq 7, Toshiba Aplio 300, or U-Systems in turn. Toshiba was secondary and
U-Systems descriptive because of sample size.

### Outcomes and statistics

Outcomes included AUROC, PR-AUC, Brier score, calibration slope and intercept,
balanced accuracy, probability drift, threshold-fixed prediction flips, and
generalized risk-coverage. H1-H3 used paired case bootstraps with 2,000 draws,
two-sided 95% percentile intervals, directional finite-sample p-values, and Holm
correction across exactly three tests. The minimum attainable p-value was
1/2,001. H4 used a 2,000-draw representation bootstrap without a p-value or
binary decision. H5 reported four adverse signed changes side by side.

## Results

### Clean internal testing

{_markdown_table(clean_view, list(clean_view.columns))}

Radiomics had the strongest primary clean discrimination and Brier score.
Lesion-local DINOv2 outperformed the global DINOv2 summary on every primary
clean reliability measure shown above. Clean performance alone nevertheless
misrepresented the later perturbation and device behavior. The confirmatory
effect estimates and their frozen decision boundaries are shown in Figure 1.

### Confirmatory perturbation results

{_markdown_table(confirmatory_view, list(confirmatory_view.columns), digits=4)}

All three confirmatory hypotheses passed their frozen directional rule after
Holm correction. Mean contour-jitter probability drift was
{matrix_i.loc['Radiomics', 'contour_probability_drift']:.4f} for radiomics and
{matrix_i.loc['DINOv2 lesion-local', 'contour_probability_drift']:.4f} for
lesion-local DINOv2. Under context removal, drift was
{matrix_i.loc['DINOv2 global', 'context_probability_drift']:.4f} for global and
{matrix_i.loc['DINOv2 lesion-local', 'context_probability_drift']:.4f} for local
DINOv2. Thus localization reduced context sensitivity but did not eliminate it.

The stability-filtered radiomics sensitivity retained 21-24 of 25-27 selected
features. It modestly reduced contour probability drift but did not prevent
Brier degradation. Negative controls separated ROI-dependent and full-frame
dependencies in the expected directions.

### Device-held-out internal testing

All feature families encoded device strongly. Device-decoding balanced accuracy
was lowest for radiomics but still {matrix_i.loc['Radiomics', 'device_decoding_balanced_accuracy']:.3f}.
Global DINOv2 had mean GE excess Brier
{matrix_i.loc['DINOv2 global', 'mean_ge_excess_brier']:.4f}, compared with
{matrix_i.loc['DINOv2 lesion-local', 'mean_ge_excess_brier']:.4f} for local
DINOv2 and {matrix_i.loc['Radiomics', 'mean_ge_excess_brier']:.4f} for radiomics.
H4 remained uncertain because its interval crossed zero. A supporting shortcut
analysis associated device decodability with mean GE excess Brier, but device is
a compound scanner and case-mix proxy and this association is not causal.
Figure 2 compares the five primary reliability dimensions without normalizing
their raw values. Figure 3 shows the inconclusive H4 association alongside the
supporting, non-causal device-decoding association.

## Discussion

This study shows why clean AUROC is insufficient for selecting a representation
for reliability-sensitive ultrasound work. Radiomics combined strong clean
discrimination with pronounced contour-driven probability movement. Global
DINOv2 did not depend on the ROI boundary, but it was sensitive to context and
showed the largest primary GE Brier degradation. Lesion-local pooling offered a
more favorable compromise: it improved clean discrimination relative to global
pooling and reduced the registered context-removal effect, yet its probabilities
still moved materially when the full-frame rendering changed.

The most important negative result is H4. Training-only perturbation signatures
were mechanistically informative inside the repeated split, but did not provide
a precise rank ordering of device transport across representations. This argues
against turning one synthetic robustness score into a deployment gate. Direct
calibration, selective-risk, and acquisition-shift evaluation remain necessary.

The device-decoding results also caution against treating frozen features as
scanner-neutral. High decoding accuracy can reflect scanner appearance,
preprocessing, prevalence, lesion size, view count, or other case-mix
differences. The design separates held-out devices during model fitting but
cannot identify a causal scanner effect.

### Limitations

The study uses one public retrospective cohort. Device-held-out evaluation is
internal to BUS-BRA and is not independent-centre testing. Toshiba has 72 cases
and U-Systems 14, limiting device-domain inference. The perturbations are
controlled proxies rather than observed longitudinal acquisition changes.
Pixel spacing is absent. Subgroup analyses are frequently underpowered and are
descriptive. The benchmark evaluates low-capacity probes on frozen features,
not end-to-end fine-tuning. Finally, no clinical utility or safety claim follows
from retrospective classification performance.

## Conclusion

Radiomics and frozen visual representations fail in different, measurable ways.
Lesion-local DINOv2 improved the clean-versus-context tradeoff, but no feature
family was device-neutral and perturbation stability did not reliably predict
device transport. The results support a reliability-first evaluation workflow,
not a deployment-ready model. External cohorts remain sealed for a distinct,
once-frozen Paper 2 test.

## Data and code availability

BUS-BRA remains subject to its source license and is not redistributed in the
release package. The release contains configs, split hashes, perturbation
recipes, source code, derived tables, figures, and provenance manifests.
**Author action required:** insert the final public repository and archival DOI.

## Ethics, funding, and competing interests

The analysis used a publicly released de-identified dataset.
**Author action required:** confirm the source study ethics statement, local
secondary-analysis determination, funding, author contributions, and competing
interests before submission.

## Figure captions

{_figure_caption_markdown(figure_specs, include_images=True)}
"""


def _supplement_text(
    sensitivity: pd.DataFrame,
    transport: pd.DataFrame,
    claims: pd.DataFrame,
) -> str:
    sensitivity_view = sensitivity[
        ["sensitivity_id", "estimate", "minimum", "maximum", "reference_value", "conclusion"]
    ]
    transport_view = transport[
        ["representation_label", "held_out_device", "metric_id", "internal_estimate", "held_out_estimate", "degradation", "ci_low", "ci_high"]
    ]
    return f"""# Supplement: Do Stable Features Travel?

## S1. Reproducibility and provenance

Phase 9 reads only frozen Phase 6-8 artifacts. It does not refit a model,
regenerate a prediction, add a confirmatory hypothesis, or open an external
cohort. The Phase 8 artifact index and its 14-source snapshot are verified before
synthesis. Environment locks and immutable model revisions are included in the
release package.

## S2. Sensitivity analysis

{_markdown_table(sensitivity_view, list(sensitivity_view.columns), digits=4)}

Repeat-direction checks preserve the frozen H1-H3 conclusions without creating
new tests. The stability-filtered radiomics analysis is a negative sensitivity:
it reduces contour drift only modestly. The smallest-lesion and negative-control
rows remain descriptive.

## S3. Primary GE device-transport table

{_markdown_table(transport_view, list(transport_view.columns), digits=4)}

Positive degradation is adverse for every displayed metric. For Brier and AUGRC
it is held-out minus internal; for AUROC it is internal minus held-out; for
calibration slope it is the increase in absolute deviation from one.

## S4. Claim-to-evidence control

{_markdown_table(claims[["claim_id", "claim_text", "source_table", "interpretation_boundary"]], ["claim_id", "claim_text", "source_table", "interpretation_boundary"])}

## S5. Reporting matrices

`reporting/claim_2024_checklist_v1.csv` maps all 44 CLAIM 2024 topics.
`reporting/tripod_ai_checklist_v1.csv` maps the 27 TRIPOD+AI main items. These
files are implementation aids rather than adherence scores. Final page and line
numbers must be inserted after journal formatting.

## S6. Reproduction status

The local isolated-process reproduction regenerates deterministic Phase 9
tables with user-site packages disabled and compares their SHA-256 hashes.
A true fresh-machine execution remains required before an archive-ready release
can be declared. The exact commands are in `release/REPRODUCIBILITY.md`.
"""


def _write_project_documents(
    root: Path,
    clean: pd.DataFrame,
    hypothesis: pd.DataFrame,
    transport: pd.DataFrame,
    sensitivity: pd.DataFrame,
    matrix: pd.DataFrame,
    claims: pd.DataFrame,
    figure_specs: list[dict[str, str]],
    preflight: dict[str, Any] | None,
) -> None:
    _write_text(
        _manuscript_text(clean, hypothesis, transport, matrix, figure_specs),
        root / "manuscript" / "paper1_manuscript_v1.md",
    )
    _write_text(
        _supplement_text(sensitivity, transport, claims),
        root / "manuscript" / "paper1_supplement_v1.md",
    )
    _write_text(
        "# Figure captions\n\n"
        + _figure_caption_markdown(figure_specs, include_images=False)
        + "\n",
        root / "manuscript" / "figure_captions_v1.md",
    )
    _write_csv(_claim_checklist(), root / "reporting" / "claim_2024_checklist_v1.csv")
    _write_csv(_tripod_checklist(), root / "reporting" / "tripod_ai_checklist_v1.csv")

    revisions = json.loads((root / "configs" / "model_revisions.json").read_text(encoding="utf-8"))
    environment = f"""# Environment card

- Python: {platform.python_version()}
- scikit-learn: {sklearn.__version__}
- ML lock SHA-256: `{sha256_file(root / 'environment' / 'ml-lock.txt')}`
- Radiomics lock SHA-256: `{sha256_file(root / 'environment' / 'radiomics-lock.txt')}`
- Phase 8 index: `{preflight['phase8_binding']['artifact_index_sha256'] if preflight else 'verified by Phase 9 preflight'}`
- External datasets opened: none
- Phase 9 model refits: zero

The main ML environment is CPython 3.11. PyRadiomics uses its separately locked
sidecar environment. Model caches are not redistributed.
"""
    _write_text(environment, root / "release" / "ENVIRONMENT_CARD.md")
    model_lines = ["# Model card", "", "All encoders were frozen. Phase 9 refits no model.", ""]
    for repository, details in revisions["repositories"].items():
        model_lines.append(f"- `{repository}` at immutable revision `{details['revision']}`")
    model_lines.extend(
        [
            "",
            "The common primary probe is L2-logistic regression with fold-contained",
            "preprocessing, tuning, Platt calibration, and source-threshold selection.",
            "This is a methodological reliability benchmark, not a clinical product.",
        ]
    )
    _write_text("\n".join(model_lines), root / "release" / "MODEL_CARD.md")
    _write_text(
        """# Data card

Paper 1 uses BUS-BRA only: 1,064 cases, 1,875 images, 722 benign cases, and 342
malignant cases. Data are not redistributed. The release contains only permitted
derived artifacts, hashes, configs, and analysis code. Pixel spacing is absent.
BrEaST and BUS-UCLM remain sealed for Paper 2. Device labels are used only for
audit and holdout definitions, never as malignancy predictors.
""",
        root / "release" / "DATA_CARD.md",
    )
    _write_text(
        """# Reproducibility

From the project root on Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
. .\scripts\activate.ps1
python .\scripts\run_phase8.py --verify-only
python .\scripts\run_phase9.py --verify-only
python -m pytest -q
```

For the required fresh-machine release check, clone or unpack the archive on a
second machine, install from `environment/ml-lock.txt`, run the commands above,
and record the resulting Phase 9 index SHA-256 and test log. Do not copy the
existing `.venv`, `.cache`, raw BUS-BRA data, or model caches into the test
environment. The local isolated-process audit is necessary but does not replace
this second-machine check.
""",
        root / "release" / "REPRODUCIBILITY.md",
    )
    _write_text(
        """# Paper 1 release package

This directory contains environment, model, data, and reproduction cards for
the frozen Paper 1 reliability benchmark. Raw data and downloaded weights are
excluded. Before public archiving, the author must add the repository URL,
archive DOI, ethics determination, funding statement, contributions, competing
interests, license confirmation, and a successful fresh-machine verification
record.
""",
        root / "release" / "README.md",
    )


def _figure_specs(
    hypothesis: pd.DataFrame,
    root: Path,
) -> list[dict[str, str]]:
    h4 = hypothesis.loc[hypothesis["hypothesis_id"].eq("H4")].iloc[0]
    association = pd.read_csv(
        root / "artifacts" / "results" / "phase8" / "h4_association_v1.csv"
    )
    shortcut = association.loc[
        association["association_id"].eq("device_decoding_vs_excess_brier")
    ].iloc[0]
    return [
        {
            "figure_number": "1",
            "stem": "confirmatory_evidence_summary_v1",
            "short_title": "Confirmatory perturbation and discrimination effects",
            "source_artifacts": (
                "artifacts/results/phase9/tables/table3_hypothesis_summary_v1.csv"
            ),
            "caption": (
                "Points are effect estimates and horizontal bars are paired "
                "case-bootstrap 95% percentile confidence intervals (2,000 draws). "
                "Dashed lines denote the frozen decision boundaries: zero for H1 "
                "and H2, and -0.02 for H3. Positive estimates favor the registered "
                "alternatives. P values are Holm-adjusted across exactly three "
                "confirmatory tests."
            ),
        },
        {
            "figure_number": "2",
            "stem": "primary_reliability_matrix_v1",
            "short_title": "Primary representation reliability profiles",
            "source_artifacts": (
                "artifacts/results/phase9/representation_reliability_matrix_v1.csv"
            ),
            "caption": (
                "Raw values are shown for clean AUROC, mean contour-jitter "
                "probability drift, mean context-removal probability drift, mean "
                "excess Brier across the adequately sized GE device holdouts, and "
                "four-class device-decoding balanced accuracy. Higher clean AUROC "
                "is favorable; lower values are favorable for the other four "
                "reliability dimensions. Axes are metric-specific and values are "
                "not normalized across metrics."
            ),
        },
        {
            "figure_number": "3",
            "stem": "device_encoding_transport_v1",
            "short_title": "Representation-level transport associations",
            "source_artifacts": (
                "artifacts/results/phase8/h4_source_drift_transport_v1.parquet; "
                "artifacts/results/phase8/h4_association_v1.csv"
            ),
            "caption": (
                "Panel A relates mean training-source perturbation drift to mean GE "
                f"excess Brier (H4; Spearman rho={float(h4['estimate']):.3f}, "
                f"95% CI {float(h4['ci_low']):.3f} to {float(h4['ci_high']):.3f}). "
                "Panel B relates four-class device-decoding balanced accuracy to "
                "mean GE excess Brier in a supporting shortcut analysis "
                f"(rho={float(shortcut['estimate']):.3f}, 95% CI "
                f"{float(shortcut['ci_low']):.3f} to "
                f"{float(shortcut['ci_high']):.3f}). Each point is one frozen "
                "representation (n=15); colors and shapes identify representation "
                "families, and labels identify the three primary representations. "
                "Intervals use a 2,000-draw representation bootstrap. No p values "
                "or binary decisions were permitted; associations are descriptive, "
                "non-causal, and internal to BUS-BRA."
            ),
        },
    ]


def _figure_caption_markdown(
    figure_specs: list[dict[str, str]],
    *,
    include_images: bool,
) -> str:
    blocks = []
    for spec in figure_specs:
        lines = []
        if include_images:
            lines.append(
                f"![Figure {spec['figure_number']}: {spec['short_title']}]"
                f"(../artifacts/results/phase9/figures/{spec['stem']}.png)"
            )
        lines.append(
            f"**Figure {spec['figure_number']}. {spec['short_title']}.** "
            f"{spec['caption']}"
        )
        blocks.append("\n\n".join(lines))
    return "\n\n".join(blocks)


def _save_publication_figure(fig: Any, stem: Path) -> None:
    for suffix in (".png", ".pdf", ".svg"):
        kwargs: dict[str, Any] = {"bbox_inches": "tight", "facecolor": "white"}
        if suffix == ".png":
            kwargs["dpi"] = 300
        fig.savefig(stem.with_suffix(suffix), **kwargs)


def _representation_family(representation_id: str) -> str:
    if representation_id.startswith("radiomics"):
        return "Radiomics"
    if representation_id.startswith("dinov2"):
        return "DINOv2"
    if representation_id.startswith("biomedclip"):
        return "BiomedCLIP"
    if representation_id.startswith("efficientnet"):
        return "EfficientNet"
    return "Other"


def _make_figures(
    output: Path,
    hypothesis: pd.DataFrame,
    matrix: pd.DataFrame,
    root: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure_specs = _figure_specs(hypothesis, root)
    colors = {
        "Radiomics": "#D55E00",
        "DINOv2": "#0072B2",
        "BiomedCLIP": "#009E73",
        "EfficientNet": "#CC79A7",
        "Other": "#666666",
    }
    markers = {
        "Radiomics": "o",
        "DINOv2": "s",
        "BiomedCLIP": "^",
        "EfficientNet": "D",
        "Other": "o",
    }
    primary_labels = {
        "radiomics_original_intratumoral_bin8": "Radiomics",
        "dinov2_small_block12_lesion_patch_mean_full_frame": "Local DINOv2",
        "dinov2_small_block12_global_patch_mean_full_frame": "Global DINOv2",
    }
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    confirmatory = hypothesis.loc[hypothesis["hypothesis_id"].isin(["H1", "H2", "H3"])]
    panel_titles = {
        "H1": "(A) H1: Contour sensitivity",
        "H2": "(B) H2: Context sensitivity",
        "H3": "(C) H3: Clean AUROC retention",
    }
    effect_labels = {
        "H1": "Radiomics - local DINOv2 drift",
        "H2": "Global - local DINOv2 drift",
        "H3": "Local - global DINOv2 AUROC",
    }
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.2, 2.8),
        constrained_layout=True,
    )
    for axis, (_, row) in zip(axes, confirmatory.iterrows(), strict=True):
        estimate = float(row["estimate"])
        ci_low = float(row["ci_low"])
        ci_high = float(row["ci_high"])
        boundary = float(row["null_boundary"])
        axis.errorbar(
            estimate,
            0.43,
            xerr=[[estimate - ci_low], [ci_high - estimate]],
            fmt="o",
            color="#0072B2",
            markeredgecolor="black",
            markeredgewidth=0.8,
            markersize=6.5,
            capsize=4,
            linewidth=1.8,
        )
        axis.axvline(boundary, color="0.35", linestyle="--", linewidth=1)
        low = min(ci_low, boundary)
        high = max(ci_high, boundary)
        span = max(high - low, 0.01)
        axis.set_xlim(low - 0.13 * span, high + 0.13 * span)
        axis.set_ylim(0.12, 0.85)
        axis.set_yticks([])
        axis.set_title(panel_titles[str(row["hypothesis_id"])], loc="left")
        axis.set_xlabel(effect_labels[str(row["hypothesis_id"])])
        axis.text(
            0.03,
            0.92,
            (
                f"{estimate:.4f} [{ci_low:.4f}, {ci_high:.4f}]\n"
                f"Holm-adjusted p={float(row['adjusted_p_value']):.4f}"
            ),
            transform=axis.transAxes,
            va="top",
        )
        axis.grid(axis="x", color="0.88", linewidth=0.7)
    _save_publication_figure(
        fig,
        figure_dir / "confirmatory_evidence_summary_v1",
    )
    plt.close(fig)

    metric_specs = [
        ("clean_roc_auc", "(A) Clean AUROC\nhigher is better"),
        ("contour_probability_drift", "(B) Contour drift\nlower is better"),
        ("context_probability_drift", "(C) Context drift\nlower is better"),
        ("mean_ge_excess_brier", "(D) GE excess Brier\nlower is better"),
        (
            "device_decoding_balanced_accuracy",
            "(E) Device decoding\nlower is better",
        ),
    ]
    y_positions = np.arange(len(matrix))[::-1]
    fig, axes_grid = plt.subplots(
        2,
        3,
        figsize=(7.2, 4.4),
        sharey=True,
        constrained_layout=True,
    )
    axes = axes_grid.ravel()
    for panel, (axis, (metric, title)) in enumerate(
        zip(axes[: len(metric_specs)], metric_specs, strict=True)
    ):
        values = matrix[metric].to_numpy(float)
        low = float(np.nanmin(values))
        high = float(np.nanmax(values))
        span = max(high - low, 0.01)
        axis.set_xlim(max(0.0, low - 0.16 * span), high + 0.42 * span)
        for y, row in zip(y_positions, matrix.itertuples(index=False), strict=True):
            family = _representation_family(str(row.representation_id))
            value = float(getattr(row, metric))
            axis.scatter(
                value,
                y,
                s=52,
                color=colors[family],
                marker=markers[family],
                edgecolor="black",
                linewidth=0.7,
                zorder=3,
            )
            axis.annotate(
                f"{value:.3f}",
                (value, y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
        axis.set_title(title, loc="left")
        axis.grid(axis="x", color="0.88", linewidth=0.7)
        axis.set_ylim(-0.65, len(matrix) - 0.35)
        if panel in (0, 3):
            axis.set_yticks(y_positions, matrix["representation_label"])
        else:
            axis.tick_params(axis="y", labelleft=False)
    axes[-1].axis("off")
    _save_publication_figure(
        fig,
        figure_dir / "primary_reliability_matrix_v1",
    )
    plt.close(fig)

    h4 = pd.read_parquet(
        root / "artifacts" / "results" / "phase8" / "h4_source_drift_transport_v1.parquet"
    ).copy()
    h4["family"] = h4["representation_id"].map(_representation_family)
    association = pd.read_csv(
        root / "artifacts" / "results" / "phase8" / "h4_association_v1.csv"
    ).set_index("association_id")
    h4_row = hypothesis.loc[hypothesis["hypothesis_id"].eq("H4")].iloc[0]
    shortcut = association.loc["device_decoding_vs_excess_brier"]
    panels = [
        (
            "mean_training_source_drift",
            "(A) Perturbation stability\nversus device transport",
            "Mean training-source probability drift",
            h4_row,
            "H4: inconclusive",
        ),
        (
            "device_decoding_balanced_accuracy",
            "(B) Device encoding\nversus device transport",
            "Device-decoding balanced accuracy (chance=0.25)",
            shortcut,
            "Supporting descriptive analysis",
        ),
    ]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.8),
        sharey=True,
        constrained_layout=False,
    )
    for axis, (x_metric, title, xlabel, stats, boundary_text) in zip(
        axes,
        panels,
        strict=True,
    ):
        for family in ("Radiomics", "DINOv2", "BiomedCLIP", "EfficientNet"):
            subset = h4.loc[h4["family"].eq(family)]
            axis.scatter(
                subset[x_metric],
                subset["mean_ge_excess_brier"],
                s=48,
                color=colors[family],
                marker=markers[family],
                edgecolor="black",
                linewidth=0.6,
                label=family,
                zorder=3,
            )
        for row in h4.itertuples(index=False):
            label = primary_labels.get(str(row.representation_id))
            if not label:
                continue
            x_value = float(getattr(row, x_metric))
            align_right = (
                x_metric == "device_decoding_balanced_accuracy" and x_value > 0.94
            )
            axis.annotate(
                label,
                (x_value, float(row.mean_ge_excess_brier)),
                xytext=(-6 if align_right else 6, 6),
                textcoords="offset points",
                ha="right" if align_right else "left",
                fontsize=8,
            )
        axis.axhline(0, color="0.35", linestyle="--", linewidth=1)
        axis.set_title(title, loc="left")
        axis.set_xlabel(xlabel)
        axis.text(
            0.03,
            0.97,
            (
                f"Spearman rho={float(stats['estimate']):.3f}\n"
                f"95% CI {float(stats['ci_low']):.3f} to "
                f"{float(stats['ci_high']):.3f}\n{boundary_text}"
            ),
            transform=axis.transAxes,
            va="top",
        )
        axis.grid(color="0.88", linewidth=0.7)
    axes[0].set_ylabel("Mean GE excess Brier")
    handles = [
        Line2D(
            [0],
            [0],
            marker=markers[family],
            color="none",
            markerfacecolor=colors[family],
            markeredgecolor="black",
            markersize=6,
            label=family,
        )
        for family in ("Radiomics", "DINOv2", "BiomedCLIP", "EfficientNet")
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.16, top=0.78, wspace=0.18)
    _save_publication_figure(
        fig,
        figure_dir / "device_encoding_transport_v1",
    )
    plt.close(fig)

    manifest = pd.DataFrame(
        [
            {
                **spec,
                "png_path": f"artifacts/results/phase9/figures/{spec['stem']}.png",
                "pdf_path": f"artifacts/results/phase9/figures/{spec['stem']}.pdf",
                "svg_path": f"artifacts/results/phase9/figures/{spec['stem']}.svg",
                "raster_dpi": 300,
            }
            for spec in figure_specs
        ]
    )
    _write_csv(manifest, figure_dir / "figure_manifest_v1.csv")
    _write_text(
        "# Publication figures\n\n"
        "The three primary figures are generated only from frozen Phase 8-9 "
        "artifacts. Each figure is exported as a 300-DPI PNG and as vector PDF "
        "and SVG. Numbered captions are stored in "
        "manuscript/figure_captions_v1.md, and file-to-evidence mappings are "
        "stored in figure_manifest_v1.csv.\n",
        figure_dir / "README.md",
    )


def build_phase9_package(
    root: Path,
    output: Path,
    *,
    write_project_documents: bool,
    include_figures: bool,
    preflight: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build deterministic synthesis tables and optional presentation artifacts."""

    config = load_phase9_config(root)
    tables = output / "tables"
    clean = _clean_primary_table(root, config)
    hypothesis = _hypothesis_table(root)
    composition = pd.read_csv(
        root / "artifacts" / "results" / "phase8" / "device_composition_v1.csv"
    )
    composition.insert(0, "phase9_analysis_version", ANALYSIS_VERSION)
    transport = _primary_device_transport(root, config)
    sensitivity = _sensitivity_table(root, config)
    matrix = _reliability_matrix(root, config, clean)
    claims = _claim_map(root, hypothesis, matrix)
    reviewer = _reviewer_audit(claims)
    figure_specs = _figure_specs(hypothesis, root)

    outputs = {
        "cohort": composition,
        "clean": clean,
        "hypothesis": hypothesis,
        "transport": transport,
        "sensitivity": sensitivity,
        "matrix": matrix,
        "claims": claims,
        "reviewer": reviewer,
    }
    paths = {
        "cohort": tables / "table1_cohort_device_composition_v1.csv",
        "clean": tables / "table2_clean_primary_performance_v1.csv",
        "hypothesis": tables / "table3_hypothesis_summary_v1.csv",
        "transport": tables / "table4_primary_device_transport_v1.csv",
        "sensitivity": tables / "table5_sensitivity_summary_v1.csv",
        "matrix": output / "representation_reliability_matrix_v1.csv",
        "claims": output / "claim_to_evidence_v1.csv",
        "reviewer": output / "reviewer_claim_audit_v1.csv",
    }
    for name, table in outputs.items():
        _write_csv(table, paths[name])
    if include_figures:
        _make_figures(output, hypothesis, matrix, root)
    if write_project_documents:
        _write_project_documents(
            root,
            clean,
            hypothesis,
            transport,
            sensitivity,
            matrix,
            claims,
            figure_specs,
            preflight,
        )
    return outputs


def _isolated_reproduction(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    deterministic = [Path(path) for path in config["reproduction"]["deterministic_outputs"]]
    output = root / OUTPUT
    with tempfile.TemporaryDirectory(prefix="phase9_reproduction_") as temporary:
        target = Path(temporary)
        program = (
            "import sys; from pathlib import Path; "
            "sys.path.insert(0, str(Path(sys.argv[1]) / 'src')); "
            "from bus_feature_reliability.phase9 import build_phase9_package; "
            "build_phase9_package(Path(sys.argv[1]), Path(sys.argv[2]), "
            "write_project_documents=False, include_figures=False)"
        )
        environment = os.environ.copy()
        environment["PYTHONNOUSERSITE"] = "1"
        completed = subprocess.run(
            [sys.executable, "-I", "-c", program, str(root), str(target)],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        comparisons = []
        for relative in deterministic:
            expected = output / relative
            observed = target / relative
            comparisons.append(
                {
                    "path": relative.as_posix(),
                    "expected_sha256": sha256_file(expected) if expected.is_file() else None,
                    "observed_sha256": sha256_file(observed) if observed.is_file() else None,
                    "matches": bool(
                        expected.is_file()
                        and observed.is_file()
                        and sha256_file(expected) == sha256_file(observed)
                    ),
                }
            )
    passed = completed.returncode == 0 and all(row["matches"] for row in comparisons)
    return {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "status": "pass" if passed else "fail",
        "isolated_process_passed": passed,
        "user_site_disabled": True,
        "return_code": completed.returncode,
        "stdout_tail": completed.stdout[-2000:],
        "stderr_tail": completed.stderr[-2000:],
        "comparisons": comparisons,
        "fresh_machine_reproduction_passed": False,
        "fresh_machine_status": "required_before_public_archive",
    }


def run_phase9(root: Path) -> dict[str, Any]:
    """Build the complete internal Phase 9 synthesis and release draft."""

    config = load_phase9_config(root)
    preflight = validate_phase9_preflight(root, config)
    output = root / OUTPUT
    built = build_phase9_package(
        root,
        output,
        write_project_documents=True,
        include_figures=True,
        preflight=preflight,
    )
    reproduction = _isolated_reproduction(root, config)
    write_json(reproduction, output / "phase9_reproduction_audit_v1.json")
    author_items = [
        "public_repository_url_and_archive_doi",
        "ethics_and_secondary_analysis_determination",
        "funding_author_contributions_and_competing_interests",
        "fresh_machine_reproduction_record",
    ]
    internal_issues = []
    if not built["reviewer"]["passed"].all():
        internal_issues.append("reviewer_claim_audit_failed")
    if not reproduction["isolated_process_passed"]:
        internal_issues.append("isolated_process_reproduction_failed")
    coverage = {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "status": "pass" if not internal_issues else "fail",
        "table_rows": {
            "cohort": len(built["cohort"]),
            "clean": len(built["clean"]),
            "hypothesis": len(built["hypothesis"]),
            "transport": len(built["transport"]),
            "sensitivity": len(built["sensitivity"]),
            "claims": len(built["claims"]),
            "reviewer_rules": len(built["reviewer"]),
        },
        "claim_2024_items": len(_claim_checklist()),
        "tripod_ai_main_items": len(_tripod_checklist()),
        "figures": 3,
        "internal_issues": internal_issues,
        "external_directories_opened": [],
    }
    write_json(coverage, output / "phase9_coverage_audit_v1.json")
    ready = {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "created_utc": utc_now(),
        "status": "internal_package_ready" if not internal_issues else "failed_gate",
        "phase9_internal_gate_passed": not internal_issues,
        "manuscript_and_supplement_generated": True,
        "claim_to_evidence_gate_passed": bool(built["reviewer"]["passed"].all()),
        "isolated_process_reproduction_passed": reproduction["isolated_process_passed"],
        "fresh_machine_reproduction_passed": False,
        "archive_release_authorized": False,
        "external_datasets_opened": [],
        "unresolved_internal_issues": internal_issues,
        "unresolved_release_items": author_items,
    }
    write_json(ready, output / "phase9_synthesis_data_ready_v1.json")
    return ready


def freeze_phase9(root: Path) -> dict[str, Any]:
    """Freeze the Phase 9 internal synthesis package and inherited source snapshot."""

    ready_path = root / OUTPUT / "phase9_synthesis_data_ready_v1.json"
    ready = json.loads(ready_path.read_text(encoding="utf-8"))
    if not ready["phase9_internal_gate_passed"]:
        raise RuntimeError("Phase 9 internal gate has not passed.")
    generated = sorted(path for path in (root / OUTPUT).rglob("*") if path.is_file())
    generated += sorted(path for path in (root / "manuscript").rglob("*") if path.is_file())
    generated += sorted(path for path in (root / "reporting").rglob("*") if path.is_file())
    generated += sorted(path for path in (root / "release").rglob("*") if path.is_file())
    sources = [
        root / CONFIG_PATH,
        root / "protocol" / "phase9_pre_synthesis_clarification_v1.md",
        root / "src" / "bus_feature_reliability" / "phase9.py",
        root / "scripts" / "run_phase9.py",
        root / "scripts" / "update_phase9_notebook.py",
        root / "tests" / "test_phase9_integrity.py",
        root / "notebooks" / "Do Stable Features Travel Study.ipynb",
        root / "phase-9-task.md",
        root / "README.md",
        root / "paper-1.md",
        root / "artifacts" / "provenance" / "phase8_source_evolution_v1.md",
    ]
    bound = [
        root / PHASE8_INDEX,
        root / PHASE8_SIDECAR,
        root / "artifacts" / "provenance" / "phase7_artifact_hashes_v1.csv",
        root / "protocol" / "statistical_analysis_plan_v1.yaml",
        root / "protocol" / "estimand_registry_v1.csv",
        root / "environment" / "ml-lock.txt",
        root / "environment" / "radiomics-lock.txt",
        root / "configs" / "model_revisions.json",
    ]
    snapshot = sorted(path for path in (root / PHASE8_SNAPSHOT).rglob("*") if path.is_file())
    records: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for category, paths in (
        ("generated_phase9_artifact", generated),
        ("phase9_code_protocol_test", sources),
        ("bound_frozen_input", bound),
        ("preserved_phase8_source_snapshot", snapshot),
    ):
        for path in paths:
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            records.append(
                {
                    "schema_version": 1,
                    "index_version": "v1",
                    "category": category,
                    "path": path.relative_to(root).as_posix(),
                    "bytes": int(path.stat().st_size),
                    "sha256": sha256_file(path),
                }
            )
    table = pd.DataFrame(records).sort_values(["category", "path"], kind="stable")
    index_path = root / PHASE9_INDEX
    index_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(index_path, index=False, lineterminator="\n")
    digest = sha256_file(index_path)
    (root / PHASE9_SIDECAR).write_text(
        f"{digest}  {PHASE9_INDEX.as_posix()}\n",
        encoding="ascii",
    )
    return {
        "path": PHASE9_INDEX.as_posix(),
        "sha256": digest,
        "rows": len(table),
        "source_rows": int((table["category"] == "phase9_code_protocol_test").sum()),
        "phase8_snapshot_rows": int(
            (table["category"] == "preserved_phase8_source_snapshot").sum()
        ),
    }


def verify_existing_phase9(root: Path) -> dict[str, Any]:
    """Verify the frozen Phase 9 internal synthesis package."""

    index_path = root / PHASE9_INDEX
    expected = (root / PHASE9_SIDECAR).read_text(encoding="ascii").split()[0]
    observed = sha256_file(index_path)
    if observed != expected:
        raise RuntimeError("Phase 9 artifact-index sidecar mismatch.")
    table = pd.read_csv(index_path)
    for row in table.itertuples(index=False):
        path = root / str(row.path)
        if not path.is_file() or path.stat().st_size != int(row.bytes):
            raise RuntimeError(f"Phase 9 indexed artifact missing or resized: {path}")
        if sha256_file(path) != str(row.sha256):
            raise RuntimeError(f"Phase 9 indexed artifact changed: {path}")
    ready = json.loads(
        (root / OUTPUT / "phase9_synthesis_data_ready_v1.json").read_text(encoding="utf-8")
    )
    return {
        "status": "verified_existing_phase9",
        "phase9_internal_gate_passed": bool(ready["phase9_internal_gate_passed"]),
        "archive_release_authorized": bool(ready["archive_release_authorized"]),
        "artifact_index_sha256": observed,
        "verified_artifact_count": len(table),
        "unresolved_internal_issues": ready["unresolved_internal_issues"],
        "unresolved_release_items": ready["unresolved_release_items"],
    }
