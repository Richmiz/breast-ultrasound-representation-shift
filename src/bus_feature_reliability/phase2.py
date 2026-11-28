"""Phase 2 statistical-analysis protocol freeze and integrity validation.

Phase 2 is deliberately pre-diagnostic. This module validates the accepted
Phase 1 v2 binding, refuses to freeze over diagnostic result artifacts, writes
the structured SAP and result schemas, snapshots the protocol and configuration
bundle, and records exact hashes. It does not extract features or fit models.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import yaml

from bus_feature_reliability.phase1 import sha256_file


SCHEMA_VERSION = 1
PHASE2_ARTIFACT_VERSION = "v1"
PHASE1_V2_INDEX_SHA256 = "86bdc0f0eb208fe7cf3647c5b0b68d6197b9912c19a3585997a7eb385778df88"
PHASE1_V2_SPLIT_SHA256 = "1097f9ec41ee676bb5d563d5c0ebc3205539f1740d24a8c6378f47820b44cd82"
PHASE1_V1_SPLIT_SHA256 = "a755538de055216c3eb43ef720807fba84465bfb0d766408348255c1d900f9b9"


def canonical_uint32_seed(
    base_seed: int,
    *parts: str | int | float,
) -> int:
    """Return the first eight SHA-256 hex digits as an unsigned 32-bit seed."""

    material = "|".join([str(int(base_seed)), *(str(part) for part in parts)])
    return int(hashlib.sha256(material.encode("utf-8")).hexdigest()[:8], 16)


def decision_curve_thresholds(
    start: str | float = "0.05",
    stop: str | float = "0.50",
    step: str | float = "0.01",
) -> list[float]:
    """Create an exact, inclusive decimal decision-curve threshold grid."""

    start_decimal = Decimal(str(start))
    stop_decimal = Decimal(str(stop))
    step_decimal = Decimal(str(step))
    if step_decimal <= 0 or stop_decimal < start_decimal:
        raise ValueError("Decision-curve thresholds require start <= stop and step > 0.")
    values: list[float] = []
    current = start_decimal
    while current <= stop_decimal:
        values.append(float(current))
        current += step_decimal
    return values


def normalized_binary_predictive_entropy(
    probability: Sequence[float] | np.ndarray,
    *,
    clip: float = 1e-12,
) -> np.ndarray:
    """Compute binary entropy in bits, normalized to the range [0, 1]."""

    values = np.asarray(probability, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Probabilities must be a finite one-dimensional array.")
    if bool(((values < 0) | (values > 1)).any()):
        raise ValueError("Probabilities must lie in [0, 1].")
    bounded = np.clip(values, clip, 1.0 - clip)
    entropy = -(bounded * np.log2(bounded) + (1.0 - bounded) * np.log2(1.0 - bounded))
    entropy[(values == 0) | (values == 1)] = 0.0
    return entropy


def risk_coverage_curve(
    losses: Sequence[float] | np.ndarray,
    uncertainty: Sequence[float] | np.ndarray,
) -> pd.DataFrame:
    """Return tie-block risk versus achieved coverage, including the origin."""

    loss_values = np.asarray(losses, dtype=np.float64)
    uncertainty_values = np.asarray(uncertainty, dtype=np.float64)
    if loss_values.ndim != 1 or uncertainty_values.ndim != 1:
        raise ValueError("Loss and uncertainty arrays must be one-dimensional.")
    if len(loss_values) == 0 or len(loss_values) != len(uncertainty_values):
        raise ValueError("Loss and uncertainty arrays must be nonempty and equal length.")
    if not np.isfinite(loss_values).all() or not np.isfinite(uncertainty_values).all():
        raise ValueError("Loss and uncertainty arrays must be finite.")
    if bool((loss_values < 0).any()):
        raise ValueError("Generalized losses must be nonnegative.")

    order = np.argsort(uncertainty_values, kind="mergesort")
    ordered_loss = loss_values[order]
    ordered_uncertainty = uncertainty_values[order]
    rows = [
        {
            "coverage": 0.0,
            "risk": 0.0,
            "retained_count": 0,
            "uncertainty_boundary": np.nan,
        }
    ]
    cumulative_loss = 0.0
    retained_count = 0
    for boundary in np.unique(ordered_uncertainty):
        block = ordered_loss[ordered_uncertainty == boundary]
        cumulative_loss += float(block.sum())
        retained_count += int(len(block))
        rows.append(
            {
                "coverage": retained_count / len(loss_values),
                "risk": cumulative_loss / retained_count,
                "retained_count": retained_count,
                "uncertainty_boundary": float(boundary),
            }
        )
    return pd.DataFrame.from_records(rows)


def risk_coverage_area(curve: pd.DataFrame) -> float:
    """Integrate a frozen risk-coverage curve using the trapezoidal rule."""

    required = {"coverage", "risk"}
    if not required.issubset(curve.columns) or len(curve) < 2:
        raise ValueError("Risk-coverage curve is incomplete.")
    coverage = curve["coverage"].to_numpy(dtype=np.float64)
    risk = curve["risk"].to_numpy(dtype=np.float64)
    if coverage[0] != 0.0 or coverage[-1] != 1.0:
        raise ValueError("Risk-coverage curve must include zero and full coverage.")
    if bool((np.diff(coverage) <= 0).any()):
        raise ValueError("Risk-coverage coverage values must be strictly increasing.")
    return float(np.trapz(risk, coverage))


def _columns(*specs: tuple[str, str, bool, str]) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "dtype": dtype,
            "nullable": nullable,
            "description": description,
        }
        for name, dtype, nullable, description in specs
    ]


RESULT_SCHEMAS: dict[str, dict[str, Any]] = {
    "case_predictions": {
        "purpose": "Case-level clean and perturbed diagnostic predictions.",
        "stage": "Phase 5",
        "primary_key": [
            "partition_id",
            "case_id",
            "representation_id",
            "probe_id",
            "condition_id",
            "replicate",
        ],
        "columns": _columns(
            ("schema_version", "int16", False, "Schema version."),
            ("analysis_version", "string", False, "Frozen analysis version."),
            ("partition_id", "string", False, "Outer partition identifier."),
            ("repeat_id", "string", False, "Outer repeat identifier."),
            ("outer_fold", "int8", False, "Outer held-out fold."),
            ("case_id", "int32", False, "Case-level inferential unit."),
            ("representation_id", "string", False, "Frozen representation identifier."),
            ("probe_id", "string", False, "Frozen diagnostic probe identifier."),
            ("condition_id", "string", False, "Clean or perturbation condition."),
            ("replicate", "int8", False, "Stochastic replicate; one for deterministic."),
            ("pathology_true", "string", False, "Reference outcome."),
            ("case_logit", "float64", False, "Mean image logit for the case."),
            ("calibrated_probability", "float64", False, "Frozen Platt probability."),
            ("source_fixed_threshold", "float64", False, "Outer-training threshold."),
            ("predicted_label", "int8", False, "Thresholded prediction."),
            ("predictive_entropy", "float64", False, "Normalized binary entropy."),
            ("valid_case", "bool", False, "Representation-condition validity."),
            ("valid_image_count", "int16", False, "Valid views aggregated."),
            ("invalid_reason", "string", True, "Explicit invalidity reason."),
        ),
    },
    "perturbation_manifest": {
        "purpose": "Reconstructable per-image perturbation recipes and validity.",
        "stage": "Phase 3",
        "primary_key": ["image_id", "condition_id", "replicate"],
        "columns": _columns(
            ("schema_version", "int16", False, "Schema version."),
            ("image_id", "string", False, "Frozen image identifier."),
            ("case_id", "int32", False, "Parent case identifier."),
            ("condition_id", "string", False, "Frozen perturbation condition."),
            ("operation", "string", False, "Canonical operation name."),
            ("level", "string", False, "Canonical serialized level."),
            ("replicate", "int8", False, "Stochastic replicate."),
            ("seed_uint32", "uint32", False, "Canonical SHA-256-derived seed."),
            ("input_image_sha256", "string", False, "Input image hash."),
            ("input_mask_sha256", "string", False, "Input mask hash."),
            ("recipe_sha256", "string", False, "Canonical recipe hash."),
            ("valid", "bool", False, "Technical validity."),
            ("invalid_reason", "string", True, "Explicit failure reason."),
            ("qc_sample", "bool", False, "Selected for label-blinded QC."),
        ),
    },
    "prediction_metrics": {
        "purpose": "Outer-test and held-out-device prediction metrics.",
        "stage": "Phase 6",
        "primary_key": [
            "analysis_domain",
            "repeat_id",
            "outer_fold",
            "held_out_device",
            "representation_id",
            "probe_id",
            "condition_id",
            "metric_id",
        ],
        "columns": _columns(
            ("schema_version", "int16", False, "Schema version."),
            ("analysis_domain", "string", False, "Repeated outer or device held-out."),
            ("repeat_id", "string", True, "Outer repeat or null for device analysis."),
            ("outer_fold", "int8", True, "Outer fold or null for device analysis."),
            ("held_out_device", "string", True, "Held-out device when applicable."),
            ("representation_id", "string", False, "Representation identifier."),
            ("probe_id", "string", False, "Probe identifier."),
            ("condition_id", "string", False, "Evaluation condition."),
            ("metric_id", "string", False, "Frozen metric identifier."),
            ("estimate", "float64", True, "Metric estimate."),
            ("n_cases", "int32", False, "Valid case count."),
            ("n_positive", "int32", False, "Malignant case count."),
            ("n_negative", "int32", False, "Benign case count."),
            ("threshold_source", "string", True, "Source-fixed threshold identifier."),
            ("status", "string", False, "Estimable, invalid, or omitted."),
            ("reason", "string", True, "Non-estimability or omission reason."),
        ),
    },
    "feature_stability": {
        "purpose": "Feature- and representation-stability estimates.",
        "stage": "Phase 6",
        "primary_key": [
            "partition_id",
            "representation_id",
            "feature_id",
            "condition_id",
            "statistic_id",
        ],
        "columns": _columns(
            ("schema_version", "int16", False, "Schema version."),
            ("partition_id", "string", False, "Outer partition identifier."),
            ("representation_id", "string", False, "Representation identifier."),
            ("feature_family", "string", True, "Radiomic or embedding family."),
            ("feature_id", "string", False, "Feature/dimension or cohort summary."),
            ("condition_id", "string", False, "Perturbation condition."),
            ("statistic_id", "string", False, "CCC, ICC_A_1, cosine, CKA, or related."),
            ("estimate", "float64", True, "Stability estimate."),
            ("ci_low", "float64", True, "Two-sided 95% lower bound."),
            ("ci_high", "float64", True, "Two-sided 95% upper bound."),
            ("n_cases", "int32", False, "Valid case count."),
            ("valid_fraction", "float64", False, "Valid fraction."),
            ("status", "string", False, "Estimability status."),
            ("reason", "string", True, "Non-estimability reason."),
        ),
    },
    "selective_metrics": {
        "purpose": "Frozen generalized and conventional risk-coverage summaries.",
        "stage": "Phase 6",
        "primary_key": [
            "partition_id",
            "representation_id",
            "probe_id",
            "condition_id",
            "metric_id",
            "coverage_target",
        ],
        "columns": _columns(
            ("schema_version", "int16", False, "Schema version."),
            ("partition_id", "string", False, "Outer partition identifier."),
            ("representation_id", "string", False, "Representation identifier."),
            ("probe_id", "string", False, "Probe identifier."),
            ("condition_id", "string", False, "Evaluation condition."),
            ("metric_id", "string", False, "AUGRC, AURC, error, or coverage."),
            ("coverage_target", "float64", True, "Requested retained coverage."),
            ("achieved_coverage", "float64", True, "Tie-block achieved coverage."),
            ("estimate", "float64", True, "Metric estimate."),
            ("n_cases", "int32", False, "Valid case count."),
            ("tie_rule", "string", False, "Frozen uncertainty tie rule."),
            ("status", "string", False, "Estimability status."),
        ),
    },
    "confirmatory_inference": {
        "purpose": "Final H1-H3 effects, intervals, p-values, and Holm decisions.",
        "stage": "Phase 7",
        "primary_key": ["estimand_id"],
        "columns": _columns(
            ("schema_version", "int16", False, "Schema version."),
            ("estimand_id", "string", False, "Frozen estimand identifier."),
            ("hypothesis_id", "string", False, "H1, H2, or H3."),
            ("effect_estimate", "float64", True, "Observed paired effect."),
            ("null_boundary", "float64", False, "Frozen null boundary."),
            ("ci_low", "float64", True, "Two-sided 95% lower bound."),
            ("ci_high", "float64", True, "Two-sided 95% upper bound."),
            ("raw_p_value", "float64", True, "Directional bootstrap p-value."),
            ("holm_adjusted_p_value", "float64", True, "Holm-adjusted p-value."),
            ("alpha", "float64", False, "Family-wise alpha."),
            ("effect_beyond_boundary", "bool", True, "Observed direction criterion."),
            ("reject_null", "bool", True, "Holm decision."),
            ("confirmatory_success", "bool", True, "Frozen joint effect/p rule."),
            ("bootstrap_replicates", "int32", False, "Completed bootstrap count."),
            ("n_cases", "int32", False, "Valid paired cases."),
            ("status", "string", False, "Estimability status."),
            ("reason", "string", True, "Non-estimability reason."),
        ),
    },
    "bootstrap_estimates": {
        "purpose": "Case-bootstrap draws underlying intervals and tests.",
        "stage": "Phase 7",
        "primary_key": ["estimand_id", "bootstrap_id"],
        "columns": _columns(
            ("schema_version", "int16", False, "Schema version."),
            ("estimand_id", "string", False, "Frozen estimand identifier."),
            ("bootstrap_id", "int32", False, "One-based replicate identifier."),
            ("seed_uint32", "uint32", False, "Estimand bootstrap seed."),
            ("effect_estimate", "float64", True, "Bootstrap effect."),
            ("valid", "bool", False, "Replicate validity."),
            ("invalid_reason", "string", True, "Explicit invalidity reason."),
        ),
    },
    "device_transport": {
        "purpose": "Device decodability and held-out-device transport effects.",
        "stage": "Phase 7",
        "primary_key": [
            "representation_id",
            "held_out_device",
            "metric_id",
        ],
        "columns": _columns(
            ("schema_version", "int16", False, "Schema version."),
            ("representation_id", "string", False, "Representation identifier."),
            ("held_out_device", "string", False, "Held-out device family."),
            ("device_role", "string", False, "Primary, low-power, or descriptive."),
            ("metric_id", "string", False, "Transport or decodability metric."),
            ("internal_estimate", "float64", True, "Grouped internal reference."),
            ("held_out_estimate", "float64", True, "Held-out-device estimate."),
            ("degradation", "float64", True, "Frozen signed degradation."),
            ("ci_low", "float64", True, "Two-sided lower bound."),
            ("ci_high", "float64", True, "Two-sided upper bound."),
            ("n_cases", "int32", False, "Held-out valid cases."),
            ("status", "string", False, "Estimability status."),
            ("reason", "string", True, "Non-estimability reason."),
        ),
    },
    "subgroup_metrics": {
        "purpose": "Prespecified subgroup counts, estimates, and bounded inference.",
        "stage": "Phase 7",
        "primary_key": [
            "partition_id",
            "representation_id",
            "condition_id",
            "subgroup_variable",
            "subgroup_level",
            "metric_id",
        ],
        "columns": _columns(
            ("schema_version", "int16", False, "Schema version."),
            ("partition_id", "string", False, "Outer partition identifier."),
            ("representation_id", "string", False, "Representation identifier."),
            ("condition_id", "string", False, "Evaluation condition."),
            ("subgroup_variable", "string", False, "Frozen subgroup definition."),
            ("subgroup_level", "string", False, "Frozen subgroup level."),
            ("metric_id", "string", False, "Metric identifier."),
            ("estimate", "float64", True, "Subgroup estimate."),
            ("ci_low", "float64", True, "Lower bound when permitted."),
            ("ci_high", "float64", True, "Upper bound when permitted."),
            ("raw_p_value", "float64", True, "Exploratory p-value."),
            ("bh_adjusted_p_value", "float64", True, "Within-family adjusted value."),
            ("n_cases", "int32", False, "Subgroup case count."),
            ("n_positive", "int32", False, "Malignant count."),
            ("n_negative", "int32", False, "Benign count."),
            ("inference_permitted", "bool", False, "Minimum-cell gate."),
            ("status", "string", False, "Estimability status."),
        ),
    },
}


ESTIMAND_COLUMNS = [
    "estimand_id",
    "hypothesis_id",
    "status",
    "analysis_population",
    "condition_id",
    "left_representation",
    "right_representation",
    "outcome",
    "effect_definition",
    "null_boundary",
    "alternative",
    "unit",
    "stochastic_reduction",
    "view_reduction",
    "repeat_reduction",
    "interval",
    "p_value",
    "multiplicity_family",
    "success_rule",
    "supporting_outcomes",
]


def _relative_posix(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": _relative_posix(path, root),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def _verify_file(path: Path, expected_bytes: int, expected_sha256: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact is missing: {path}")
    if int(path.stat().st_size) != int(expected_bytes):
        raise RuntimeError(f"Artifact size changed: {path}")
    if sha256_file(path) != expected_sha256:
        raise RuntimeError(f"Artifact hash changed: {path}")


def load_phase2_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Phase 2 configuration must be a mapping.")
    return config


def validate_phase2_config(config: dict[str, Any], root: Path) -> dict[str, Any]:
    """Validate cross-file Phase 2 choices before generating freeze outputs."""

    freeze = config["freeze"]
    binding = config["data_binding"]
    if freeze["protocol_version"] != "0.2.1":
        raise ValueError("Phase 2 must remain bound to protocol 0.2.1.")
    datetime.fromisoformat(str(freeze["frozen_at_utc"]).replace("Z", "+00:00"))
    if not freeze["frozen_before_diagnostic_results"]:
        raise ValueError("Phase 2 freeze must precede diagnostic results.")
    if binding["accepted_split_registry_sha256"] != PHASE1_V2_SPLIT_SHA256:
        raise ValueError("The accepted split binding is not the frozen v2 registry.")
    if binding["phase1_artifact_index_sha256"] != PHASE1_V2_INDEX_SHA256:
        raise ValueError("The Phase 1 artifact-index binding changed.")
    if binding["prohibited_split_registry"] != "splits/paper1_outer_inner_v1.parquet":
        raise ValueError("The blocked v1 registry must remain explicitly prohibited.")

    estimands = pd.DataFrame.from_records(config["estimands"])
    if list(estimands.columns) != ESTIMAND_COLUMNS:
        raise ValueError("Estimand columns do not match the frozen registry schema.")
    if estimands["estimand_id"].duplicated().any():
        raise ValueError("Estimand identifiers must be unique.")
    confirmatory = estimands.loc[estimands["status"].eq("confirmatory")]
    if confirmatory["hypothesis_id"].tolist() != ["H1", "H2", "H3"]:
        raise ValueError("Exactly H1, H2, and H3 must form the confirmatory family.")
    if not confirmatory["multiplicity_family"].eq("confirmatory_h1_h3_holm").all():
        raise ValueError("H1-H3 must share exactly one Holm family.")
    if set(estimands["hypothesis_id"]) != {"H1", "H2", "H3", "H4", "H5"}:
        raise ValueError("The estimand registry must cover H1-H5.")

    thresholds = decision_curve_thresholds(
        config["decision_curve"]["start"],
        config["decision_curve"]["stop"],
        config["decision_curve"]["step"],
    )
    if len(thresholds) != int(config["decision_curve"]["threshold_count"]):
        raise ValueError("Decision-curve threshold count does not match its grid.")
    if thresholds[0] != 0.05 or thresholds[-1] != 0.50:
        raise ValueError("Decision-curve endpoints changed.")
    if int(config["inference"]["bootstrap"]["replicates"]) < 2000:
        raise ValueError("At least 2,000 bootstrap replicates are required.")
    if config["inference"]["confirmatory_family"]["hypotheses"] != [
        "H1",
        "H2",
        "H3",
    ]:
        raise ValueError("The confirmatory multiplicity family changed.")
    if set(config["result_schema_ids"]) != set(RESULT_SCHEMAS):
        raise ValueError("Configured result schemas do not match implemented schemas.")

    perturbations = yaml.safe_load(
        (root / "configs" / "perturbations.yaml").read_text(encoding="utf-8")
    )
    if perturbations["protocol"]["seed_material"] != (
        "{base_seed}|{image_id}|{operation}|{level}|{replicate}"
    ):
        raise ValueError("Perturbation seed material changed.")
    jitter_levels = perturbations["mask"]["signed_distance_boundary_jitter"]["amplitude_fraction"]
    if 0.10 not in [float(value) for value in jitter_levels]:
        raise ValueError("The H1 jitter level is absent from perturbations.yaml.")
    ring = perturbations["preprocessing"]["background"]["relative_ring_equivalent_radius_fraction"]
    if float(ring) != 0.25:
        raise ValueError("The H2 ring definition changed.")

    study = yaml.safe_load((root / "configs" / "study.yaml").read_text("utf-8"))
    if study["analysis"]["confirmatory_estimands"]["h1"]["condition"] != (
        "signed_distance_boundary_jitter_0.10_req"
    ):
        raise ValueError("H1 condition is inconsistent with study.yaml.")
    if study["analysis"]["confirmatory_estimands"]["h2"]["condition"] != (
        "zero_outside_lesion_plus_0.25_req_ring"
    ):
        raise ValueError("H2 condition is inconsistent with study.yaml.")

    return {
        "estimand_count": int(len(estimands)),
        "confirmatory_estimand_count": int(len(confirmatory)),
        "decision_curve_threshold_count": len(thresholds),
        "bootstrap_replicates": int(config["inference"]["bootstrap"]["replicates"]),
        "result_schema_count": len(RESULT_SCHEMAS),
        "unresolved_analysis_choice_count": 0,
    }


def find_diagnostic_result_artifacts(root: Path) -> list[str]:
    """Find files that would make a pre-diagnostic Phase 2 freeze too late."""

    guarded_directories = [
        root / "artifacts" / "features",
        root / "artifacts" / "embeddings",
        root / "results" / "metrics",
        root / "results" / "tables",
        root / "results" / "figures",
    ]
    allowed_names = {"README.md", ".gitkeep"}
    return sorted(
        _relative_posix(path, root)
        for directory in guarded_directories
        if directory.exists()
        for path in directory.rglob("*")
        if path.is_file() and path.name not in allowed_names
    )


def verify_phase1_v2_binding(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Verify Phase 1 v2 files and the snapshot of its now-historical sources."""

    binding = config["data_binding"]
    index_path = root / binding["phase1_artifact_index"]
    sidecar_path = root / "artifacts" / "provenance" / "phase1_artifact_hashes_v2.sha256"
    split_path = root / binding["accepted_split_registry"]
    blocked_split_path = root / binding["prohibited_split_registry"]
    audit_path = root / "data" / "manifests" / "dataset_audit_v2.json"
    snapshot_root = root / "artifacts" / "provenance" / "phase1_v2_snapshot"

    observed_index_hash = sha256_file(index_path)
    sidecar_hash = sidecar_path.read_text(encoding="ascii").split()[0]
    if observed_index_hash != PHASE1_V2_INDEX_SHA256 or sidecar_hash != observed_index_hash:
        raise RuntimeError("Phase 1 v2 index or sidecar does not match the freeze binding.")
    if sha256_file(split_path) != PHASE1_V2_SPLIT_SHA256:
        raise RuntimeError("Accepted Phase 1 v2 split hash changed.")
    if sha256_file(blocked_split_path) != PHASE1_V1_SPLIT_SHA256:
        raise RuntimeError("Historical blocked v1 split hash changed.")

    index = pd.read_csv(index_path)
    verified_live = 0
    verified_snapshot = 0
    for row in index.itertuples(index=False):
        if str(row.category) == "phase1_v2_code_protocol_test":
            path = snapshot_root / str(row.path)
            verified_snapshot += 1
        else:
            path = root / str(row.path)
            verified_live += 1
        _verify_file(path, int(row.bytes), str(row.sha256))

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit["phase1_gate_passed"] or not audit["phase2_authorized"]:
        raise RuntimeError("Phase 1 v2 does not authorize Phase 2.")
    if audit["split_decision"]["registry_freeze_status"] != "frozen_phase1_gate_passed":
        raise RuntimeError("Phase 1 v2 registry is not frozen.")
    if audit["split_decision"]["primary_repeat_ids"] != binding["primary_repeat_ids"]:
        raise RuntimeError("Phase 1 repeat IDs differ from the Phase 2 binding.")

    splits = pd.read_parquet(split_path)
    if not splits["phase2_eligible"].all():
        raise RuntimeError("The accepted v2 split contains ineligible partitions.")
    if any(column.startswith("valid_") for column in splits.columns):
        raise RuntimeError("A prohibited supplied validation column entered the v2 split.")
    return {
        "phase1_artifact_index_sha256": observed_index_hash,
        "accepted_split_registry_sha256": sha256_file(split_path),
        "blocked_v1_registry_sha256": sha256_file(blocked_split_path),
        "phase1_gate_passed": True,
        "phase2_authorized": True,
        "registry_freeze_status": "frozen_phase1_gate_passed",
        "primary_repeat_ids": audit["split_decision"]["primary_repeat_ids"],
        "verified_live_artifact_count": verified_live,
        "verified_snapshot_source_count": verified_snapshot,
    }


def verify_external_dataset_seal(root: Path, config: dict[str, Any]) -> list[str]:
    opened = [
        name for name in config["data_binding"]["external_dataset_guards"] if (root / name).exists()
    ]
    if opened:
        raise RuntimeError(f"External dataset directories must remain sealed: {opened}")
    return opened


def _write_result_schemas(protocol_dir: Path) -> tuple[list[Path], pd.DataFrame]:
    schema_dir = protocol_dir / "result_schemas"
    schema_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    registry_rows: list[dict[str, Any]] = []
    for table_id, specification in RESULT_SCHEMAS.items():
        payload = {
            "schema_version": SCHEMA_VERSION,
            "artifact_version": PHASE2_ARTIFACT_VERSION,
            "table_id": table_id,
            **specification,
            "contains_result_values": False,
        }
        path = schema_dir / f"{table_id}_v1.schema.json"
        _write_json(payload, path)
        paths.append(path)
        registry_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "registry_version": PHASE2_ARTIFACT_VERSION,
                "table_id": table_id,
                "schema_path": path.relative_to(protocol_dir.parent).as_posix(),
                "stage": specification["stage"],
                "purpose": specification["purpose"],
                "primary_key": "|".join(specification["primary_key"]),
                "column_count": len(specification["columns"]),
                "contains_result_values": False,
            }
        )
    registry = pd.DataFrame.from_records(registry_rows)
    return paths, registry


def _freeze_configs(
    root: Path,
    protocol_dir: Path,
) -> tuple[list[Path], pd.DataFrame]:
    sources = [
        root / "configs" / "phase2_analysis.yaml",
        root / "configs" / "study.yaml",
        root / "configs" / "split_amendment_v1.yaml",
        root / "configs" / "perturbations.yaml",
        root / "configs" / "models.yaml",
        root / "configs" / "model_revisions.json",
        root / "configs" / "radiomics.yaml",
        root / "configs" / "radiomics_policy.yaml",
        root / "configs" / "radiomics_shape_sensitivity.yaml",
    ]
    output_dir = protocol_dir / "frozen_config_v1"
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    records: list[dict[str, Any]] = []
    for source in sources:
        target = output_dir / source.name
        target.write_bytes(source.read_bytes())
        if sha256_file(source) != sha256_file(target):
            raise RuntimeError(f"Frozen configuration copy differs: {source}")
        outputs.append(target)
        records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "bundle_version": PHASE2_ARTIFACT_VERSION,
                "source_path": _relative_posix(source, root),
                "frozen_path": _relative_posix(target, root),
                "bytes": int(target.stat().st_size),
                "sha256": sha256_file(target),
            }
        )
    manifest = pd.DataFrame.from_records(records)
    readme_path = output_dir / "README.md"
    lines = [
        "# Frozen Phase 2 configuration bundle v1",
        "",
        "These files are byte-identical copies of the registered configuration "
        "sources at the Phase 2 pre-diagnostic freeze. Use the adjacent manifest "
        "and the Phase 2 artifact index as the content authority.",
        "",
        "| Source | Frozen copy | SHA-256 |",
        "|---|---|---|",
        *[
            f"| `{row.source_path}` | `{row.frozen_path}` | `{row.sha256}` |"
            for row in manifest.itertuples(index=False)
        ],
        "",
    ]
    readme_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    outputs.append(readme_path)
    return outputs, manifest


def _write_protocol_snapshot(
    root: Path,
    protocol_dir: Path,
    config: dict[str, Any],
) -> Path:
    paper = (root / "paper-1.md").read_text(encoding="utf-8")
    path = protocol_dir / "paper1_protocol_v1.md"
    header = [
        "# Frozen Paper 1 protocol snapshot v1",
        "",
        f"Frozen at UTC: **{config['freeze']['frozen_at_utc']}**  ",
        f"Protocol version: **{config['freeze']['protocol_version']}**  ",
        f"Accepted split SHA-256: `{PHASE1_V2_SPLIT_SHA256}`  ",
        f"Phase 1 v2 index SHA-256: `{PHASE1_V2_INDEX_SHA256}`",
        "",
        "This snapshot was created before diagnostic feature extraction, model "
        "training, or performance inspection. The structured SAP and estimand "
        "registry are co-authoritative where they make prose choices executable.",
        "",
        "---",
        "",
    ]
    path.write_text("\n".join(header) + paper, encoding="utf-8", newline="\n")
    return path


def _write_freeze_report(
    *,
    path: Path,
    config: dict[str, Any],
    validation: dict[str, Any],
    phase1_binding: dict[str, Any],
    schema_registry: pd.DataFrame,
    config_manifest: pd.DataFrame,
    diagnostic_files: list[str],
) -> None:
    estimands = pd.DataFrame.from_records(config["estimands"])
    lines = [
        "# Paper 1 Phase 2 protocol-freeze report v1",
        "",
        f"Frozen at UTC: `{config['freeze']['frozen_at_utc']}`  ",
        "Phase 2 gate: **PASSED AND FROZEN**  ",
        "Phase 3 is authorized for deterministic perturbation implementation and "
        "label-blinded QC only.",
        "",
        "## Phase 1 binding",
        "",
        f"- Accepted split: `{config['data_binding']['accepted_split_registry']}`.",
        f"- Accepted split SHA-256: `{phase1_binding['accepted_split_registry_sha256']}`.",
        f"- Phase 1 v2 index SHA-256: " f"`{phase1_binding['phase1_artifact_index_sha256']}`.",
        f"- Primary repeats: `{', '.join(phase1_binding['primary_repeat_ids'])}`.",
        "- The blocked v1 registry remains historical evidence and is prohibited "
        "for all downstream analysis.",
        "",
        "## Pre-diagnostic boundary",
        "",
        f"- Diagnostic result artifacts found: `{len(diagnostic_files)}`.",
        "- Radiomics extracted: `false`.",
        "- Diagnostic embeddings extracted: `false`.",
        "- Diagnostic models trained: `false`.",
        "- External datasets opened: `false`.",
        "",
        "## Frozen confirmatory estimands",
        "",
        "| Hypothesis | Estimand | Condition | Outcome | Contrast | Null boundary |",
        "|---|---|---|---|---|---|",
        *[
            (
                f"| {row.hypothesis_id} | `{row.estimand_id}` | `{row.condition_id}` "
                f"| `{row.outcome}` | `{row.effect_definition}` | "
                f"`{row.null_boundary}` |"
            )
            for row in estimands.loc[estimands["status"].eq("confirmatory")].itertuples(index=False)
        ],
        "",
        "H1-H3 use 2,000 paired, joint pathology-device-stratified case "
        "bootstraps, two-sided percentile 95% intervals, directional add-one "
        "bootstrap p-values, and one Holm family at alpha 0.05. H4-H5 remain "
        "supporting mechanistic analyses without binary success declarations.",
        "",
        "## Frozen operational choices",
        "",
        "- Primary probe: L2 logistic regression with C grid "
        "`[0.01, 0.1, 1, 10, 100]`; inner case-level Brier score selects C and "
        "the smaller C wins an exact tie.",
        "- Calibration: outer-training inner-OOF case logits with Platt scaling.",
        "- Threshold: largest outer-training OOF probability attaining at least "
        "95% sensitivity, reused unchanged.",
        "- Primary uncertainty: normalized binary predictive entropy.",
        "- AUGRC uses case Brier loss; AURC uses source-threshold zero-one loss; "
        "equal-uncertainty cases enter as one block.",
        "- Decision curves use 46 inclusive thresholds from 0.05 to 0.50.",
        "- ICC is ICC(A,1), with percentile case-bootstrap intervals.",
        "- Extraction failures are representation-condition specific, explicit, "
        "and never trigger silent parameter relaxation.",
        "",
        "## Frozen configuration and empty schemas",
        "",
        f"- Frozen configuration files: `{len(config_manifest)}`.",
        f"- Result table schemas: `{len(schema_registry)}`.",
        *[
            f"- `{row.schema_path}` ({row.column_count} columns; values absent)."
            for row in schema_registry.itertuples(index=False)
        ],
        "",
        "## Gate decision",
        "",
        f"- Unresolved analysis choices: " f"`{validation['unresolved_analysis_choice_count']}`.",
        "- EfficientNet-B0 and XGBoost remain conditional only on prespecified "
        "Phase 4 environment/determinism gates; performance cannot decide their use.",
        "- Any primary H1/H2 technical or anatomical QC failure must stop and "
        "trigger a label-blinded amendment before feature extraction.",
        "- No Phase 3 severity choice may use pathology labels or model outputs.",
        "",
        "Phase 2 is complete. The next permitted work is Phase 3 perturbation "
        "implementation and label-blinded QC; feature extraction and diagnostic "
        "modelling remain prohibited until their later gates.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_phase2_artifact_index(
    *,
    root: Path,
    generated_paths: Iterable[Path],
) -> tuple[Path, Path]:
    """Write the Phase 2 hash registry and its independent sidecar."""

    phase1_bound = [
        root / "data" / "manifests" / "busbra_manifest_v1.parquet",
        root / "data" / "manifests" / "busbra_cases_v1.parquet",
        root / "data" / "manifests" / "dataset_audit_v2.json",
        root / "splits" / "paper1_outer_inner_v2.parquet",
        root / "artifacts" / "provenance" / "phase1_artifact_hashes_v2.csv",
        root / "artifacts" / "provenance" / "phase1_artifact_hashes_v2.sha256",
    ]
    phase0_evidence = [
        root / "artifacts" / "environment" / "phase0_validation.json",
        root / "artifacts" / "environment" / "environment_check.json",
        root / "artifacts" / "environment" / "model_smoke.json",
        root / "artifacts" / "environment" / "radiomics_smoke.json",
    ]
    current_sources = [
        root / "src" / "bus_feature_reliability" / "phase2.py",
        root / "scripts" / "run_phase2.py",
        root / "scripts" / "run_phase1_v2.py",
        root / "tests" / "test_phase2_integrity.py",
        root / "tests" / "test_phase1_integrity.py",
        root / "tests" / "test_phase1_v2_integrity.py",
        root / "tests" / "test_project_contract.py",
        root / "configs" / "phase2_analysis.yaml",
        root / "pyproject.toml",
        root / "paper-1.md",
        root / "phase-2-task.md",
        root / "README.md",
    ]
    phase1_v2_snapshot = sorted(
        path
        for path in (root / "artifacts" / "provenance" / "phase1_v2_snapshot").rglob("*")
        if path.is_file()
    )
    records: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for category, paths in (
        ("generated_phase2_artifact", generated_paths),
        ("bound_phase1_v2_artifact", phase1_bound),
        ("phase0_environment_evidence", phase0_evidence),
        ("phase2_code_protocol_test", current_sources),
        ("preserved_phase1_v2_source_snapshot", phase1_v2_snapshot),
    ):
        for path in sorted(set(paths)):
            if path in seen or not path.exists():
                continue
            seen.add(path)
            records.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "index_version": PHASE2_ARTIFACT_VERSION,
                    "category": category,
                    **_file_record(path, root),
                }
            )
    protocol_dir = root / "protocol"
    index_path = protocol_dir / "phase2_artifact_hashes_v1.csv"
    _write_csv(pd.DataFrame.from_records(records), index_path)
    sidecar_path = protocol_dir / "phase2_artifact_hashes_v1.sha256"
    sidecar_path.write_text(
        f"{sha256_file(index_path)}  {index_path.name}\n",
        encoding="ascii",
        newline="\n",
    )
    return index_path, sidecar_path


def verify_existing_phase2_freeze(root: Path) -> dict[str, Any]:
    """Verify an existing Phase 2 index without rewriting frozen artifacts."""

    index_path = root / "protocol" / "phase2_artifact_hashes_v1.csv"
    sidecar_path = root / "protocol" / "phase2_artifact_hashes_v1.sha256"
    audit_path = root / "protocol" / "phase2_freeze_audit_v1.json"
    if not index_path.is_file() or not sidecar_path.is_file() or not audit_path.is_file():
        raise FileNotFoundError("The Phase 2 freeze package is incomplete.")
    expected = sidecar_path.read_text(encoding="ascii").split()[0]
    observed = sha256_file(index_path)
    if expected != observed:
        raise RuntimeError("The Phase 2 artifact index sidecar does not match.")
    index = pd.read_csv(index_path)
    source_snapshot = root / "protocol" / "phase2_source_snapshot_v1"
    for row in index.itertuples(index=False):
        if str(row.category) == "phase2_code_protocol_test":
            path = source_snapshot / str(row.path)
        else:
            path = root / str(row.path)
        _verify_file(path, int(row.bytes), str(row.sha256))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    return {
        "status": "verified_existing_freeze",
        "phase2_gate_passed": bool(audit["phase2_gate_passed"]),
        "phase3_authorized": bool(audit["phase3_authorized"]),
        "artifact_index_sha256": observed,
        "verified_artifact_count": int(len(index)),
        "unresolved_analysis_choices": audit["unresolved_analysis_choices"],
    }


def run_phase2(project_root: Path, *, rebuild: bool = False) -> dict[str, Any]:
    """Build or verify the pre-diagnostic Phase 2 protocol-freeze package."""

    root = project_root.resolve()
    protocol_dir = root / "protocol"
    phase3_index = root / "artifacts" / "provenance" / "phase3_artifact_hashes_v1.csv"
    if rebuild and phase3_index.exists():
        raise RuntimeError("Phase 2 cannot be rebuilt after Phase 3 has been frozen.")
    index_path = protocol_dir / "phase2_artifact_hashes_v1.csv"
    if index_path.exists() and not rebuild:
        return verify_existing_phase2_freeze(root)

    diagnostic_files = find_diagnostic_result_artifacts(root)
    if diagnostic_files:
        raise RuntimeError(
            "Phase 2 cannot freeze after diagnostic outputs exist: " + ", ".join(diagnostic_files)
        )
    config_path = root / "configs" / "phase2_analysis.yaml"
    config = load_phase2_config(config_path)
    validation = validate_phase2_config(config, root)
    phase1_binding = verify_phase1_v2_binding(root, config)
    external_opened = verify_external_dataset_seal(root, config)

    protocol_dir.mkdir(parents=True, exist_ok=True)
    sap_path = protocol_dir / "statistical_analysis_plan_v1.yaml"
    sap_path.write_bytes(config_path.read_bytes())
    protocol_snapshot_path = _write_protocol_snapshot(root, protocol_dir, config)

    estimands = pd.DataFrame.from_records(config["estimands"])[ESTIMAND_COLUMNS]
    estimand_path = protocol_dir / "estimand_registry_v1.csv"
    _write_csv(estimands, estimand_path)

    schema_paths, schema_registry = _write_result_schemas(protocol_dir)
    schema_registry_path = protocol_dir / "result_schema_registry_v1.csv"
    _write_csv(schema_registry, schema_registry_path)

    frozen_config_paths, config_manifest = _freeze_configs(root, protocol_dir)
    config_manifest_path = protocol_dir / "frozen_config_manifest_v1.csv"
    _write_csv(config_manifest, config_manifest_path)

    generated_before_audit = [
        sap_path,
        protocol_snapshot_path,
        estimand_path,
        schema_registry_path,
        *schema_paths,
        *frozen_config_paths,
        config_manifest_path,
    ]
    audit = {
        "schema_version": SCHEMA_VERSION,
        "audit_version": PHASE2_ARTIFACT_VERSION,
        "phase": "Phase 2",
        "frozen_at_utc": config["freeze"]["frozen_at_utc"],
        "status": "frozen",
        "phase2_gate_passed": True,
        "phase3_authorized": True,
        "phase3_scope": "deterministic perturbation engine and label-blinded QC only",
        "phase4_feature_extraction_authorized": False,
        "pre_diagnostic_verification": {
            "diagnostic_result_artifacts": diagnostic_files,
            "radiomics_extracted": False,
            "diagnostic_embeddings_extracted": False,
            "diagnostic_models_trained": False,
            "external_dataset_directories_opened": external_opened,
        },
        "phase1_binding": phase1_binding,
        "configuration_validation": validation,
        "label_blinded_constants": {
            "case_median_lesion_area_fraction_quartiles": config["subgroups"]["definitions"][
                "lesion_area_quartile"
            ]["frozen_cutpoints"],
            "case_maximum_decoded_width_quartiles": config["subgroups"]["definitions"][
                "image_dimension_quartile"
            ]["frozen_cutpoints"],
            "decision_curve_thresholds": decision_curve_thresholds(
                config["decision_curve"]["start"],
                config["decision_curve"]["stop"],
                config["decision_curve"]["step"],
            ),
        },
        "confirmatory_hypotheses": estimands.loc[
            estimands["status"].eq("confirmatory"), "hypothesis_id"
        ].tolist(),
        "supporting_hypotheses": estimands.loc[
            ~estimands["status"].eq("confirmatory"), "hypothesis_id"
        ].tolist(),
        "result_schemas": schema_registry.to_dict(orient="records"),
        "frozen_configuration_bundle": config_manifest.to_dict(orient="records"),
        "core_artifact_hashes": [_file_record(path, root) for path in generated_before_audit],
        "unresolved_analysis_choices": [],
        "conditional_future_gates": [
            {
                "component": "EfficientNet-B0",
                "phase": "Phase 4",
                "decision_basis": "weight hash, transform fingerprint, and deterministic smoke only",
                "performance_may_decide": False,
            },
            {
                "component": "XGBoost sensitivity",
                "phase": "Phase 4",
                "decision_basis": "dependency and determinism smoke only",
                "performance_may_decide": False,
            },
        ],
    }
    audit_path = protocol_dir / "phase2_freeze_audit_v1.json"
    _write_json(audit, audit_path)
    report_path = protocol_dir / "phase2_freeze_report_v1.md"
    _write_freeze_report(
        path=report_path,
        config=config,
        validation=validation,
        phase1_binding=phase1_binding,
        schema_registry=schema_registry,
        config_manifest=config_manifest,
        diagnostic_files=diagnostic_files,
    )

    generated_paths = [
        *generated_before_audit,
        audit_path,
        report_path,
    ]
    artifact_index_path, sidecar_path = write_phase2_artifact_index(
        root=root,
        generated_paths=generated_paths,
    )
    return {
        "status": "frozen",
        "phase2_gate_passed": True,
        "phase3_authorized": True,
        "phase3_scope": audit["phase3_scope"],
        "phase4_feature_extraction_authorized": False,
        "frozen_at_utc": config["freeze"]["frozen_at_utc"],
        "accepted_split_registry_sha256": phase1_binding["accepted_split_registry_sha256"],
        "estimand_count": int(len(estimands)),
        "confirmatory_estimand_count": int(estimands["status"].eq("confirmatory").sum()),
        "result_schema_count": int(len(schema_registry)),
        "unresolved_analysis_choice_count": 0,
        "artifact_index_sha256": sha256_file(artifact_index_path),
        "artifact_index_sidecar": _relative_posix(sidecar_path, root),
    }
