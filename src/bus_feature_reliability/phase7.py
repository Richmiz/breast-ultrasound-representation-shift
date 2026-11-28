"""Phase 7 fixed-pipeline perturbation reliability and confirmatory inference."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from bus_feature_reliability.phase3 import verify_external_seal
from bus_feature_reliability.phase5_common import sha256_file, utc_now, write_json
from bus_feature_reliability.phase6_features import aggregate_case_logits
from bus_feature_reliability.phase6_metrics import (
    prediction_metric_rows,
    repeat_summary,
    selective_metric_rows,
)
from bus_feature_reliability.phase6_models import decision_logits, predictive_entropy
from bus_feature_reliability.phase7_stability_baseline import (
    run_stability_filtered_baseline,
)
from bus_feature_reliability.phase7_features import (
    CLEAN_CONDITION,
    ConditionKey,
    FrozenConditionStore,
    analysis_matrices,
    case_mean_matrix,
    centered_linear_cka,
    cosine_distance_rows,
    cosine_knn_overlap,
    feature_family,
    icc_a1_columns,
    lin_ccc_columns,
    normalized_l2_rows,
    spearman_columns,
)


ANALYSIS_VERSION = "phase7_fixed_pipeline_reliability_v1"
CONFIG_PATH = Path("configs") / "phase7_reliability.yaml"
OUTPUT = Path("artifacts") / "results" / "phase7"
PHASE6_OUTPUT = Path("artifacts") / "results" / "phase6"
PHASE6_INDEX = Path("artifacts") / "provenance" / "phase6_artifact_hashes_v1.csv"
PHASE6_SIDECAR = PHASE6_INDEX.with_suffix(".sha256")
PHASE6_SNAPSHOT = Path("artifacts") / "provenance" / "phase6_source_snapshot_v1"
PHASE7_INDEX = Path("artifacts") / "provenance" / "phase7_artifact_hashes_v1.csv"
PHASE7_SIDECAR = PHASE7_INDEX.with_suffix(".sha256")
PHASE7_SOURCE_SNAPSHOT = Path("artifacts") / "provenance" / "phase7_source_snapshot_v1"
PRIMARY_REPRESENTATIONS = (
    "radiomics_original_intratumoral_bin8",
    "dinov2_small_block12_lesion_patch_mean_full_frame",
    "dinov2_small_block12_global_patch_mean_full_frame",
)
H1_CONDITION = "signed_distance_boundary_jitter_0.10_req"
H2_CONDITION = "zero_outside_lesion_plus_0.25_req_ring"
NEGATIVE_CONTROLS = {
    "synthetic_corner_overlay_16px_control",
    "translated_mask_0.50_req_control",
}


def load_phase7_config(root: Path) -> dict[str, Any]:
    config = yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))
    if config["analysis_version"] != ANALYSIS_VERSION:
        raise RuntimeError("Unexpected Phase 7 analysis version.")
    return config


def verify_phase6_for_phase7(root: Path) -> dict[str, Any]:
    """Verify the immutable Phase 6 package, resolving evolved sources via snapshot."""

    index_path = root / PHASE6_INDEX
    expected_index = (root / PHASE6_SIDECAR).read_text(encoding="ascii").split()[0]
    observed_index = sha256_file(index_path)
    if observed_index != expected_index:
        raise RuntimeError("Phase 6 artifact-index sidecar mismatch.")
    table = pd.read_csv(index_path)
    snapshot_count = 0
    for row in table.itertuples(index=False):
        relative = Path(str(row.path))
        if str(row.category) == "phase6_code_protocol_test":
            path = root / PHASE6_SNAPSHOT / relative
            snapshot_count += 1
        else:
            path = root / relative
        if not path.is_file() or path.stat().st_size != int(row.bytes):
            raise RuntimeError(f"Phase 6 indexed artifact missing or resized: {path}")
        if sha256_file(path) != str(row.sha256):
            raise RuntimeError(f"Phase 6 indexed artifact changed: {path}")
    ready = json.loads(
        (root / PHASE6_OUTPUT / "phase6_clean_benchmark_data_ready_v1.json").read_text(
            encoding="utf-8"
        )
    )
    if not ready["phase6_gate_passed"] or not ready["phase7_fixed_pipeline_evaluation_authorized"]:
        raise RuntimeError("The Phase 6 gate does not authorize Phase 7.")
    if snapshot_count != 17:
        raise RuntimeError(f"Expected 17 preserved Phase 6 source rows, found {snapshot_count}.")
    return {
        "status": "verified_existing_phase6_via_source_snapshot",
        "artifact_index_sha256": observed_index,
        "verified_artifact_count": int(len(table)),
        "verified_snapshot_source_count": int(snapshot_count),
        "phase7_fixed_pipeline_evaluation_authorized": True,
    }


def validate_phase7_preflight(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    phase6 = verify_phase6_for_phase7(root)
    bindings = config["bindings"]
    if phase6["artifact_index_sha256"] != bindings["phase6_artifact_index_sha256"]:
        raise RuntimeError("Phase 7 is not bound to the frozen Phase 6 index.")
    checks = {
        "split_sha256": (
            root / "splits" / "paper1_outer_inner_v2.parquet",
            bindings["split_sha256"],
        ),
        "estimand_registry_sha256": (
            root / "protocol" / "estimand_registry_v1.csv",
            bindings["estimand_registry_sha256"],
        ),
        "perturbation_config_sha256": (
            root / "configs" / "perturbations.yaml",
            bindings["perturbation_config_sha256"],
        ),
        "radiomics_primary_sha256": (
            root / "artifacts" / "features" / "phase5" / "radiomics_primary_v1.parquet",
            bindings["feature_store_sha256"]["radiomics_primary"],
        ),
        "dinov2_sha256": (
            root / "artifacts" / "embeddings" / "phase5" / "dinov2_v1.parquet",
            bindings["feature_store_sha256"]["dinov2"],
        ),
        "biomedclip_sha256": (
            root / "artifacts" / "embeddings" / "phase5" / "biomedclip_v1.parquet",
            bindings["feature_store_sha256"]["biomedclip"],
        ),
        "efficientnet_b0_sha256": (
            root / "artifacts" / "embeddings" / "phase5" / "efficientnet_b0_v1.parquet",
            bindings["feature_store_sha256"]["efficientnet_b0"],
        ),
    }
    observed: dict[str, str] = {}
    for name, (path, expected) in checks.items():
        value = sha256_file(path)
        if value != expected:
            raise RuntimeError(f"Phase 7 frozen input binding changed: {path}")
        observed[name] = value
    if sklearn.__version__ != "1.5.2":
        raise RuntimeError(f"Frozen scikit-learn version is 1.5.2, observed {sklearn.__version__}.")
    if config["scope"]["external_datasets_allowed"]:
        raise RuntimeError("Phase 7 must keep external datasets sealed.")
    external = verify_external_seal(root)
    if external:
        raise RuntimeError(f"External-dataset quarantine failed: {external}")
    splits = pd.read_parquet(root / "splits" / "paper1_outer_inner_v2.parquet")
    outer = splits.loc[splits["partition_scope"].eq("outer")]
    if outer["partition_id"].nunique() != 15:
        raise RuntimeError("Frozen outer-partition count changed.")
    report = {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "created_utc": utc_now(),
        "status": "pass",
        "phase6_binding": phase6,
        "input_hashes": observed,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "outer_partitions": 15,
        "external_directories_opened": [],
        "perturbed_results_inspected_before_scope_freeze": False,
    }
    write_json(report, root / OUTPUT / "phase7_environment_gate_v1.json")
    return report


def run_phase7_predictions(
    root: Path,
    config: dict[str, Any],
    *,
    resume: bool = True,
    limit_representations: int | None = None,
) -> pd.DataFrame:
    output = root / OUTPUT
    chunk_root = output / "chunks"
    chunk_root.mkdir(parents=True, exist_ok=True)
    _ensure_case_registry(root)
    representations = list(config["representations"]["fixed_pipeline_atlas"])
    if limit_representations is not None:
        representations = representations[:limit_representations]
    splits = pd.read_parquet(root / "splits" / "paper1_outer_inner_v2.parquet")
    partitions = _outer_partitions(splits)
    stochastic = {
        str(key): [int(value) for value in values]
        for key, values in config["conditions"]["stochastic_replicates"].items()
    }
    store = FrozenConditionStore(root)
    for index, representation_id in enumerate(representations, start=1):
        chunk = chunk_root / f"{_safe_name(representation_id)}.parquet"
        metadata = chunk.with_suffix(".json")
        if resume and chunk.is_file() and metadata.is_file():
            _verify_prediction_chunk(root, chunk, metadata, config)
            print(
                f"[phase7] prediction representation {index}/{len(representations)} "
                f"resumed: {representation_id}",
                flush=True,
            )
            continue
        matrices = store.load_representation(representation_id)
        clean_key = ConditionKey(CLEAN_CONDITION, 1)
        if clean_key not in matrices:
            raise RuntimeError(f"Clean feature row missing: {representation_id}")
        frames: list[pd.DataFrame] = []
        for partition in partitions:
            test_cases = _partition_cases(splits, partition["partition_id"], "test")
            bundle_path = _bundle_path(root, representation_id, partition["partition_id"])
            bundle = joblib.load(bundle_path)
            _validate_bundle(bundle, representation_id, partition)
            processor = bundle["processors"][0]
            condition_keys = sorted(
                (key for key in matrices if key.condition_id != CLEAN_CONDITION),
                key=lambda item: (item.condition_id, item.replicate),
            )
            per_key_logits: dict[ConditionKey, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for key in condition_keys:
                matrix = matrices[key]
                selected = matrix.indices_for_cases(test_cases)
                features = processor.transform(matrix.values[selected])
                logits = decision_logits(bundle["estimator"], "l2_logistic", features)
                per_key_logits[key] = (
                    matrix.image_ids[selected],
                    matrix.case_ids[selected],
                    logits,
                )
                frames.append(
                    _prediction_frame(
                        bundle=bundle,
                        representation_id=representation_id,
                        condition_id=key.condition_id,
                        replicate=key.replicate,
                        image_case_ids=matrix.case_ids[selected],
                        image_logits=logits,
                    )
                )
            for condition_id, replicates in stochastic.items():
                keys = [ConditionKey(condition_id, replicate) for replicate in replicates]
                if not all(key in per_key_logits for key in keys):
                    continue
                image_ids = per_key_logits[keys[0]][0]
                image_cases = per_key_logits[keys[0]][1]
                for key in keys[1:]:
                    if not np.array_equal(per_key_logits[key][0], image_ids):
                        raise RuntimeError("Stochastic image-logit alignment failed.")
                    if not np.array_equal(per_key_logits[key][1], image_cases):
                        raise RuntimeError("Stochastic case-logit alignment failed.")
                mean_logits = np.mean(
                    np.stack([per_key_logits[key][2] for key in keys], axis=0),
                    axis=0,
                )
                frames.append(
                    _prediction_frame(
                        bundle=bundle,
                        representation_id=representation_id,
                        condition_id=condition_id,
                        replicate=0,
                        image_case_ids=image_cases,
                        image_logits=mean_logits,
                    )
                )
        prediction = _cast_case_predictions(pd.concat(frames, ignore_index=True))
        prediction.to_parquet(chunk, index=False)
        record = {
            "schema_version": 1,
            "analysis_version": ANALYSIS_VERSION,
            "created_utc": utc_now(),
            "representation_id": representation_id,
            "config_sha256": sha256_file(root / CONFIG_PATH),
            "phase6_artifact_index_sha256": config["bindings"]["phase6_artifact_index_sha256"],
            "rows": int(len(prediction)),
            "prediction_sha256": sha256_file(chunk),
            "condition_count": int(prediction["condition_id"].nunique()),
            "partition_count": int(prediction["partition_id"].nunique()),
        }
        write_json(record, metadata)
        del matrices, frames, prediction
        print(
            f"[phase7] prediction representation {index}/{len(representations)} "
            f"completed: {representation_id}",
            flush=True,
        )
    chunks = [
        chunk_root / f"{_safe_name(representation_id)}.parquet"
        for representation_id in representations
    ]
    if len(chunks) != len(config["representations"]["fixed_pipeline_atlas"]):
        return pd.concat([pd.read_parquet(path) for path in chunks], ignore_index=True)
    predictions = _cast_case_predictions(
        pd.concat([pd.read_parquet(path) for path in chunks], ignore_index=True)
    )
    chunk_registry = [
        json.loads(
            (chunk_root / f"{_safe_name(representation_id)}.json").read_text(encoding="utf-8")
        )
        for representation_id in representations
    ]
    _validate_prediction_registry(predictions, config)
    predictions.to_parquet(output / "case_predictions_perturbed_v1.parquet", index=False)
    write_json(
        {
            "schema_version": 1,
            "analysis_version": ANALYSIS_VERSION,
            "created_utc": utc_now(),
            "status": "pass",
            "read_audit": store.read_audit,
            "feature_store_read_audit_current_process": store.read_audit,
            "chunk_registry": chunk_registry,
            "verified_representation_chunks": int(len(chunk_registry)),
            "representations": int(predictions["representation_id"].nunique()),
            "partitions": int(predictions["partition_id"].nunique()),
            "rows": int(len(predictions)),
            "external_directories_opened": [],
        },
        output / "fixed_pipeline_application_audit_v1.json",
    )
    return predictions


def finalize_phase7(
    root: Path,
    config: dict[str, Any],
    predictions: pd.DataFrame | None = None,
) -> dict[str, Any]:
    output = root / OUTPUT
    if predictions is None:
        predictions = pd.read_parquet(output / "case_predictions_perturbed_v1.parquet")
    clean = pd.read_parquet(root / PHASE6_OUTPUT / "case_predictions_clean_v1.parquet")
    clean = clean.loc[
        clean["probe_id"].eq("l2_logistic")
        & clean["representation_id"].isin(config["representations"]["fixed_pipeline_atlas"])
    ].copy()
    analysis_predictions = _analysis_prediction_rows(predictions, config)
    drift = _prediction_drift_registry(clean, analysis_predictions)
    drift.to_parquet(output / "paired_prediction_drift_v1.parquet", index=False)

    metric_rows: list[dict[str, Any]] = []
    selective_rows: list[dict[str, Any]] = []
    group_keys = [
        "partition_id",
        "representation_id",
        "probe_id",
        "condition_id",
    ]
    for _, frame in analysis_predictions.groupby(group_keys, sort=True, observed=True):
        metric_rows.extend(prediction_metric_rows(frame))
        selective_rows.extend(selective_metric_rows(frame))
    prediction_metrics = pd.DataFrame(metric_rows)
    prediction_metrics = _append_drift_metric_rows(prediction_metrics, drift)
    prediction_metrics.to_parquet(
        output / "prediction_metrics_perturbed_v1.parquet",
        index=False,
    )
    selective_metrics = pd.DataFrame(selective_rows)
    selective_metrics.to_parquet(
        output / "selective_metrics_perturbed_v1.parquet",
        index=False,
    )
    repeat = repeat_summary(analysis_predictions)
    repeat["analysis_version"] = ANALYSIS_VERSION
    repeat.to_csv(output / "repeat_summary_perturbed_v1.csv", index=False)

    severity = _severity_response(drift, repeat, config)
    severity.to_csv(output / "severity_response_v1.csv", index=False)
    subgroup = _subgroup_metrics(root, drift, config)
    subgroup.to_parquet(output / "subgroup_metrics_v1.parquet", index=False)

    stability = _feature_stability_atlas(root, config)
    stability.to_parquet(output / "feature_stability_v1.parquet", index=False)
    association = _stability_prediction_association(stability, drift)
    association.to_csv(
        output / "stability_prediction_association_v1.csv",
        index=False,
    )

    baseline_predictions, baseline_registry, baseline_summary = run_stability_filtered_baseline(
        root, config
    )
    baseline_predictions.to_parquet(
        output / "stability_filtered_radiomics_predictions_v1.parquet",
        index=False,
    )
    baseline_registry.to_csv(
        output / "stability_filtered_radiomics_registry_v1.csv",
        index=False,
    )
    baseline_summary.to_csv(
        output / "stability_filtered_radiomics_summary_v1.csv",
        index=False,
    )

    bootstrap, inference = _confirmatory_inference(root, clean, drift, config)
    bootstrap.to_parquet(output / "bootstrap_estimates_v1.parquet", index=False)
    inference.to_parquet(output / "confirmatory_inference_v1.parquet", index=False)
    coverage = _coverage_audit(predictions, analysis_predictions, inference, config)
    write_json(coverage, output / "phase7_coverage_audit_v1.json")

    ready = {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "created_utc": utc_now(),
        "status": "pass",
        "phase7_gate_passed": bool(
            coverage["status"] == "pass"
            and inference["status"].eq("estimable").all()
            and len(inference) == 3
        ),
        "phase8_device_analysis_authorized": bool(
            coverage["status"] == "pass"
            and inference["status"].eq("estimable").all()
            and len(inference) == 3
        ),
        "external_datasets_opened": [],
        "predictions": {
            "rows": int(len(predictions)),
            "representations": int(predictions["representation_id"].nunique()),
            "conditions": int(predictions["condition_id"].nunique()),
            "sha256": sha256_file(output / "case_predictions_perturbed_v1.parquet"),
        },
        "analysis_prediction_rows": int(len(analysis_predictions)),
        "paired_drift_rows": int(len(drift)),
        "feature_stability_rows": int(len(stability)),
        "stability_filtered_baseline": {
            "prediction_rows": int(len(baseline_predictions)),
            "registry_rows": int(len(baseline_registry)),
            "estimable_outer_partitions": int(
                baseline_registry.loc[
                    baseline_registry["scope"].eq("outer_final") & baseline_registry["estimable"],
                    "partition_id",
                ].nunique()
            ),
        },
        "bootstrap_rows": int(len(bootstrap)),
        "confirmatory_rows": int(len(inference)),
        "confirmatory_successes": inference.loc[
            inference["confirmatory_success"].fillna(False), "hypothesis_id"
        ].tolist(),
        "unresolved_issues": [],
    }
    write_json(ready, output / "phase7_reliability_data_ready_v1.json")
    return ready


def run_phase7(
    root: Path,
    *,
    resume: bool = True,
    predictions_only: bool = False,
    analysis_only: bool = False,
    limit_representations: int | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    config = load_phase7_config(root)
    preflight = validate_phase7_preflight(root, config)
    predictions: pd.DataFrame | None
    if analysis_only:
        predictions = pd.read_parquet(root / OUTPUT / "case_predictions_perturbed_v1.parquet")
    else:
        predictions = run_phase7_predictions(
            root,
            config,
            resume=resume,
            limit_representations=limit_representations,
        )
    if predictions_only or limit_representations is not None:
        return {
            "status": "prediction_stage_complete",
            "preflight": preflight,
            "elapsed_seconds": time.perf_counter() - started,
            "rows": int(len(predictions)),
        }
    ready = finalize_phase7(root, config, predictions)
    ready["elapsed_seconds"] = time.perf_counter() - started
    return ready


def _prediction_frame(
    *,
    bundle: dict[str, Any],
    representation_id: str,
    condition_id: str,
    replicate: int,
    image_case_ids: np.ndarray,
    image_logits: np.ndarray,
) -> pd.DataFrame:
    case_ids, case_logits, view_counts = aggregate_case_logits(
        image_case_ids,
        image_logits,
    )
    probability = bundle["calibrator"].predict(case_logits)
    threshold = float(bundle["source_fixed_threshold"])
    label_lookup = _case_label_lookup(bundle)
    return pd.DataFrame(
        {
            "schema_version": np.int16(1),
            "analysis_version": ANALYSIS_VERSION,
            "partition_id": str(bundle["partition"]["partition_id"]),
            "repeat_id": str(bundle["partition"]["repeat_id"]),
            "outer_fold": np.int8(bundle["partition"]["outer_fold"]),
            "case_id": case_ids.astype(np.int32),
            "representation_id": representation_id,
            "probe_id": "l2_logistic",
            "condition_id": condition_id,
            "replicate": np.int8(replicate),
            "pathology_true": [
                "malignant" if label_lookup[int(case_id)] else "benign" for case_id in case_ids
            ],
            "case_logit": case_logits.astype(np.float64),
            "calibrated_probability": probability.astype(np.float64),
            "source_fixed_threshold": np.float64(threshold),
            "predicted_label": (probability >= threshold).astype(np.int8),
            "predictive_entropy": predictive_entropy(probability),
            "valid_case": True,
            "valid_image_count": view_counts.astype(np.int16),
            "invalid_reason": None,
        }
    )


def _case_label_lookup(bundle: dict[str, Any]) -> dict[int, int]:
    # Labels are invariant across partitions; the canonical case registry is loaded lazily.
    root = Path(bundle.get("_root", "."))
    del root
    # The bundle already contains only training labels, so canonical labels are injected by
    # the module-level registry populated by _partition_cases.
    return _LABEL_BY_CASE


_LABEL_BY_CASE: dict[int, int] = {}


def _ensure_case_registry(root: Path) -> pd.DataFrame:
    cases = pd.read_parquet(root / "data" / "manifests" / "busbra_cases_v1.parquet")
    global _LABEL_BY_CASE
    _LABEL_BY_CASE = {
        int(row.case_id): int(str(row.pathology) == "malignant")
        for row in cases.itertuples(index=False)
    }
    return cases


def _outer_partitions(splits: pd.DataFrame) -> list[dict[str, Any]]:
    table = (
        splits.loc[splits["partition_scope"].eq("outer")][
            ["partition_id", "repeat_id", "repeat_kind", "outer_fold"]
        ]
        .drop_duplicates()
        .sort_values(["repeat_id", "outer_fold"], kind="stable")
    )
    return [row._asdict() for row in table.itertuples(index=False)]


def _partition_cases(
    splits: pd.DataFrame,
    partition_id: str,
    role: str,
) -> tuple[int, ...]:
    values = splits.loc[
        splits["partition_id"].eq(partition_id) & splits["role"].eq(role),
        "case_id",
    ]
    return tuple(sorted(values.astype(int).unique().tolist()))


def _bundle_path(root: Path, representation_id: str, partition_id: str) -> Path:
    return (
        root
        / "artifacts"
        / "models"
        / "phase6"
        / f"{_safe_name(representation_id)}__l2_logistic"
        / f"{partition_id}.joblib"
    )


def _validate_bundle(
    bundle: dict[str, Any],
    representation_id: str,
    partition: dict[str, Any],
) -> None:
    if bundle["analysis_version"] != "phase6_clean_nested_v1":
        raise RuntimeError("Saved model analysis version changed.")
    if bundle["config"]["representation_id"] != representation_id:
        raise RuntimeError("Saved model representation changed.")
    if bundle["config"]["probe_id"] != "l2_logistic":
        raise RuntimeError("Phase 7 fixed atlas requires the common L2 probe.")
    if bundle["partition"]["partition_id"] != partition["partition_id"]:
        raise RuntimeError("Saved model partition changed.")
    if len(bundle["processors"]) != 1:
        raise RuntimeError("Individual fixed pipeline must have one processor.")


def _verify_prediction_chunk(
    root: Path,
    chunk: Path,
    metadata: Path,
    config: dict[str, Any],
) -> None:
    record = json.loads(metadata.read_text(encoding="utf-8"))
    if record["analysis_version"] != ANALYSIS_VERSION:
        raise RuntimeError(f"Resume analysis version mismatch: {metadata}")
    if record["config_sha256"] != sha256_file(root / CONFIG_PATH):
        raise RuntimeError(f"Resume Phase 7 config mismatch: {metadata}")
    if record["phase6_artifact_index_sha256"] != config["bindings"]["phase6_artifact_index_sha256"]:
        raise RuntimeError(f"Resume Phase 6 binding mismatch: {metadata}")
    if record["prediction_sha256"] != sha256_file(chunk):
        raise RuntimeError(f"Resume prediction hash mismatch: {chunk}")


def _cast_case_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    order = [
        "schema_version",
        "analysis_version",
        "partition_id",
        "repeat_id",
        "outer_fold",
        "case_id",
        "representation_id",
        "probe_id",
        "condition_id",
        "replicate",
        "pathology_true",
        "case_logit",
        "calibrated_probability",
        "source_fixed_threshold",
        "predicted_label",
        "predictive_entropy",
        "valid_case",
        "valid_image_count",
        "invalid_reason",
    ]
    output = frame[order].copy()
    output["schema_version"] = output["schema_version"].astype("int16")
    output["outer_fold"] = output["outer_fold"].astype("int8")
    output["case_id"] = output["case_id"].astype("int32")
    output["replicate"] = output["replicate"].astype("int8")
    output["predicted_label"] = output["predicted_label"].astype("int8")
    output["valid_case"] = output["valid_case"].astype(bool)
    output["valid_image_count"] = output["valid_image_count"].astype("int16")
    return output


def _validate_prediction_registry(
    predictions: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    primary_key = [
        "partition_id",
        "case_id",
        "representation_id",
        "probe_id",
        "condition_id",
        "replicate",
    ]
    if predictions.duplicated(primary_key).any():
        raise RuntimeError("Phase 7 case-prediction primary key is not unique.")
    if predictions["partition_id"].nunique() != 15:
        raise RuntimeError("Phase 7 prediction partition coverage is incomplete.")
    if predictions["representation_id"].nunique() != len(
        config["representations"]["fixed_pipeline_atlas"]
    ):
        raise RuntimeError("Phase 7 prediction representation coverage is incomplete.")
    if set(predictions["probe_id"]) != {"l2_logistic"}:
        raise RuntimeError("Unexpected probe entered the fixed-pipeline atlas.")
    if not predictions["valid_case"].all():
        raise RuntimeError("Frozen Phase 5 coverage should yield valid Phase 7 cases.")


def _analysis_prediction_rows(
    predictions: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    stochastic = set(config["conditions"]["stochastic_replicates"])
    mask = (predictions["condition_id"].isin(stochastic) & predictions["replicate"].eq(0)) | (
        ~predictions["condition_id"].isin(stochastic) & predictions["replicate"].eq(1)
    )
    output = predictions.loc[mask].copy()
    key = [
        "partition_id",
        "case_id",
        "representation_id",
        "probe_id",
        "condition_id",
    ]
    if output.duplicated(key).any():
        raise RuntimeError("Phase 7 analysis prediction rows are not unique.")
    return output


def _prediction_drift_registry(
    clean: pd.DataFrame,
    perturbed: pd.DataFrame,
) -> pd.DataFrame:
    keys = [
        "partition_id",
        "repeat_id",
        "outer_fold",
        "case_id",
        "representation_id",
        "probe_id",
    ]
    clean_columns = [
        *keys,
        "pathology_true",
        "calibrated_probability",
        "predicted_label",
    ]
    left = clean[clean_columns].rename(
        columns={
            "calibrated_probability": "clean_probability",
            "predicted_label": "clean_predicted_label",
        }
    )
    right = perturbed[
        [
            *keys,
            "condition_id",
            "replicate",
            "calibrated_probability",
            "predicted_label",
            "source_fixed_threshold",
        ]
    ].rename(
        columns={
            "calibrated_probability": "perturbed_probability",
            "predicted_label": "perturbed_predicted_label",
        }
    )
    output = right.merge(left, on=keys, how="inner", validate="many_to_one")
    output["absolute_probability_drift"] = np.abs(
        output["perturbed_probability"] - output["clean_probability"]
    )
    output["prediction_flip"] = (
        output["perturbed_predicted_label"] != output["clean_predicted_label"]
    )
    output["clean_brier_loss"] = (
        output["clean_probability"] - output["pathology_true"].eq("malignant")
    ) ** 2
    output["perturbed_brier_loss"] = (
        output["perturbed_probability"] - output["pathology_true"].eq("malignant")
    ) ** 2
    output["brier_change"] = output["perturbed_brier_loss"] - output["clean_brier_loss"]
    output.insert(0, "schema_version", np.int16(1))
    output.insert(1, "analysis_version", ANALYSIS_VERSION)
    return output.sort_values(
        ["representation_id", "condition_id", "repeat_id", "case_id"],
        kind="stable",
    ).reset_index(drop=True)


def _append_drift_metric_rows(
    metrics: pd.DataFrame,
    drift: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    keys = [
        "partition_id",
        "repeat_id",
        "outer_fold",
        "representation_id",
        "probe_id",
        "condition_id",
    ]
    for key, frame in drift.groupby(keys, sort=True, observed=True):
        y = frame["pathology_true"].eq("malignant")
        base = {
            "schema_version": np.int16(1),
            "analysis_domain": "repeated_outer",
            "repeat_id": key[1],
            "outer_fold": np.int8(key[2]),
            "held_out_device": None,
            "representation_id": key[3],
            "probe_id": key[4],
            "condition_id": key[5],
            "n_cases": np.int32(len(frame)),
            "n_positive": np.int32(y.sum()),
            "n_negative": np.int32((~y).sum()),
            "threshold_source": "outer_training_inner_oof_target_sensitivity_0.95",
            "status": "estimable",
            "reason": None,
        }
        for metric_id, value in (
            ("mean_absolute_probability_drift", frame["absolute_probability_drift"].mean()),
            ("brier_score_change", frame["brier_change"].mean()),
            ("prediction_flip_rate", frame["prediction_flip"].mean()),
        ):
            rows.append({**base, "metric_id": metric_id, "estimate": float(value)})
    return pd.concat([metrics, pd.DataFrame(rows)], ignore_index=True)


def _severity_response(
    drift: pd.DataFrame,
    repeat: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    drift_summary = (
        drift.groupby(
            ["repeat_id", "representation_id", "condition_id"],
            sort=True,
            observed=True,
        )
        .agg(
            mean_absolute_probability_drift=("absolute_probability_drift", "mean"),
            brier_score_change=("brier_change", "mean"),
            prediction_flip_rate=("prediction_flip", "mean"),
            n_cases=("case_id", "size"),
        )
        .reset_index()
    )
    metrics = repeat.pivot_table(
        index=["repeat_id", "representation_id", "condition_id"],
        columns="metric_id",
        values="estimate",
        aggfunc="first",
    ).reset_index()
    output = drift_summary.merge(
        metrics,
        on=["repeat_id", "representation_id", "condition_id"],
        how="left",
        validate="one_to_one",
    )
    output["condition_family"] = output["condition_id"].map(_condition_family)
    output["severity_value"] = output["condition_id"].map(_severity_value)
    output["condition_role"] = np.where(
        output["condition_id"].isin(config["conditions"]["negative_controls"]),
        "negative_control",
        np.where(
            output["condition_id"].isin(
                config["conditions"]["radiomics_preprocessing_sensitivities"]
            ),
            "preprocessing_sensitivity",
            "plausible_perturbation",
        ),
    )
    output.insert(0, "analysis_version", ANALYSIS_VERSION)
    return output


def _subgroup_metrics(
    root: Path,
    drift: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    cases = _ensure_case_registry(root)
    quartiles = pd.qcut(
        cases["lesion_area_fraction_median"],
        q=4,
        labels=["Q1_smallest", "Q2", "Q3", "Q4_largest"],
        duplicates="drop",
    )
    registry = cases[["case_id", "pathology", "border_touching_any", "view_count"]].copy()
    registry["relative_lesion_area_quartile"] = quartiles.astype(str)
    registry["border_touching"] = np.where(
        registry["border_touching_any"],
        "yes",
        "no",
    )
    registry["view_count_band"] = np.where(
        registry["view_count"].eq(1),
        "single_image",
        "multiple_images",
    )
    selected = drift.loc[
        drift["representation_id"].isin(PRIMARY_REPRESENTATIONS)
        & drift["condition_id"].isin(config["subgroups"]["contrasts"])
    ].merge(registry, on="case_id", how="left", validate="many_to_one")
    rows: list[dict[str, Any]] = []
    minimum_total = int(config["subgroups"]["minimum_total_cases"])
    minimum_class = int(config["subgroups"]["minimum_cases_per_class"])
    for variable in config["subgroups"]["variables"]:
        keys = [
            "partition_id",
            "representation_id",
            "condition_id",
            variable,
        ]
        for key, frame in selected.groupby(keys, sort=True, observed=True):
            positive = int(frame["pathology_true"].eq("malignant").sum())
            negative = int(frame["pathology_true"].eq("benign").sum())
            permitted = (
                len(frame) >= minimum_total
                and positive >= minimum_class
                and negative >= minimum_class
            )
            rows.append(
                {
                    "schema_version": np.int16(1),
                    "partition_id": key[0],
                    "representation_id": key[1],
                    "condition_id": key[2],
                    "subgroup_variable": variable,
                    "subgroup_level": str(key[3]),
                    "metric_id": "mean_absolute_probability_drift",
                    "estimate": float(frame["absolute_probability_drift"].mean()),
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "raw_p_value": np.nan,
                    "bh_adjusted_p_value": np.nan,
                    "n_cases": np.int32(len(frame)),
                    "n_positive": np.int32(positive),
                    "n_negative": np.int32(negative),
                    "inference_permitted": bool(permitted),
                    "status": "descriptive_estimable",
                }
            )
    return pd.DataFrame(rows)


def _feature_stability_atlas(
    root: Path,
    config: dict[str, Any],
) -> pd.DataFrame:
    _ensure_case_registry(root)
    store = FrozenConditionStore(root)
    stochastic = {
        str(key): [int(value) for value in values]
        for key, values in config["conditions"]["stochastic_replicates"].items()
    }
    splits = pd.read_parquet(root / "splits" / "paper1_outer_inner_v2.parquet")
    all_cases = tuple(sorted(_LABEL_BY_CASE))
    rows: list[dict[str, Any]] = []
    for representation_id in config["representations"]["feature_stability_atlas"]:
        matrices = store.load_representation(representation_id)
        clean = matrices[ConditionKey(CLEAN_CONDITION, 1)]
        analysis = dict(analysis_matrices(matrices, stochastic))
        for key in sorted(analysis, key=lambda item: (item.condition_id, item.replicate)):
            rows.extend(
                _stability_rows(
                    partition_id="cohort_descriptive",
                    representation_id=representation_id,
                    condition_id=key.condition_id,
                    clean=clean,
                    perturbed=analysis[key],
                    case_ids=all_cases,
                    selected_indices=None,
                    geometry=key.condition_id in {H1_CONDITION, H2_CONDITION, *NEGATIVE_CONTROLS},
                )
            )
        for partition in _outer_partitions(splits):
            train_cases = _partition_cases(splits, partition["partition_id"], "train")
            bundle = joblib.load(_bundle_path(root, representation_id, partition["partition_id"]))
            selected_indices = bundle["processors"][0].selected_indices
            for condition_id in (H1_CONDITION, H2_CONDITION):
                key = ConditionKey(
                    condition_id,
                    0 if condition_id in stochastic else 1,
                )
                rows.extend(
                    _stability_rows(
                        partition_id=partition["partition_id"],
                        representation_id=representation_id,
                        condition_id=condition_id,
                        clean=clean,
                        perturbed=analysis[key],
                        case_ids=train_cases,
                        selected_indices=selected_indices,
                        geometry=True,
                    )
                )
        del matrices, analysis
    return pd.DataFrame(rows)


def _stability_rows(
    *,
    partition_id: str,
    representation_id: str,
    condition_id: str,
    clean: Any,
    perturbed: Any,
    case_ids: Iterable[int],
    selected_indices: np.ndarray | None,
    geometry: bool,
) -> list[dict[str, Any]]:
    observed, clean_values = case_mean_matrix(clean, case_ids)
    other, perturbed_values = case_mean_matrix(perturbed, case_ids)
    if not np.array_equal(observed, other):
        raise RuntimeError("Feature-stability case alignment failed.")
    feature_names = np.asarray(clean.feature_names, dtype=object)
    if selected_indices is not None:
        clean_values = clean_values[:, selected_indices]
        perturbed_values = perturbed_values[:, selected_indices]
        feature_names = feature_names[selected_indices]
    ccc = lin_ccc_columns(clean_values, perturbed_values)
    spearman = spearman_columns(clean_values, perturbed_values)
    icc = icc_a1_columns(np.stack([clean_values, perturbed_values], axis=1))
    iqr = np.subtract(*np.percentile(clean_values, [75, 25], axis=0))
    absolute_drift = np.abs(perturbed_values - clean_values)
    standardized = np.divide(
        absolute_drift,
        iqr,
        out=np.full_like(absolute_drift, np.nan),
        where=iqr > 0,
    )
    median_drift = np.nanmedian(standardized, axis=0)
    rows: list[dict[str, Any]] = []
    base = {
        "schema_version": np.int16(1),
        "partition_id": partition_id,
        "representation_id": representation_id,
        "condition_id": condition_id,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "n_cases": np.int32(len(observed)),
        "valid_fraction": 1.0,
        "status": "estimable",
        "reason": None,
    }
    for index, name in enumerate(feature_names.tolist()):
        family = feature_family(str(name))
        for statistic_id, value in (
            ("lin_ccc", ccc[index]),
            ("spearman", spearman[index]),
            ("icc_a1", icc[index]),
            ("standardized_absolute_drift_median", median_drift[index]),
        ):
            rows.append(
                {
                    **base,
                    "feature_family": family,
                    "feature_id": str(name),
                    "statistic_id": statistic_id,
                    "estimate": float(value) if np.isfinite(value) else np.nan,
                }
            )
    valid = np.isfinite(ccc) & np.isfinite(icc)
    summary_values = {
        "median_lin_ccc": np.nanmedian(ccc),
        "median_icc_a1": np.nanmedian(icc),
        "stable_fraction_0.75": np.mean(valid & (ccc >= 0.75) & (icc >= 0.75)),
        "stable_fraction_0.90": np.mean(valid & (ccc >= 0.90) & (icc >= 0.90)),
        "standardized_absolute_drift_median": np.nanmedian(median_drift),
        "standardized_absolute_drift_worst_decile": np.nanpercentile(
            median_drift,
            90,
        ),
    }
    if clean.kind == "embedding":
        summary_values.update(
            {
                "per_case_cosine_distance_mean": np.nanmean(
                    cosine_distance_rows(clean_values, perturbed_values)
                ),
                "per_case_normalized_l2_distance_mean": np.nanmean(
                    normalized_l2_rows(clean_values, perturbed_values)
                ),
            }
        )
        if geometry:
            summary_values["centered_linear_cka_biased"] = centered_linear_cka(
                clean_values,
                perturbed_values,
            )
            summary_values["cosine_knn_overlap_k10"] = cosine_knn_overlap(
                clean_values,
                perturbed_values,
                k=10,
            )
    for statistic_id, value in summary_values.items():
        rows.append(
            {
                **base,
                "feature_family": clean.kind,
                "feature_id": "__representation__",
                "statistic_id": statistic_id,
                "estimate": float(value) if np.isfinite(value) else np.nan,
            }
        )
    return rows


def _stability_prediction_association(
    stability: pd.DataFrame,
    drift: pd.DataFrame,
) -> pd.DataFrame:
    training = stability.loc[
        stability["partition_id"].ne("cohort_descriptive")
        & stability["feature_id"].eq("__representation__")
        & stability["statistic_id"].eq("median_lin_ccc")
    ][
        [
            "partition_id",
            "representation_id",
            "condition_id",
            "estimate",
        ]
    ].rename(columns={"estimate": "training_median_lin_ccc"})
    prediction = (
        drift.loc[
            drift["representation_id"].isin(PRIMARY_REPRESENTATIONS)
            & drift["condition_id"].isin([H1_CONDITION, H2_CONDITION])
        ]
        .groupby(
            ["partition_id", "representation_id", "condition_id"],
            sort=True,
            observed=True,
        )["absolute_probability_drift"]
        .mean()
        .rename("outer_test_mean_absolute_probability_drift")
        .reset_index()
    )
    paired = training.merge(
        prediction,
        on=["partition_id", "representation_id", "condition_id"],
        validate="one_to_one",
    )
    paired.insert(0, "row_type", "partition_representation")
    summaries: list[dict[str, Any]] = []
    for condition_id, frame in paired.groupby("condition_id", sort=True, observed=True):
        correlation = spearmanr(
            frame["training_median_lin_ccc"],
            frame["outer_test_mean_absolute_probability_drift"],
        ).statistic
        summaries.append(
            {
                "row_type": "condition_summary",
                "partition_id": None,
                "representation_id": None,
                "condition_id": condition_id,
                "training_median_lin_ccc": np.nan,
                "outer_test_mean_absolute_probability_drift": np.nan,
                "spearman_stability_vs_drift": float(correlation),
                "n_pairs": int(len(frame)),
            }
        )
    paired["spearman_stability_vs_drift"] = np.nan
    paired["n_pairs"] = np.nan
    return pd.concat([paired, pd.DataFrame(summaries)], ignore_index=True)


def _confirmatory_inference(
    root: Path,
    clean: pd.DataFrame,
    drift: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cases = _ensure_case_registry(root)
    strata_by_case = {
        int(row.case_id): f"{row.pathology}|{row.device}" for row in cases.itertuples(index=False)
    }
    estimands = pd.read_csv(root / "protocol" / "estimand_registry_v1.csv")
    estimands = estimands.loc[estimands["hypothesis_id"].isin(["H1", "H2", "H3"])]
    bootstrap_rows: list[dict[str, Any]] = []
    inference_rows: list[dict[str, Any]] = []
    raw_p_values: dict[str, float] = {}
    observed_effects: dict[str, float] = {}
    intervals: dict[str, tuple[float, float]] = {}
    n_cases_by_estimand: dict[str, int] = {}
    for row in estimands.itertuples(index=False):
        estimand_id = str(row.estimand_id)
        if row.hypothesis_id == "H1":
            case_frame = _drift_effect_frame(
                drift,
                H1_CONDITION,
                str(row.left_representation),
                str(row.right_representation),
            )
            effect_function = _mean_case_effect
        elif row.hypothesis_id == "H2":
            case_frame = _drift_effect_frame(
                drift,
                H2_CONDITION,
                str(row.left_representation),
                str(row.right_representation),
            )
            effect_function = _mean_case_effect
        else:
            case_frame = _clean_auc_frame(
                clean,
                str(row.left_representation),
                str(row.right_representation),
            )
            effect_function = _auc_effect
        case_ids = sorted(case_frame["case_id"].unique().tolist())
        if len(case_ids) != 1064:
            raise RuntimeError(
                f"Confirmatory paired-case coverage failed for {estimand_id}: {len(case_ids)}"
            )
        observed = float(effect_function(case_frame, np.asarray(case_ids, dtype=np.int32)))
        seed = _bootstrap_seed(
            int(config["confirmatory_inference"]["bootstrap_base_seed"]),
            estimand_id,
        )
        rng = np.random.default_rng(seed)
        groups: dict[str, np.ndarray] = {}
        for case_id in case_ids:
            groups.setdefault(strata_by_case[int(case_id)], []).append(int(case_id))
        groups = {key: np.asarray(values, dtype=np.int32) for key, values in sorted(groups.items())}
        draws = np.empty(
            int(config["confirmatory_inference"]["bootstrap_replicates"]),
            dtype=np.float64,
        )
        for bootstrap_id in range(1, len(draws) + 1):
            sampled = np.concatenate(
                [rng.choice(values, size=len(values), replace=True) for values in groups.values()]
            )
            value = float(effect_function(case_frame, sampled))
            draws[bootstrap_id - 1] = value
            bootstrap_rows.append(
                {
                    "schema_version": np.int16(1),
                    "estimand_id": estimand_id,
                    "bootstrap_id": np.int32(bootstrap_id),
                    "seed_uint32": np.uint32(seed),
                    "effect_estimate": value,
                    "valid": bool(np.isfinite(value)),
                    "invalid_reason": None if np.isfinite(value) else "unidentifiable_draw",
                }
            )
        null = float(row.null_boundary)
        valid_draws = draws[np.isfinite(draws)]
        raw_p = float((1 + np.sum(valid_draws <= null)) / (len(valid_draws) + 1))
        low, high = np.percentile(valid_draws, [2.5, 97.5])
        raw_p_values[estimand_id] = raw_p
        observed_effects[estimand_id] = observed
        intervals[estimand_id] = (float(low), float(high))
        n_cases_by_estimand[estimand_id] = len(case_ids)
    holm = _holm_adjust(raw_p_values)
    for row in estimands.itertuples(index=False):
        estimand_id = str(row.estimand_id)
        null = float(row.null_boundary)
        observed = observed_effects[estimand_id]
        adjusted = holm[estimand_id]
        beyond = bool(observed > null)
        reject = bool(adjusted < float(config["confirmatory_inference"]["alpha"]))
        inference_rows.append(
            {
                "schema_version": np.int16(1),
                "estimand_id": estimand_id,
                "hypothesis_id": str(row.hypothesis_id),
                "effect_estimate": observed,
                "null_boundary": null,
                "ci_low": intervals[estimand_id][0],
                "ci_high": intervals[estimand_id][1],
                "raw_p_value": raw_p_values[estimand_id],
                "holm_adjusted_p_value": adjusted,
                "alpha": float(config["confirmatory_inference"]["alpha"]),
                "effect_beyond_boundary": beyond,
                "reject_null": reject,
                "confirmatory_success": bool(beyond and reject),
                "bootstrap_replicates": np.int32(
                    config["confirmatory_inference"]["bootstrap_replicates"]
                ),
                "n_cases": np.int32(n_cases_by_estimand[estimand_id]),
                "status": "estimable",
                "reason": None,
            }
        )
    return pd.DataFrame(bootstrap_rows), pd.DataFrame(inference_rows)


def _drift_effect_frame(
    drift: pd.DataFrame,
    condition_id: str,
    left_representation: str,
    right_representation: str,
) -> pd.DataFrame:
    selected = drift.loc[
        drift["condition_id"].eq(condition_id)
        & drift["representation_id"].isin([left_representation, right_representation])
    ][
        [
            "repeat_id",
            "case_id",
            "representation_id",
            "absolute_probability_drift",
        ]
    ]
    wide = selected.pivot(
        index=["repeat_id", "case_id"],
        columns="representation_id",
        values="absolute_probability_drift",
    ).reset_index()
    wide["case_effect"] = wide[left_representation] - wide[right_representation]
    if wide.isna().any().any() or len(wide) != 3 * 1064:
        raise RuntimeError(f"Paired drift frame is incomplete for {condition_id}.")
    return wide[["repeat_id", "case_id", "case_effect"]]


def _clean_auc_frame(
    clean: pd.DataFrame,
    left_representation: str,
    right_representation: str,
) -> pd.DataFrame:
    selected = clean.loc[
        clean["representation_id"].isin([left_representation, right_representation])
    ][
        [
            "repeat_id",
            "case_id",
            "pathology_true",
            "representation_id",
            "calibrated_probability",
        ]
    ]
    wide = selected.pivot(
        index=["repeat_id", "case_id", "pathology_true"],
        columns="representation_id",
        values="calibrated_probability",
    ).reset_index()
    if wide.isna().any().any() or len(wide) != 3 * 1064:
        raise RuntimeError("Clean H3 paired frame is incomplete.")
    return wide.rename(
        columns={
            left_representation: "left_probability",
            right_representation: "right_probability",
        }
    )


def _mean_case_effect(frame: pd.DataFrame, sampled_case_ids: np.ndarray) -> float:
    effects = frame.pivot(
        index="case_id",
        columns="repeat_id",
        values="case_effect",
    )
    sampled = effects.loc[sampled_case_ids].to_numpy(dtype=np.float64)
    return float(np.mean(np.mean(sampled, axis=0)))


def _auc_effect(frame: pd.DataFrame, sampled_case_ids: np.ndarray) -> float:
    values: list[float] = []
    indexed = {
        repeat_id: part.set_index("case_id")
        for repeat_id, part in frame.groupby("repeat_id", sort=True, observed=True)
    }
    for part in indexed.values():
        sampled = part.loc[sampled_case_ids]
        y = sampled["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
        left = roc_auc_score(y, sampled["left_probability"])
        right = roc_auc_score(y, sampled["right_probability"])
        values.append(float(left - right))
    return float(np.mean(values))


def _bootstrap_seed(base_seed: int, estimand_id: str) -> int:
    material = f"{base_seed}|{estimand_id}|bootstrap".encode("utf-8")
    return int(hashlib.sha256(material).hexdigest()[:8], 16)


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


def _coverage_audit(
    predictions: pd.DataFrame,
    analysis: pd.DataFrame,
    inference: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    primary = analysis.loc[
        analysis["representation_id"].isin(PRIMARY_REPRESENTATIONS)
        & analysis["condition_id"].isin([H1_CONDITION, H2_CONDITION])
    ]
    partition = (
        primary.groupby(
            ["partition_id", "representation_id", "condition_id"],
            sort=True,
            observed=True,
        )
        .agg(cases=("case_id", "size"), valid_cases=("valid_case", "sum"))
        .reset_index()
    )
    partition["valid_fraction"] = partition["valid_cases"] / partition["cases"]
    overall = (
        primary.groupby(
            ["representation_id", "condition_id"],
            sort=True,
            observed=True,
        )
        .agg(cases=("case_id", "size"), valid_cases=("valid_case", "sum"))
        .reset_index()
    )
    overall["valid_fraction"] = overall["valid_cases"] / overall["cases"]
    passed = bool(
        partition["valid_fraction"]
        .ge(config["coverage_gates"]["confirmatory_partition_valid_fraction"])
        .all()
        and overall["valid_fraction"]
        .ge(config["coverage_gates"]["confirmatory_overall_valid_fraction"])
        .all()
        and inference["status"].eq("estimable").all()
    )
    return {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "created_utc": utc_now(),
        "status": "pass" if passed else "fail",
        "prediction_rows": int(len(predictions)),
        "analysis_rows": int(len(analysis)),
        "primary_partition_groups": int(len(partition)),
        "minimum_partition_valid_fraction": float(partition["valid_fraction"].min()),
        "minimum_overall_valid_fraction": float(overall["valid_fraction"].min()),
        "confirmatory_estimands": int(len(inference)),
        "external_directories_opened": [],
    }


def freeze_phase7(root: Path) -> dict[str, Any]:
    output = root / OUTPUT
    generated = sorted(
        path
        for path in output.rglob("*")
        if path.is_file() and "chunks" not in path.parts and path.suffix not in {".log", ".pid"}
    )
    sources = [
        root / CONFIG_PATH,
        root / "protocol" / "phase7_pre_analysis_clarification_v1.md",
        root / "src" / "bus_feature_reliability" / "phase7.py",
        root / "src" / "bus_feature_reliability" / "phase7_features.py",
        root / "src" / "bus_feature_reliability" / "phase7_stability_baseline.py",
        root / "scripts" / "run_phase7.py",
        root / "scripts" / "update_phase7_notebook.py",
        root / "tests" / "test_phase7_integrity.py",
        root / "notebooks" / "Do Stable Features Travel Study.ipynb",
        root / "phase-7-task.md",
        root / "README.md",
        root / "paper-1.md",
        root / "phase-6-task.md",
        root / "artifacts" / "provenance" / "phase6_source_evolution_v1.md",
    ]
    bound = [
        root / PHASE6_INDEX,
        root / "protocol" / "statistical_analysis_plan_v1.yaml",
        root / "protocol" / "estimand_registry_v1.csv",
        root / "splits" / "paper1_outer_inner_v2.parquet",
    ]
    phase6_snapshot = sorted(path for path in (root / PHASE6_SNAPSHOT).rglob("*") if path.is_file())
    records: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for category, paths in (
        ("generated_phase7_artifact", generated),
        ("phase7_code_protocol_test", sources),
        ("bound_frozen_input", bound),
        ("preserved_phase6_source_snapshot", phase6_snapshot),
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
    index_path = root / PHASE7_INDEX
    index_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(index_path, index=False, lineterminator="\n")
    digest = sha256_file(index_path)
    (root / PHASE7_SIDECAR).write_text(
        f"{digest}  {PHASE7_INDEX.as_posix()}\n",
        encoding="ascii",
    )
    return {
        "path": PHASE7_INDEX.as_posix(),
        "sha256": digest,
        "rows": int(len(table)),
        "source_rows": int((table["category"] == "phase7_code_protocol_test").sum()),
    }


def verify_existing_phase7(root: Path) -> dict[str, Any]:
    index_path = root / PHASE7_INDEX
    expected = (root / PHASE7_SIDECAR).read_text(encoding="ascii").split()[0]
    observed = sha256_file(index_path)
    if observed != expected:
        raise RuntimeError("Phase 7 artifact-index sidecar mismatch.")
    table = pd.read_csv(index_path)
    snapshot_count = 0
    for row in table.itertuples(index=False):
        relative = Path(str(row.path))
        if str(row.category) == "phase7_code_protocol_test":
            path = root / PHASE7_SOURCE_SNAPSHOT / relative
            snapshot_count += 1
        else:
            path = root / relative
        if not path.is_file() or path.stat().st_size != int(row.bytes):
            raise RuntimeError(f"Phase 7 indexed artifact missing or resized: {path}")
        if sha256_file(path) != str(row.sha256):
            raise RuntimeError(f"Phase 7 indexed artifact changed: {path}")
    if snapshot_count != 14:
        raise RuntimeError(f"Expected 14 preserved Phase 7 source rows, found {snapshot_count}.")
    ready = json.loads(
        (root / OUTPUT / "phase7_reliability_data_ready_v1.json").read_text(encoding="utf-8")
    )
    return {
        "status": "verified_existing_phase7",
        "phase7_gate_passed": bool(ready["phase7_gate_passed"]),
        "phase8_device_analysis_authorized": bool(ready["phase8_device_analysis_authorized"]),
        "artifact_index_sha256": observed,
        "verified_artifact_count": int(len(table)),
        "verified_snapshot_source_count": snapshot_count,
        "unresolved_issues": ready["unresolved_issues"],
    }


def _condition_family(condition_id: str) -> str:
    prefixes = {
        "relative_erosion": "contour",
        "relative_dilation": "contour",
        "signed_distance_boundary_jitter": "contour",
        "translated_mask": "negative_control",
        "gamma": "appearance",
        "contrast_about_median": "appearance",
        "multiplicative_speckle": "appearance",
        "gaussian_blur": "appearance",
        "jpeg_quality": "appearance",
        "resize_interpolation": "preprocessing",
        "lesion_centered_crop": "preprocessing",
        "zero_outside_lesion": "preprocessing",
        "radiomics_bin_width": "preprocessing",
        "synthetic_corner_overlay": "negative_control",
    }
    for prefix, family in prefixes.items():
        if condition_id.startswith(prefix):
            return family
    return "other"


def _severity_value(condition_id: str) -> float:
    replacements = {
        "gamma_": "",
        "contrast_about_median_": "",
        "gaussian_blur_sigma_": "",
        "jpeg_quality_": "",
        "relative_erosion_": "",
        "relative_dilation_": "",
        "signed_distance_boundary_jitter_": "",
        "lesion_centered_crop_margin_": "",
        "multiplicative_speckle_sigma_": "",
    }
    value = condition_id
    for prefix, replacement in replacements.items():
        if value.startswith(prefix):
            value = value.replace(prefix, replacement, 1)
            break
    value = value.replace("_req", "").replace("px", "").replace("quality_", "")
    try:
        return float(value)
    except ValueError:
        return np.nan


def _safe_name(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_" for character in value
    )
