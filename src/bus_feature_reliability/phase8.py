"""Phase 8 BUS-BRA device-held-out transport and shortcut analysis."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from scipy.stats import spearmanr

from bus_feature_reliability.phase3 import verify_external_seal
from bus_feature_reliability.phase5_common import sha256_file, utc_now, write_json
from bus_feature_reliability.phase7 import verify_existing_phase7
from bus_feature_reliability.phase7_features import FrozenConditionStore
from bus_feature_reliability.phase8_metrics import (
    adverse_degradation,
    binary_device_metrics,
    bootstrap_device_decoding,
    bootstrap_device_metrics,
    internal_repeat_metrics,
    repeated_device_decoding_balanced_accuracy,
)
from bus_feature_reliability.phase8_training import (
    ANALYSIS_VERSION,
    build_device_holdout_splits,
    fit_device_decoder,
    fit_representation_device_holdouts,
)


CONFIG_PATH = Path("configs") / "phase8_device_transport.yaml"
OUTPUT = Path("artifacts") / "results" / "phase8"
MODEL_OUTPUT = Path("artifacts") / "models" / "phase8"
PHASE7_INDEX = Path("artifacts") / "provenance" / "phase7_artifact_hashes_v1.csv"
PHASE7_SNAPSHOT = Path("artifacts") / "provenance" / "phase7_source_snapshot_v1"
PHASE8_INDEX = Path("artifacts") / "provenance" / "phase8_artifact_hashes_v1.csv"
PHASE8_SIDECAR = PHASE8_INDEX.with_suffix(".sha256")
PHASE8_SOURCE_SNAPSHOT = Path("artifacts") / "provenance" / "phase8_source_snapshot_v1"


def load_phase8_config(root: Path) -> dict[str, Any]:
    config = yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))
    if config["analysis_version"] != ANALYSIS_VERSION:
        raise RuntimeError("Unexpected Phase 8 analysis version.")
    return config


def validate_phase8_preflight(
    root: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Verify frozen Phase 7 authorization and all direct Phase 8 bindings."""

    phase7 = verify_existing_phase7(root)
    if not phase7["phase7_gate_passed"] or not phase7["phase8_device_analysis_authorized"]:
        raise RuntimeError("The frozen Phase 7 gate does not authorize Phase 8.")
    if phase7["artifact_index_sha256"] != config["bindings"]["phase7_artifact_index_sha256"]:
        raise RuntimeError("Phase 8 is not bound to the frozen Phase 7 index.")
    bindings = {
        "case_manifest_sha256": root / "data" / "manifests" / "busbra_cases_v1.parquet",
        "split_sha256": root / "splits" / "paper1_outer_inner_v2.parquet",
        "statistical_analysis_plan_sha256": root / "protocol" / "statistical_analysis_plan_v1.yaml",
        "estimand_registry_sha256": root / "protocol" / "estimand_registry_v1.csv",
        "phase6_repeat_summary_sha256": root
        / "artifacts"
        / "results"
        / "phase6"
        / "repeat_summary_v1.csv",
        "phase6_clean_predictions_sha256": root
        / "artifacts"
        / "results"
        / "phase6"
        / "case_predictions_clean_v1.parquet",
    }
    observed: dict[str, str] = {}
    for key, path in bindings.items():
        digest = sha256_file(path)
        if digest != config["bindings"][key]:
            raise RuntimeError(f"Phase 8 frozen binding changed: {path}")
        observed[key] = digest
    feature_paths = {
        "radiomics_primary": root
        / "artifacts"
        / "features"
        / "phase5"
        / "radiomics_primary_v1.parquet",
        "dinov2": root / "artifacts" / "embeddings" / "phase5" / "dinov2_v1.parquet",
        "biomedclip": root / "artifacts" / "embeddings" / "phase5" / "biomedclip_v1.parquet",
        "efficientnet_b0": root
        / "artifacts"
        / "embeddings"
        / "phase5"
        / "efficientnet_b0_v1.parquet",
    }
    for key, path in feature_paths.items():
        digest = sha256_file(path)
        if digest != config["bindings"]["feature_store_sha256"][key]:
            raise RuntimeError(f"Phase 8 frozen feature store changed: {path}")
        observed[f"{key}_sha256"] = digest
    if sklearn.__version__ != "1.5.2":
        raise RuntimeError(f"Frozen scikit-learn version is 1.5.2, observed {sklearn.__version__}.")
    if config["scope"]["external_datasets_allowed"]:
        raise RuntimeError("Phase 8 must keep external datasets sealed.")
    if config["scope"]["device_as_malignancy_predictor_allowed"]:
        raise RuntimeError("Device labels may not enter a malignancy predictor.")
    if config["scope"]["target_device_features_for_training_allowed"]:
        raise RuntimeError("Target-device features may not enter holdout training.")
    external = verify_external_seal(root)
    if external:
        raise RuntimeError(f"External-dataset quarantine failed: {external}")
    cases = pd.read_parquet(root / "data" / "manifests" / "busbra_cases_v1.parquet")
    split_registry = build_device_holdout_splits(cases, config)
    if len(cases) != 1064 or cases["device"].nunique() != 4:
        raise RuntimeError("Canonical Phase 8 case/device counts changed.")
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    split_path = output / "device_holdout_split_registry_v1.parquet"
    split_registry.to_parquet(split_path, index=False)
    gate_path = output / "phase8_environment_gate_v1.json"
    report = {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "created_utc": utc_now(),
        "status": "pass",
        "phase7_binding": phase7,
        "input_hashes": observed,
        "device_holdouts": 4,
        "representations": len(config["representations"]["atlas"]),
        "planned_holdout_jobs": 4 * len(config["representations"]["atlas"]),
        "device_split_registry_sha256": sha256_file(split_path),
        "scikit_learn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "external_directories_opened": [],
        "device_results_inspected_before_scope_freeze": False,
    }
    if gate_path.is_file():
        existing = json.loads(gate_path.read_text(encoding="utf-8"))
        existing_comparable = {
            key: value for key, value in existing.items() if key != "created_utc"
        }
        report_comparable = {
            key: value for key, value in report.items() if key != "created_utc"
        }
        if existing_comparable == report_comparable and existing.get("created_utc"):
            report["created_utc"] = existing["created_utc"]
    write_json(report, gate_path)
    return report


def run_phase8(
    root: Path,
    *,
    resume: bool = True,
    limit_representations: int | None = None,
    representation_offset: int = 0,
    skip_finalize: bool = False,
) -> dict[str, Any]:
    """Run resumable representation-wise Phase 8 training and finalization."""

    started = time.perf_counter()
    config = load_phase8_config(root)
    preflight = validate_phase8_preflight(root, config)
    output = root / OUTPUT
    chunk_root = output / "chunks" / "representations"
    model_root = root / MODEL_OUTPUT
    chunk_root.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)
    cases = pd.read_parquet(root / "data" / "manifests" / "busbra_cases_v1.parquet")
    repeated_splits = pd.read_parquet(root / "splits" / "paper1_outer_inner_v2.parquet")
    device_splits = pd.read_parquet(output / "device_holdout_split_registry_v1.parquet")
    representations = list(config["representations"]["atlas"])
    selected = representations[representation_offset:]
    if limit_representations is not None:
        selected = selected[:limit_representations]
    store = FrozenConditionStore(root)
    completed_now = 0
    for index, representation_id in enumerate(selected, start=1):
        paths = _representation_chunk_paths(chunk_root, representation_id)
        if resume and _verify_representation_chunk(root, config, paths):
            print(
                f"[phase8] representation {representation_offset + index}/"
                f"{len(representations)} resumed: {representation_id}",
                flush=True,
            )
            continue
        matrices = store.load_representation(representation_id)
        holdouts = fit_representation_device_holdouts(
            representation_id=representation_id,
            matrices=matrices,
            cases=cases,
            split_registry=device_splits,
            config=config,
        )
        decoder = fit_device_decoder(
            representation_id=representation_id,
            clean=matrices[next(key for key in matrices if key.condition_id == "clean_reference")],
            cases=cases,
            repeated_splits=repeated_splits,
        )
        paths["root"].mkdir(parents=True, exist_ok=True)
        holdouts["predictions"].to_parquet(paths["holdout_predictions"], index=False)
        holdouts["tuning"].to_parquet(paths["holdout_tuning"], index=False)
        holdouts["source_drift"].to_parquet(paths["source_drift"], index=False)
        holdouts["registry"].to_parquet(paths["holdout_registry"], index=False)
        decoder["predictions"].to_parquet(paths["decoder_predictions"], index=False)
        decoder["tuning"].to_parquet(paths["decoder_tuning"], index=False)
        write_json(
            _json_native(
                {
                    "holdout": holdouts["preprocessing_audit"],
                    "device_decoder": decoder["preprocessing_audit"],
                }
            ),
            paths["preprocessing_audit"],
        )
        representation_model_root = model_root / _safe_name(representation_id)
        representation_model_root.mkdir(parents=True, exist_ok=True)
        model_records = []
        for device_label, bundle in holdouts["bundles"].items():
            model_path = representation_model_root / f"{_safe_name(device_label).lower()}.joblib"
            joblib.dump(bundle, model_path, compress=3)
            model_records.append(
                {
                    "device_label": device_label,
                    "path": model_path.relative_to(root).as_posix(),
                    "bytes": int(model_path.stat().st_size),
                    "sha256": sha256_file(model_path),
                }
            )
        files = {
            key: {
                "path": path.relative_to(root).as_posix(),
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
            for key, path in paths.items()
            if key not in {"root", "metadata"} and path.is_file()
        }
        metadata = {
            "schema_version": 1,
            "analysis_version": ANALYSIS_VERSION,
            "created_utc": utc_now(),
            "representation_id": representation_id,
            "config_sha256": sha256_file(root / CONFIG_PATH),
            "phase7_artifact_index_sha256": config["bindings"]["phase7_artifact_index_sha256"],
            "files": files,
            "models": model_records,
            "row_counts": {
                "holdout_predictions": len(holdouts["predictions"]),
                "holdout_tuning": len(holdouts["tuning"]),
                "source_drift": len(holdouts["source_drift"]),
                "holdout_registry": len(holdouts["registry"]),
                "decoder_predictions": len(decoder["predictions"]),
                "decoder_tuning": len(decoder["tuning"]),
            },
            "feature_store_read": store.read_audit[-1],
            "status": "pass",
        }
        write_json(metadata, paths["metadata"])
        completed_now += 1
        del matrices, holdouts, decoder
        print(
            f"[phase8] representation {representation_offset + index}/"
            f"{len(representations)} completed: {representation_id}",
            flush=True,
        )
    complete = all(
        _verify_representation_chunk(
            root,
            config,
            _representation_chunk_paths(chunk_root, representation_id),
        )
        for representation_id in representations
    )
    elapsed = time.perf_counter() - started
    if not complete:
        return {
            "status": "representation_stage_in_progress",
            "analysis_version": ANALYSIS_VERSION,
            "preflight": preflight,
            "completed_now": completed_now,
            "completed_total": sum(
                _verify_representation_chunk(
                    root,
                    config,
                    _representation_chunk_paths(chunk_root, representation_id),
                )
                for representation_id in representations
            ),
            "planned_total": len(representations),
            "elapsed_seconds": elapsed,
        }
    assembled = _assemble_representation_chunks(root, config)
    if skip_finalize:
        return {
            "status": "representation_stage_complete",
            "analysis_version": ANALYSIS_VERSION,
            "preflight": preflight,
            "holdout_prediction_rows": len(assembled["holdout_predictions"]),
            "elapsed_seconds": elapsed,
        }
    final = finalize_phase8(root, config)
    final["preflight"] = preflight
    final["elapsed_seconds"] = time.perf_counter() - started
    return final


def finalize_phase8(
    root: Path,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute registered device metrics, uncertainty, H4/H5, and the exit gate."""

    if config is None:
        config = load_phase8_config(root)
    output = root / OUTPUT
    predictions = pd.read_parquet(output / "device_holdout_predictions_v1.parquet")
    source_drift = pd.read_parquet(output / "training_source_drift_v1.parquet")
    decoder_predictions = pd.read_parquet(output / "device_decoding_predictions_v1.parquet")
    representations = list(config["representations"]["atlas"])
    internal = _internal_reference(root, representations)
    internal.to_parquet(output / "internal_reference_v1.parquet", index=False)
    bootstrap_root = output / "chunks" / "bootstraps"
    bootstrap_root.mkdir(parents=True, exist_ok=True)
    point_rows: list[dict[str, Any]] = []
    bootstrap_paths: list[Path] = []
    device_lookup = {str(row["device_label"]): row for row in config["devices"]}
    groups = list(
        predictions.groupby(
            ["representation_id", "held_out_device"],
            sort=True,
            observed=True,
        )
    )
    for group_index, (key, frame) in enumerate(groups, start=1):
        representation_id, device_label = map(str, key)
        device = device_lookup[device_label]
        values = binary_device_metrics(frame)
        n_positive = int(frame["pathology_true"].eq("malignant").sum())
        n_negative = int(frame["pathology_true"].eq("benign").sum())
        bootstrap_path = (
            bootstrap_root
            / f"{_safe_name(representation_id)}__{_safe_name(device_label).lower()}.parquet"
        )
        if str(device["role"]) != "descriptive_only":
            expected_rows = int(config["inference"]["bootstrap_replicates"]) * len(
                config["inference"]["major_device_metrics"]
            )
            if not _valid_bootstrap_chunk(
                bootstrap_path,
                expected_rows=expected_rows,
                config_sha256=sha256_file(root / CONFIG_PATH),
            ):
                boot = bootstrap_device_metrics(
                    frame,
                    metric_ids=config["inference"]["major_device_metrics"],
                    replicates=int(config["inference"]["bootstrap_replicates"]),
                    seed=int(config["inference"]["bootstrap_base_seed"]) + group_index * 1009,
                )
                boot.insert(0, "analysis_version", ANALYSIS_VERSION)
                boot.insert(1, "representation_id", representation_id)
                boot.insert(2, "held_out_device", device_label)
                boot.insert(3, "device_role", str(device["role"]))
                boot["config_sha256"] = sha256_file(root / CONFIG_PATH)
                boot.to_parquet(bootstrap_path, index=False)
            bootstrap_paths.append(bootstrap_path)
            boot = pd.read_parquet(bootstrap_path)
        else:
            boot = pd.DataFrame()
        for metric_id, estimate in values.items():
            metric_boot = (
                boot.loc[boot["metric_id"].eq(metric_id), "estimate"]
                if not boot.empty
                else pd.Series(dtype=np.float64)
            )
            point_rows.append(
                {
                    "schema_version": 1,
                    "analysis_version": ANALYSIS_VERSION,
                    "representation_id": representation_id,
                    "held_out_device": device_label,
                    "device_role": str(device["role"]),
                    "metric_id": metric_id,
                    "estimate": float(estimate),
                    "ci_low": (float(metric_boot.quantile(0.025)) if len(metric_boot) else np.nan),
                    "ci_high": (float(metric_boot.quantile(0.975)) if len(metric_boot) else np.nan),
                    "n_cases": len(frame),
                    "n_positive": n_positive,
                    "n_negative": n_negative,
                    "status": "estimable",
                    "reason": None,
                }
            )
        print(
            f"[phase8] bootstrap {group_index}/{len(groups)} ready: "
            f"{representation_id} / {device_label}",
            flush=True,
        )
    if bootstrap_paths:
        bootstrap = pd.concat(
            [pd.read_parquet(path) for path in bootstrap_paths],
            ignore_index=True,
        )
    else:
        bootstrap = pd.DataFrame()
    bootstrap.to_parquet(
        output / "device_bootstrap_estimates_v1.parquet",
        index=False,
    )
    metrics = pd.DataFrame(point_rows)
    metrics.to_parquet(output / "device_metrics_v1.parquet", index=False)
    transport = _device_transport_table(metrics, internal, bootstrap)
    transport.to_parquet(output / "device_transport_v1.parquet", index=False)
    h5 = transport.loc[
        transport["metric_id"].isin(["brier_score", "calibration_slope", "aug_rc", "roc_auc"])
    ].copy()
    h5.to_parquet(output / "h5_degradation_vector_v1.parquet", index=False)
    decoding, decoding_bootstrap = _device_decoding_summary(
        decoder_predictions,
        config,
    )
    decoding.to_parquet(output / "device_decoding_v1.parquet", index=False)
    decoding_bootstrap.to_parquet(
        output / "device_decoding_bootstrap_v1.parquet",
        index=False,
    )
    h4_table, h4_association, h4_bootstrap = _h4_analysis(
        source_drift,
        transport,
        decoding,
        config,
    )
    h4_table.to_parquet(
        output / "h4_source_drift_transport_v1.parquet",
        index=False,
    )
    h4_association.to_csv(
        output / "h4_association_v1.csv",
        index=False,
        lineterminator="\n",
    )
    h4_bootstrap.to_parquet(
        output / "h4_bootstrap_estimates_v1.parquet",
        index=False,
    )
    composition = _device_composition(root, config)
    composition.to_csv(
        output / "device_composition_v1.csv",
        index=False,
        lineterminator="\n",
    )
    coverage = _coverage_audit(
        root,
        config,
        predictions,
        metrics,
        transport,
        decoding,
        source_drift,
    )
    write_json(coverage, output / "phase8_coverage_audit_v1.json")
    ready = {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "created_utc": utc_now(),
        "status": "pass" if coverage["phase8_gate_passed"] else "fail",
        "phase8_gate_passed": bool(coverage["phase8_gate_passed"]),
        "phase9_synthesis_authorized": bool(coverage["phase8_gate_passed"]),
        "holdout_predictions": {
            "rows": len(predictions),
            "representations": predictions["representation_id"].nunique(),
            "devices": predictions["held_out_device"].nunique(),
            "sha256": sha256_file(output / "device_holdout_predictions_v1.parquet"),
        },
        "device_transport_rows": len(transport),
        "device_decoding_rows": len(decoding),
        "device_bootstrap_rows": len(bootstrap),
        "h4_status": "estimable_descriptive_no_binary_decision",
        "h5_status": "estimable_descriptive_no_binary_decision",
        "external_datasets_opened": [],
        "unresolved_issues": coverage["unresolved_issues"],
    }
    write_json(ready, output / "phase8_device_transport_data_ready_v1.json")
    return {
        "status": "complete" if ready["phase8_gate_passed"] else "failed_gate",
        "analysis_version": ANALYSIS_VERSION,
        "phase8_gate_passed": ready["phase8_gate_passed"],
        "phase9_synthesis_authorized": ready["phase9_synthesis_authorized"],
        "holdout_prediction_rows": len(predictions),
        "device_transport_rows": len(transport),
        "device_bootstrap_rows": len(bootstrap),
        "h4_primary_spearman": float(
            h4_association.loc[
                h4_association["association_id"].eq("source_drift_vs_excess_brier"),
                "estimate",
            ].iloc[0]
        ),
        "unresolved_issues": coverage["unresolved_issues"],
    }


def freeze_phase8(root: Path) -> dict[str, Any]:
    """Freeze completed Phase 8 evidence, source, models, and inherited snapshots."""

    output = root / OUTPUT
    generated = sorted(
        path
        for path in output.rglob("*")
        if path.is_file() and "chunks" not in path.parts and path.suffix not in {".log", ".pid"}
    )
    models = sorted(path for path in (root / MODEL_OUTPUT).rglob("*") if path.is_file())
    sources = [
        root / CONFIG_PATH,
        root / "protocol" / "phase8_pre_analysis_clarification_v1.md",
        root / "src" / "bus_feature_reliability" / "phase8.py",
        root / "src" / "bus_feature_reliability" / "phase8_training.py",
        root / "src" / "bus_feature_reliability" / "phase8_metrics.py",
        root / "src" / "bus_feature_reliability" / "phase7.py",
        root / "scripts" / "run_phase8.py",
        root / "scripts" / "update_phase8_notebook.py",
        root / "tests" / "test_phase8_integrity.py",
        root / "notebooks" / "Do Stable Features Travel Study.ipynb",
        root / "phase-8-task.md",
        root / "README.md",
        root / "paper-1.md",
        root / "artifacts" / "provenance" / "phase7_source_evolution_v1.md",
    ]
    bound = [
        root / PHASE7_INDEX,
        root / "artifacts" / "provenance" / "phase6_artifact_hashes_v1.csv",
        root / "protocol" / "statistical_analysis_plan_v1.yaml",
        root / "protocol" / "estimand_registry_v1.csv",
        root / "splits" / "paper1_outer_inner_v2.parquet",
        root / "data" / "manifests" / "busbra_cases_v1.parquet",
        root / "artifacts" / "results" / "phase6" / "case_predictions_clean_v1.parquet",
        root / "artifacts" / "results" / "phase6" / "repeat_summary_v1.csv",
    ]
    phase7_snapshot = sorted(path for path in (root / PHASE7_SNAPSHOT).rglob("*") if path.is_file())
    records: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for category, paths in (
        ("generated_phase8_artifact", generated),
        ("phase8_model_bundle", models),
        ("phase8_code_protocol_test", sources),
        ("bound_frozen_input", bound),
        ("preserved_phase7_source_snapshot", phase7_snapshot),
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
    index_path = root / PHASE8_INDEX
    index_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(index_path, index=False, lineterminator="\n")
    digest = sha256_file(index_path)
    (root / PHASE8_SIDECAR).write_text(
        f"{digest}  {PHASE8_INDEX.as_posix()}\n",
        encoding="ascii",
    )
    return {
        "path": PHASE8_INDEX.as_posix(),
        "sha256": digest,
        "rows": len(table),
        "source_rows": int((table["category"] == "phase8_code_protocol_test").sum()),
        "phase7_snapshot_rows": int(
            (table["category"] == "preserved_phase7_source_snapshot").sum()
        ),
    }


def verify_existing_phase8(root: Path) -> dict[str, Any]:
    """Verify the frozen Phase 8 index and ready gate."""

    index_path = root / PHASE8_INDEX
    expected = (root / PHASE8_SIDECAR).read_text(encoding="ascii").split()[0]
    observed = sha256_file(index_path)
    if observed != expected:
        raise RuntimeError("Phase 8 artifact-index sidecar mismatch.")
    table = pd.read_csv(index_path)
    snapshot_count = 0
    for row in table.itertuples(index=False):
        relative = Path(str(row.path))
        if str(row.category) == "phase8_code_protocol_test":
            path = root / PHASE8_SOURCE_SNAPSHOT / relative
            snapshot_count += 1
        else:
            path = root / relative
        if not path.is_file() or path.stat().st_size != int(row.bytes):
            raise RuntimeError(f"Phase 8 indexed artifact missing or resized: {path}")
        if sha256_file(path) != str(row.sha256):
            raise RuntimeError(f"Phase 8 indexed artifact changed: {path}")
    if snapshot_count != 14:
        raise RuntimeError(f"Expected 14 preserved Phase 8 source rows, found {snapshot_count}.")
    ready = json.loads(
        (root / OUTPUT / "phase8_device_transport_data_ready_v1.json").read_text(encoding="utf-8")
    )
    return {
        "status": "verified_existing_phase8",
        "phase8_gate_passed": bool(ready["phase8_gate_passed"]),
        "phase9_synthesis_authorized": bool(ready["phase9_synthesis_authorized"]),
        "artifact_index_sha256": observed,
        "verified_artifact_count": len(table),
        "verified_snapshot_source_count": snapshot_count,
        "unresolved_issues": ready["unresolved_issues"],
    }


def phase8_progress(root: Path) -> dict[str, Any]:
    """Return a compact, read-only progress snapshot for a running Phase 8."""

    config = load_phase8_config(root)
    chunk_root = root / OUTPUT / "chunks" / "representations"
    completed = []
    for representation_id in config["representations"]["atlas"]:
        paths = _representation_chunk_paths(chunk_root, representation_id)
        if _verify_representation_chunk(root, config, paths):
            completed.append(representation_id)
    ready_path = root / OUTPUT / "phase8_device_transport_data_ready_v1.json"
    ready = json.loads(ready_path.read_text(encoding="utf-8")) if ready_path.is_file() else None
    return {
        "analysis_version": ANALYSIS_VERSION,
        "completed_representations": len(completed),
        "planned_representations": len(config["representations"]["atlas"]),
        "completed_representation_ids": completed,
        "training_complete": len(completed) == len(config["representations"]["atlas"]),
        "ready_gate_exists": ready is not None,
        "phase8_gate_passed": bool(ready and ready["phase8_gate_passed"]),
        "phase9_synthesis_authorized": bool(ready and ready["phase9_synthesis_authorized"]),
    }


def _assemble_representation_chunks(
    root: Path,
    config: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    output = root / OUTPUT
    chunk_root = output / "chunks" / "representations"
    table_keys = {
        "holdout_predictions": "device_holdout_predictions_v1.parquet",
        "holdout_tuning": "device_holdout_tuning_registry_v1.parquet",
        "source_drift": "training_source_drift_v1.parquet",
        "holdout_registry": "device_holdout_model_registry_v1.parquet",
        "decoder_predictions": "device_decoding_predictions_v1.parquet",
        "decoder_tuning": "device_decoding_tuning_registry_v1.parquet",
    }
    assembled: dict[str, pd.DataFrame] = {}
    for key, filename in table_keys.items():
        parts = []
        for representation_id in config["representations"]["atlas"]:
            paths = _representation_chunk_paths(chunk_root, representation_id)
            parts.append(pd.read_parquet(paths[key]))
        frame = pd.concat(parts, ignore_index=True)
        frame.to_parquet(output / filename, index=False)
        assembled[key] = frame
    audits = []
    chunk_registry = []
    for representation_id in config["representations"]["atlas"]:
        paths = _representation_chunk_paths(chunk_root, representation_id)
        audits.append(json.loads(paths["preprocessing_audit"].read_text(encoding="utf-8")))
        chunk_registry.append(json.loads(paths["metadata"].read_text(encoding="utf-8")))
    write_json(audits, output / "phase8_preprocessing_audit_v1.json")
    write_json(
        {
            "schema_version": 1,
            "analysis_version": ANALYSIS_VERSION,
            "created_utc": utc_now(),
            "status": "pass",
            "verified_representation_chunks": len(chunk_registry),
            "chunk_registry": chunk_registry,
            "external_directories_opened": [],
        },
        output / "fixed_device_pipeline_audit_v1.json",
    )
    _validate_assembled_tables(assembled, config)
    return assembled


def _internal_reference(
    root: Path,
    representations: list[str],
) -> pd.DataFrame:
    predictions = pd.read_parquet(
        root / "artifacts" / "results" / "phase6" / "case_predictions_clean_v1.parquet"
    )
    predictions = predictions.loc[
        predictions["representation_id"].isin(representations)
        & predictions["probe_id"].eq("l2_logistic")
        & predictions["condition_id"].eq("clean_reference")
    ]
    rows: list[dict[str, Any]] = []
    for representation_id, representation in predictions.groupby(
        "representation_id", sort=True, observed=True
    ):
        repeat_values: dict[str, dict[str, float]] = {}
        for repeat_id, frame in representation.groupby("repeat_id", sort=True, observed=True):
            repeat_values[str(repeat_id)] = internal_repeat_metrics(frame)
        for metric_id in sorted(next(iter(repeat_values.values()))):
            values = {repeat_id: metrics[metric_id] for repeat_id, metrics in repeat_values.items()}
            rows.append(
                {
                    "schema_version": 1,
                    "analysis_version": ANALYSIS_VERSION,
                    "representation_id": str(representation_id),
                    "probe_id": "l2_logistic",
                    "metric_id": metric_id,
                    "estimate": float(np.mean(list(values.values()))),
                    "repeat_estimates_json": json.dumps(
                        values, sort_keys=True, separators=(",", ":")
                    ),
                    "n_cases": 1064,
                    "status": "estimable",
                    "reason": None,
                }
            )
    output = pd.DataFrame(rows)
    if (
        output["representation_id"].nunique() != 15
        or output.groupby("representation_id")["metric_id"].nunique().min() != 10
    ):
        raise RuntimeError("Phase 6 internal device reference is incomplete.")
    return output


def _device_transport_table(
    metrics: pd.DataFrame,
    internal: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> pd.DataFrame:
    internal_lookup = internal.set_index(["representation_id", "metric_id"])["estimate"]
    rows = []
    for row in metrics.itertuples(index=False):
        reference = float(internal_lookup.loc[(row.representation_id, row.metric_id)])
        degradation = adverse_degradation(row.metric_id, row.estimate, reference)
        boot = bootstrap.loc[
            bootstrap["representation_id"].eq(row.representation_id)
            & bootstrap["held_out_device"].eq(row.held_out_device)
            & bootstrap["metric_id"].eq(row.metric_id)
        ]
        if len(boot):
            degraded = boot["estimate"].map(
                lambda value: adverse_degradation(row.metric_id, float(value), reference)
            )
            ci_low = float(degraded.quantile(0.025))
            ci_high = float(degraded.quantile(0.975))
        else:
            ci_low = np.nan
            ci_high = np.nan
        rows.append(
            {
                "schema_version": np.int16(1),
                "representation_id": row.representation_id,
                "held_out_device": row.held_out_device,
                "device_role": row.device_role,
                "metric_id": row.metric_id,
                "internal_estimate": reference,
                "held_out_estimate": float(row.estimate),
                "degradation": degradation,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "n_cases": np.int32(row.n_cases),
                "status": row.status,
                "reason": row.reason,
            }
        )
    output = pd.DataFrame(rows)
    if output.duplicated(["representation_id", "held_out_device", "metric_id"]).any():
        raise RuntimeError("Device transport primary key is not unique.")
    return output


def _device_decoding_summary(
    predictions: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    bootstrap_rows = []
    for index, (representation_id, frame) in enumerate(
        predictions.groupby("representation_id", sort=True, observed=True),
        start=1,
    ):
        estimate, repeats = repeated_device_decoding_balanced_accuracy(frame)
        boot = bootstrap_device_decoding(
            frame,
            replicates=int(config["inference"]["bootstrap_replicates"]),
            seed=int(config["inference"]["bootstrap_base_seed"]) + 70000 + index,
        )
        rows.append(
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "representation_id": representation_id,
                "metric_id": "device_decoding_balanced_accuracy",
                "estimate": estimate,
                "ci_low": float(np.quantile(boot, 0.025)),
                "ci_high": float(np.quantile(boot, 0.975)),
                "repeat_estimates_json": json.dumps(repeats, sort_keys=True, separators=(",", ":")),
                "n_cases": 1064,
                "status": "estimable",
                "reason": None,
            }
        )
        bootstrap_rows.extend(
            {
                "analysis_version": ANALYSIS_VERSION,
                "representation_id": representation_id,
                "bootstrap_id": bootstrap_id,
                "estimate": float(value),
            }
            for bootstrap_id, value in enumerate(boot, start=1)
        )
    return pd.DataFrame(rows), pd.DataFrame(bootstrap_rows)


def _h4_analysis(
    source_drift: pd.DataFrame,
    transport: pd.DataFrame,
    decoding: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    primary_devices = {"GE Logiq 5", "GE Logiq 7"}
    drift = (
        source_drift.loc[source_drift["held_out_device"].isin(primary_devices)]
        .groupby(
            ["representation_id", "held_out_device"],
            sort=True,
            observed=True,
        )["mean_absolute_probability_drift"]
        .mean()
        .groupby("representation_id")
        .mean()
        .rename("mean_training_source_drift")
    )
    excess_brier = (
        transport.loc[
            transport["held_out_device"].isin(primary_devices)
            & transport["metric_id"].eq("brier_score")
        ]
        .groupby("representation_id", sort=True, observed=True)["degradation"]
        .mean()
        .rename("mean_ge_excess_brier")
    )
    decoder = decoding.set_index("representation_id")["estimate"].rename(
        "device_decoding_balanced_accuracy"
    )
    table = pd.concat([drift, excess_brier, decoder], axis=1).reset_index()
    if len(table) != 15 or table.isna().any().any():
        raise RuntimeError("H4 representation table is incomplete.")
    associations = {
        "source_drift_vs_excess_brier": (
            "mean_training_source_drift",
            "mean_ge_excess_brier",
        ),
        "device_decoding_vs_excess_brier": (
            "device_decoding_balanced_accuracy",
            "mean_ge_excess_brier",
        ),
        "device_decoding_vs_source_drift": (
            "device_decoding_balanced_accuracy",
            "mean_training_source_drift",
        ),
    }
    rng = np.random.default_rng(int(config["inference"]["bootstrap_base_seed"]) + 90000)
    bootstrap_rows = []
    draws = int(config["inference"]["bootstrap_replicates"])
    for bootstrap_id in range(1, draws + 1):
        sampled = table.iloc[rng.integers(0, len(table), size=len(table), endpoint=False)]
        for association_id, (left, right) in associations.items():
            estimate = spearmanr(sampled[left], sampled[right]).statistic
            bootstrap_rows.append(
                {
                    "analysis_version": ANALYSIS_VERSION,
                    "bootstrap_id": bootstrap_id,
                    "association_id": association_id,
                    "estimate": float(estimate),
                    "valid": bool(np.isfinite(estimate)),
                }
            )
    bootstrap = pd.DataFrame(bootstrap_rows)
    rows = []
    for association_id, (left, right) in associations.items():
        estimate = float(spearmanr(table[left], table[right]).statistic)
        valid = bootstrap.loc[
            bootstrap["association_id"].eq(association_id) & bootstrap["valid"],
            "estimate",
        ]
        rows.append(
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "hypothesis_id": (
                    "H4"
                    if association_id == "source_drift_vs_excess_brier"
                    else "supporting_shortcut"
                ),
                "association_id": association_id,
                "left_variable": left,
                "right_variable": right,
                "estimate": estimate,
                "ci_low": float(valid.quantile(0.025)),
                "ci_high": float(valid.quantile(0.975)),
                "n_representations": len(table),
                "bootstrap_replicates": draws,
                "p_value": np.nan,
                "binary_success_declaration": False,
                "status": "estimable_descriptive",
                "reason": None,
            }
        )
    return table, pd.DataFrame(rows), bootstrap


def _device_composition(
    root: Path,
    config: dict[str, Any],
) -> pd.DataFrame:
    cases = pd.read_parquet(root / "data" / "manifests" / "busbra_cases_v1.parquet")
    label_by_exact = {
        str(row["device"]): (str(row["device_label"]), str(row["role"]))
        for row in config["devices"]
    }
    rows = []
    for device, frame in cases.groupby("device", sort=True, observed=True):
        label, role = label_by_exact[str(device)]
        birads = frame["birads_values"].astype(str).value_counts().sort_index()
        rows.append(
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "held_out_device": label,
                "held_out_device_exact": str(device),
                "device_role": role,
                "n_cases": len(frame),
                "n_benign": int(frame["pathology"].eq("benign").sum()),
                "n_malignant": int(frame["pathology"].eq("malignant").sum()),
                "malignancy_prevalence": float(frame["pathology"].eq("malignant").mean()),
                "lesion_area_fraction_median": float(frame["lesion_area_fraction_median"].median()),
                "lesion_area_fraction_q1": float(
                    frame["lesion_area_fraction_median"].quantile(0.25)
                ),
                "lesion_area_fraction_q3": float(
                    frame["lesion_area_fraction_median"].quantile(0.75)
                ),
                "mean_view_count": float(frame["view_count"].mean()),
                "two_image_fraction": float(frame["view_count"].eq(2).mean()),
                "border_touching_fraction": float(frame["border_touching_any"].mean()),
                "birads_distribution_json": json.dumps(
                    {str(key): int(value) for key, value in birads.items()},
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            }
        )
    return pd.DataFrame(rows)


def _coverage_audit(
    root: Path,
    config: dict[str, Any],
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    transport: pd.DataFrame,
    decoding: pd.DataFrame,
    source_drift: pd.DataFrame,
) -> dict[str, Any]:
    issues: list[str] = []
    if predictions["representation_id"].nunique() != 15:
        issues.append("holdout_representation_coverage")
    if predictions["held_out_device"].nunique() != 4:
        issues.append("holdout_device_coverage")
    expected_by_device = {
        str(row["device_label"]): int(row["expected_cases"]) for row in config["devices"]
    }
    counts = predictions.groupby(["representation_id", "held_out_device"], observed=True).size()
    for (_, device), count in counts.items():
        if int(count) != expected_by_device[str(device)]:
            issues.append(f"case_coverage_{device}")
    if len(counts) != 60:
        issues.append("holdout_job_count")
    if not predictions["valid_case"].all():
        issues.append("invalid_holdout_case")
    if (
        source_drift.groupby(["representation_id", "held_out_device"], observed=True)
        .size()
        .ne(2)
        .any()
    ):
        issues.append("source_drift_condition_coverage")
    major = metrics.loc[
        metrics["held_out_device"].isin(["GE Logiq 5", "GE Logiq 7"])
        & metrics["metric_id"].isin(config["inference"]["major_device_metrics"])
    ]
    if len(major) != 15 * 2 * len(config["inference"]["major_device_metrics"]):
        issues.append("major_device_metric_coverage")
    if major[["ci_low", "ci_high"]].isna().any().any():
        issues.append("major_device_interval_coverage")
    u_systems = metrics.loc[metrics["held_out_device"].eq("U-Systems")]
    if not u_systems[["ci_low", "ci_high"]].isna().all().all():
        issues.append("u_systems_interval_role")
    if len(transport) != 15 * 4 * 10:
        issues.append("device_transport_row_count")
    if len(decoding) != 15 or decoding["n_cases"].ne(1064).any():
        issues.append("device_decoding_coverage")
    external = verify_external_seal(root)
    if external:
        issues.append("external_quarantine")
    return {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "created_utc": utc_now(),
        "status": "pass" if not issues else "fail",
        "phase8_gate_passed": not issues,
        "phase9_synthesis_authorized": not issues,
        "holdout_prediction_rows": len(predictions),
        "holdout_jobs": len(counts),
        "representations": predictions["representation_id"].nunique(),
        "devices": predictions["held_out_device"].nunique(),
        "minimum_job_valid_fraction": float(
            predictions.groupby(["representation_id", "held_out_device"], observed=True)[
                "valid_case"
            ]
            .mean()
            .min()
        ),
        "major_device_interval_rows": len(major),
        "device_transport_rows": len(transport),
        "device_decoding_rows": len(decoding),
        "external_datasets_opened": [],
        "unresolved_issues": sorted(set(issues)),
    }


def _representation_chunk_paths(
    chunk_root: Path,
    representation_id: str,
) -> dict[str, Path]:
    root = chunk_root / _safe_name(representation_id)
    return {
        "root": root,
        "holdout_predictions": root / "holdout_predictions.parquet",
        "holdout_tuning": root / "holdout_tuning.parquet",
        "source_drift": root / "source_drift.parquet",
        "holdout_registry": root / "holdout_registry.parquet",
        "decoder_predictions": root / "decoder_predictions.parquet",
        "decoder_tuning": root / "decoder_tuning.parquet",
        "preprocessing_audit": root / "preprocessing_audit.json",
        "metadata": root / "metadata.json",
    }


def _verify_representation_chunk(
    root: Path,
    config: dict[str, Any],
    paths: dict[str, Path],
) -> bool:
    metadata_path = paths["metadata"]
    if not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["analysis_version"] != ANALYSIS_VERSION:
            return False
        if metadata["config_sha256"] != sha256_file(root / CONFIG_PATH):
            return False
        if (
            metadata["phase7_artifact_index_sha256"]
            != config["bindings"]["phase7_artifact_index_sha256"]
        ):
            return False
        for record in metadata["files"].values():
            path = root / str(record["path"])
            if (
                not path.is_file()
                or path.stat().st_size != int(record["bytes"])
                or sha256_file(path) != str(record["sha256"])
            ):
                return False
        for record in metadata["models"]:
            path = root / str(record["path"])
            if (
                not path.is_file()
                or path.stat().st_size != int(record["bytes"])
                or sha256_file(path) != str(record["sha256"])
            ):
                return False
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False
    return True


def _valid_bootstrap_chunk(
    path: Path,
    *,
    expected_rows: int,
    config_sha256: str,
) -> bool:
    if not path.is_file():
        return False
    try:
        frame = pd.read_parquet(path)
    except (OSError, ValueError):
        return False
    return (
        len(frame) == expected_rows
        and frame["bootstrap_id"].nunique() == 2000
        and set(frame["config_sha256"]) == {config_sha256}
        and frame["estimate"].notna().all()
    )


def _validate_assembled_tables(
    assembled: dict[str, pd.DataFrame],
    config: dict[str, Any],
) -> None:
    predictions = assembled["holdout_predictions"]
    if predictions.duplicated(["representation_id", "held_out_device", "case_id"]).any():
        raise RuntimeError("Phase 8 holdout prediction key is not unique.")
    if (
        predictions["representation_id"].nunique() != 15
        or predictions["held_out_device"].nunique() != 4
        or len(predictions.groupby(["representation_id", "held_out_device"], observed=True)) != 60
    ):
        raise RuntimeError("Phase 8 holdout prediction coverage is incomplete.")
    if len(assembled["holdout_registry"]) != 60:
        raise RuntimeError("Phase 8 holdout model registry is incomplete.")
    if len(assembled["source_drift"]) != 120:
        raise RuntimeError("Phase 8 source-drift registry is incomplete.")
    decoder = assembled["decoder_predictions"]
    if len(decoder) != 15 * 3 * 1064:
        raise RuntimeError("Phase 8 device-decoding registry is incomplete.")
    if set(predictions["representation_id"]) != set(config["representations"]["atlas"]):
        raise RuntimeError("Unexpected representation entered Phase 8.")


def _safe_name(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_" for character in value
    )


def _json_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_native(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
