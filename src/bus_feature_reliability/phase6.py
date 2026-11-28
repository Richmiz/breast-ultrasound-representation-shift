"""Leakage-safe clean repeated nested benchmark orchestration."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

from bus_feature_reliability.phase3 import verify_external_seal
from bus_feature_reliability.phase5 import verify_existing_phase5
from bus_feature_reliability.phase5_common import sha256_file, utc_now, write_json
from bus_feature_reliability.phase6_features import (
    CLEAN_CONDITION,
    CleanFeatureStore,
    aggregate_case_logits,
    fit_processor,
    inverse_view_weights,
    transform_components,
)
from bus_feature_reliability.phase6_metrics import (
    decision_curve_rows,
    prediction_metric_rows,
    repeat_summary,
    selective_metric_rows,
)
from bus_feature_reliability.phase6_models import (
    ModelSpec,
    case_brier,
    choose_source_threshold,
    decision_logits,
    fit_estimator,
    fit_isotonic,
    fit_platt,
    parameter_grid,
    parameter_key,
    predictive_entropy,
    probability_to_logit,
    unscaled_probability,
)


CONFIG_PATH = Path("configs") / "phase6_benchmark.yaml"
OUTPUT = Path("artifacts") / "results" / "phase6"
MODEL_OUTPUT = Path("artifacts") / "models" / "phase6"
INDEX = Path("artifacts") / "provenance" / "phase6_artifact_hashes_v1.csv"
SIDECAR = Path("artifacts") / "provenance" / "phase6_artifact_hashes_v1.sha256"
ANALYSIS_VERSION = "phase6_clean_nested_v1"
PREDICTION_TOLERANCE = 1e-10


def load_phase6_config(root: Path) -> dict[str, Any]:
    config = yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))
    if config["analysis_version"] != ANALYSIS_VERSION:
        raise RuntimeError("Unexpected Phase 6 analysis version.")
    return config


def validate_phase6_preflight(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    phase5 = verify_existing_phase5(root)
    if not phase5["phase6_clean_benchmark_authorized"]:
        raise RuntimeError("The frozen Phase 5 package does not authorize Phase 6.")
    if phase5["artifact_index_sha256"] != config["bindings"]["phase5_artifact_index_sha256"]:
        raise RuntimeError("Phase 6 is not bound to the frozen Phase 5 artifact index.")
    split_path = root / config["bindings"]["split_registry"]
    if sha256_file(split_path) != config["bindings"]["phase1_v2_split_sha256"]:
        raise RuntimeError("Phase 6 split-registry binding changed.")
    if sklearn.__version__ != "1.5.2":
        raise RuntimeError(f"Frozen scikit-learn version is 1.5.2, observed {sklearn.__version__}.")
    if config["scope"]["perturbed_feature_rows_allowed"]:
        raise RuntimeError("Phase 6 must not read perturbed feature rows.")
    if config["scope"]["external_datasets_allowed"]:
        raise RuntimeError("Phase 6 must keep external datasets sealed.")
    external = verify_external_seal(root)
    if external:
        raise RuntimeError(f"External-dataset quarantine failed: {external}")
    split = pd.read_parquet(split_path)
    outer = split.loc[split["partition_scope"].eq("outer")]
    inner = split.loc[split["partition_scope"].eq("inner")]
    if outer["partition_id"].nunique() != 15 or inner["partition_id"].nunique() != 45:
        raise RuntimeError("Frozen repeated nested split counts changed.")
    _validate_split_leakage(split)
    environment_gate = _xgboost_environment_gate()
    report = {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "created_utc": utc_now(),
        "status": "pass",
        "phase5_binding": phase5,
        "split_sha256": sha256_file(split_path),
        "scikit_learn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "xgboost_gate": environment_gate,
        "outer_partitions": int(outer["partition_id"].nunique()),
        "inner_partitions": int(inner["partition_id"].nunique()),
        "external_directories_opened": [],
        "diagnostic_results_inspected_before_scope_freeze": False,
    }
    path = root / OUTPUT / "phase6_environment_gate_v1.json"
    write_json(_json_native(report), path)
    return report


def build_model_specs(config: dict[str, Any]) -> list[ModelSpec]:
    representations = config["representations"]
    specs: list[ModelSpec] = []
    for representation_id in representations["individual_primary_probe"]:
        specs.append(
            ModelSpec(
                config_id=f"{representation_id}__l2_logistic",
                representation_id=representation_id,
                probe_id="l2_logistic",
                components=(representation_id,),
                persist_bundle=True,
            )
        )
    concatenation = representations["simple_hybrids"]["concatenation"]
    specs.append(
        ModelSpec(
            config_id=f"{concatenation['representation_id']}__l2_logistic_concatenation",
            representation_id=concatenation["representation_id"],
            probe_id="l2_logistic_concatenation",
            components=tuple(concatenation["components"]),
            persist_bundle=True,
        )
    )
    for representation_id in representations["pca_sensitivity"]:
        specs.append(
            ModelSpec(
                config_id=f"{representation_id}__l2_logistic_pca95",
                representation_id=representation_id,
                probe_id="l2_logistic_pca95",
                components=(representation_id,),
                use_pca=True,
                persist_bundle=True,
            )
        )
    for representation_id in representations["primary_confirmatory"]:
        for probe_id in config["execution_matrix"]["secondary_classifier_sensitivity"]["probes"]:
            specs.append(
                ModelSpec(
                    config_id=f"{representation_id}__{probe_id}",
                    representation_id=representation_id,
                    probe_id=probe_id,
                    components=(representation_id,),
                    persist_bundle=False,
                )
            )
    identifiers = [spec.config_id for spec in specs]
    if len(identifiers) != len(set(identifiers)):
        raise RuntimeError("Phase 6 model configuration IDs are not unique.")
    return specs


def run_phase6(
    root: Path,
    *,
    resume: bool = True,
    limit_jobs: int | None = None,
    job_offset: int = 0,
    finalize_index: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    config = load_phase6_config(root)
    preflight = validate_phase6_preflight(root, config)
    output = root / OUTPUT
    chunk_root = output / "chunks"
    model_root = root / MODEL_OUTPUT
    chunk_root.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)

    splits = pd.read_parquet(root / config["bindings"]["split_registry"])
    cases = pd.read_parquet(root / "data" / "manifests" / "busbra_cases_v1.parquet")
    label_by_case = {
        int(row.case_id): int(str(row.pathology) == "malignant")
        for row in cases.itertuples(index=False)
    }
    specs = build_model_specs(config)
    individual = config["representations"]["individual_primary_probe"]
    store = CleanFeatureStore(root, individual)
    partitions = _outer_partitions(splits)
    planned = [(spec, partition) for spec in specs for partition in partitions]
    planned = planned[int(job_offset) :]
    if limit_jobs is not None:
        planned = planned[: int(limit_jobs)]
    tuning_rows: list[dict[str, Any]] = []
    job_rows: list[dict[str, Any]] = []
    completed = 0
    for spec, partition in planned:
        paths = _job_paths(root, spec, partition)
        if resume and paths["prediction"].is_file() and paths["metadata"].is_file():
            metadata = _verify_resumable_job(paths, config)
            tuning_rows.extend(metadata["tuning_rows"])
            job_rows.append(metadata["job_registry_row"])
        else:
            result = _fit_partition(
                root=root,
                config=config,
                store=store,
                splits=splits,
                label_by_case=label_by_case,
                spec=spec,
                partition=partition,
                persist_bundle=spec.persist_bundle,
            )
            _write_job(paths, result, config)
            tuning_rows.extend(result["tuning_rows"])
            job_rows.append(result["job_registry_row"])
        completed += 1
        print(
            f"[phase6] {completed}/{len(planned)} "
            f"{spec.representation_id} {spec.probe_id} {partition['partition_id']}",
            flush=True,
        )

    full_base_complete = job_offset == 0 and limit_jobs is None
    if full_base_complete:
        derived = _run_derived_calibration_and_fusion(
            root=root,
            config=config,
            splits=splits,
            label_by_case=label_by_case,
            partitions=partitions,
            resume=resume,
        )
        tuning_rows.extend(derived["tuning_rows"])
        job_rows.extend(derived["job_rows"])
        final = _assemble_outputs(
            root=root,
            config=config,
            splits=splits,
            store=store,
            tuning_rows=tuning_rows,
            job_rows=job_rows,
            specs=specs,
            partitions=partitions,
        )
        reproducibility = _repeatability_audit(
            root=root,
            config=config,
            store=store,
            splits=splits,
            label_by_case=label_by_case,
            specs=specs,
            partitions=partitions,
        )
        final["repeatability_audit"] = reproducibility
        final["elapsed_seconds"] = float(time.perf_counter() - started)
        final["environment_gate"] = preflight
        write_json(_json_native(final), output / "phase6_clean_benchmark_data_ready_v1.json")
        if finalize_index:
            freeze = freeze_phase6(root)
            final["artifact_index"] = freeze
        return final
    return {
        "status": "partial",
        "completed_jobs": completed,
        "planned_jobs": len(specs) * len(partitions),
        "limit_jobs": limit_jobs,
        "diagnostic_results_inspected": False,
    }


def _fit_partition(
    *,
    root: Path,
    config: dict[str, Any],
    store: CleanFeatureStore,
    splits: pd.DataFrame,
    label_by_case: dict[int, int],
    spec: ModelSpec,
    partition: dict[str, Any],
    persist_bundle: bool,
) -> dict[str, Any]:
    partition_id = partition["partition_id"]
    outer = splits.loc[
        splits["partition_scope"].eq("outer")
        & splits["partition_id"].eq(partition_id)
    ]
    train_cases = outer.loc[outer["role"].eq("train"), "case_id"].astype(int).tolist()
    test_cases = outer.loc[outer["role"].eq("test"), "case_id"].astype(int).tolist()
    if set(train_cases) & set(test_cases):
        raise RuntimeError(f"Outer train/test overlap: {partition_id}")
    matrices = [store.get(component) for component in spec.components]
    grids = parameter_grid(spec.probe_id)
    candidate_outputs: list[list[dict[str, Any]]] = [[] for _ in grids]
    preprocessing_audit: list[dict[str, Any]] = []
    inner = splits.loc[
        splits["partition_scope"].eq("inner")
        & splits["parent_partition_id"].eq(partition_id)
    ]
    for inner_fold in sorted(inner["inner_fold"].dropna().astype(int).unique()):
        fold = inner.loc[inner["inner_fold"].eq(inner_fold)]
        fold_train = fold.loc[fold["role"].eq("train"), "case_id"].astype(int).tolist()
        fold_valid = fold.loc[fold["role"].eq("validation"), "case_id"].astype(int).tolist()
        if set(fold_train) & set(fold_valid):
            raise RuntimeError(f"Inner train/validation overlap: {partition_id}, fold {inner_fold}")
        if set(fold_train) | set(fold_valid) != set(train_cases):
            raise RuntimeError(f"Inner fold does not partition outer training: {partition_id}")
        processors = [
            fit_processor(matrix, fold_train, use_pca=spec.use_pca)
            for matrix in matrices
        ]
        preprocessing_audit.append(
            {
                "scope": "inner",
                "inner_fold": inner_fold,
                "training_case_ids_sha256": _case_ids_hash(fold_train),
                "validation_case_ids_sha256": _case_ids_hash(fold_valid),
                "components": [processor.audit_record() for processor in processors],
            }
        )
        x_train, _, train_image_cases = transform_components(matrices, processors, fold_train)
        x_valid, _, valid_image_cases = transform_components(matrices, processors, fold_valid)
        y_train = _labels_for_cases(train_image_cases, label_by_case)
        weights = inverse_view_weights(train_image_cases)
        for candidate_index, parameters in enumerate(grids):
            estimator = fit_estimator(
                spec.probe_id, parameters, x_train, y_train, weights
            )
            image_logits = decision_logits(estimator, spec.probe_id, x_valid)
            case_ids, case_logits, _ = aggregate_case_logits(valid_image_cases, image_logits)
            candidate_outputs[candidate_index].append(
                {
                    "case_ids": case_ids,
                    "logits": case_logits,
                    "labels": _labels_for_cases(case_ids, label_by_case),
                }
            )

    tuning_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    for candidate_index, (parameters, fold_outputs) in enumerate(
        zip(grids, candidate_outputs, strict=True)
    ):
        case_ids = np.concatenate([output["case_ids"] for output in fold_outputs])
        logits = np.concatenate([output["logits"] for output in fold_outputs])
        labels = np.concatenate([output["labels"] for output in fold_outputs])
        order = np.argsort(case_ids, kind="stable")
        case_ids, logits, labels = case_ids[order], logits[order], labels[order]
        if set(case_ids.tolist()) != set(train_cases) or len(case_ids) != len(train_cases):
            raise RuntimeError(f"Inner OOF coverage failed: {partition_id}, {spec.config_id}")
        if spec.probe_id.startswith("l2_logistic"):
            probability = unscaled_probability(logits)
            selection_calibration = "none_unscaled"
        else:
            inner_calibrator = fit_platt(logits, labels)
            probability = inner_calibrator.predict(logits)
            selection_calibration = "pooled_inner_oof_platt"
        score = case_brier(labels, probability)
        candidate = {
            "candidate_index": candidate_index,
            "parameters": parameters,
            "case_ids": case_ids,
            "logits": logits,
            "labels": labels,
            "selection_score": score,
        }
        candidates.append(candidate)
        tuning_rows.append(
            {
                "analysis_version": ANALYSIS_VERSION,
                "partition_id": partition_id,
                "repeat_id": partition["repeat_id"],
                "outer_fold": partition["outer_fold"],
                "representation_id": spec.representation_id,
                "probe_id": spec.probe_id,
                "candidate_index": candidate_index,
                "parameter_json": parameter_key(parameters),
                "inner_oof_case_brier": score,
                "selection_calibration": selection_calibration,
                "selected": False,
                "inner_oof_case_count": len(case_ids),
            }
        )
    selected = min(candidates, key=lambda row: (row["selection_score"], row["candidate_index"]))
    tuning_rows[selected["candidate_index"]]["selected"] = True

    platt = fit_platt(selected["logits"], selected["labels"])
    inner_probability = platt.predict(selected["logits"])
    threshold = choose_source_threshold(selected["labels"], inner_probability)
    processors = [
        fit_processor(matrix, train_cases, use_pca=spec.use_pca)
        for matrix in matrices
    ]
    preprocessing_audit.append(
        {
            "scope": "outer_final",
            "inner_fold": None,
            "training_case_ids_sha256": _case_ids_hash(train_cases),
            "test_case_ids_sha256": _case_ids_hash(test_cases),
            "components": [processor.audit_record() for processor in processors],
        }
    )
    x_train, _, train_image_cases = transform_components(matrices, processors, train_cases)
    x_test, _, test_image_cases = transform_components(matrices, processors, test_cases)
    estimator = fit_estimator(
        spec.probe_id,
        selected["parameters"],
        x_train,
        _labels_for_cases(train_image_cases, label_by_case),
        inverse_view_weights(train_image_cases),
    )
    image_logits = decision_logits(estimator, spec.probe_id, x_test)
    case_ids, case_logits, view_counts = aggregate_case_logits(test_image_cases, image_logits)
    probability = platt.predict(case_logits)
    predictions = _prediction_frame(
        spec=spec,
        partition=partition,
        case_ids=case_ids,
        case_logits=case_logits,
        probability=probability,
        threshold=threshold,
        view_counts=view_counts,
        label_by_case=label_by_case,
    )
    bundle = {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "config": asdict(spec),
        "partition": partition,
        "selected_parameters": selected["parameters"],
        "processors": processors,
        "estimator": estimator,
        "calibrator": platt,
        "source_fixed_threshold": threshold,
        "inner_oof_case_ids": selected["case_ids"],
        "inner_oof_case_logits": selected["logits"],
        "inner_oof_labels": selected["labels"],
        "train_case_ids_sha256": _case_ids_hash(train_cases),
        "test_case_ids_sha256": _case_ids_hash(test_cases),
    }
    registry = {
        "analysis_version": ANALYSIS_VERSION,
        "partition_id": partition_id,
        "repeat_id": partition["repeat_id"],
        "outer_fold": partition["outer_fold"],
        "config_id": spec.config_id,
        "representation_id": spec.representation_id,
        "probe_id": spec.probe_id,
        "train_case_count": len(train_cases),
        "test_case_count": len(test_cases),
        "selected_parameter_json": parameter_key(selected["parameters"]),
        "selected_inner_oof_brier": selected["selection_score"],
        "calibration": "platt",
        "source_fixed_threshold": threshold,
        "candidate_budget": len(grids),
        "bundle_persisted": bool(persist_bundle),
    }
    return {
        "predictions": predictions,
        "bundle": bundle if persist_bundle else None,
        "tuning_rows": tuning_rows,
        "preprocessing_audit": preprocessing_audit,
        "job_registry_row": registry,
    }


def _run_derived_calibration_and_fusion(
    *,
    root: Path,
    config: dict[str, Any],
    splits: pd.DataFrame,
    label_by_case: dict[int, int],
    partitions: list[dict[str, Any]],
    resume: bool,
) -> dict[str, Any]:
    primary = config["representations"]["primary_confirmatory"]
    job_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []
    for representation_id in primary:
        base = ModelSpec(
            config_id=f"{representation_id}__l2_logistic",
            representation_id=representation_id,
            probe_id="l2_logistic",
            components=(representation_id,),
            persist_bundle=True,
        )
        derived = ModelSpec(
            config_id=f"{representation_id}__l2_logistic_isotonic",
            representation_id=representation_id,
            probe_id="l2_logistic_isotonic",
            components=(representation_id,),
            calibration="isotonic",
            persist_bundle=False,
        )
        for partition in partitions:
            paths = _job_paths(root, derived, partition)
            if resume and paths["prediction"].is_file() and paths["metadata"].is_file():
                metadata = _verify_resumable_job(paths, config)
                job_rows.append(metadata["job_registry_row"])
                continue
            base_paths = _job_paths(root, base, partition)
            bundle = joblib.load(base_paths["bundle"])
            labels = np.asarray(bundle["inner_oof_labels"], dtype=np.int8)
            permitted = (
                len(labels) >= 500
                and int(labels.sum()) >= 50
                and int((1 - labels).sum()) >= 50
            )
            if not permitted:
                raise RuntimeError("Frozen isotonic gate unexpectedly failed for BUS-BRA.")
            calibrator = fit_isotonic(bundle["inner_oof_case_logits"], labels)
            inner_probability = calibrator.predict(bundle["inner_oof_case_logits"])
            threshold = choose_source_threshold(labels, inner_probability)
            base_prediction = pd.read_parquet(base_paths["prediction"])
            probability = calibrator.predict(base_prediction["case_logit"].to_numpy())
            predictions = _prediction_frame(
                spec=derived,
                partition=partition,
                case_ids=base_prediction["case_id"].to_numpy(dtype=np.int32),
                case_logits=base_prediction["case_logit"].to_numpy(dtype=np.float64),
                probability=probability,
                threshold=threshold,
                view_counts=base_prediction["valid_image_count"].to_numpy(dtype=np.int16),
                label_by_case=label_by_case,
            )
            registry = {
                "analysis_version": ANALYSIS_VERSION,
                "partition_id": partition["partition_id"],
                "repeat_id": partition["repeat_id"],
                "outer_fold": partition["outer_fold"],
                "config_id": derived.config_id,
                "representation_id": derived.representation_id,
                "probe_id": derived.probe_id,
                "train_case_count": len(labels),
                "test_case_count": len(predictions),
                "selected_parameter_json": "derived_from_l2_logistic",
                "selected_inner_oof_brier": case_brier(labels, inner_probability),
                "calibration": "isotonic",
                "source_fixed_threshold": threshold,
                "candidate_budget": 0,
                "bundle_persisted": False,
            }
            _write_job(
                paths,
                {
                    "predictions": predictions,
                    "bundle": None,
                    "tuning_rows": [],
                    "preprocessing_audit": [],
                    "job_registry_row": registry,
                },
                config,
            )
            job_rows.append(registry)

    fusion = config["representations"]["simple_hybrids"]["probability_average"]
    components = tuple(fusion["components"])
    derived = ModelSpec(
        config_id=f"{fusion['representation_id']}__l2_logistic_probability_average",
        representation_id=fusion["representation_id"],
        probe_id="l2_logistic_probability_average",
        components=components,
        calibration="component_platt_probability_average",
        persist_bundle=True,
    )
    component_specs = [
        ModelSpec(
            config_id=f"{representation_id}__l2_logistic",
            representation_id=representation_id,
            probe_id="l2_logistic",
            components=(representation_id,),
            persist_bundle=True,
        )
        for representation_id in components
    ]
    for partition in partitions:
        paths = _job_paths(root, derived, partition)
        if resume and paths["prediction"].is_file() and paths["metadata"].is_file():
            metadata = _verify_resumable_job(paths, config)
            job_rows.append(metadata["job_registry_row"])
            continue
        bundles = [
            joblib.load(_job_paths(root, spec, partition)["bundle"])
            for spec in component_specs
        ]
        inner_case_ids = np.asarray(bundles[0]["inner_oof_case_ids"], dtype=np.int32)
        labels = np.asarray(bundles[0]["inner_oof_labels"], dtype=np.int8)
        inner_probabilities = []
        test_frames = []
        for spec, bundle in zip(component_specs, bundles, strict=True):
            if not np.array_equal(bundle["inner_oof_case_ids"], inner_case_ids):
                raise RuntimeError("Late-fusion component inner OOF cases are not aligned.")
            inner_probabilities.append(
                bundle["calibrator"].predict(bundle["inner_oof_case_logits"])
            )
            test_frames.append(pd.read_parquet(_job_paths(root, spec, partition)["prediction"]))
        inner_probability = np.mean(np.vstack(inner_probabilities), axis=0)
        threshold = choose_source_threshold(labels, inner_probability)
        first = test_frames[0].sort_values("case_id", kind="stable").reset_index(drop=True)
        test_probabilities = []
        for frame in test_frames:
            frame = frame.sort_values("case_id", kind="stable").reset_index(drop=True)
            if not np.array_equal(frame["case_id"], first["case_id"]):
                raise RuntimeError("Late-fusion outer-test cases are not aligned.")
            test_probabilities.append(frame["calibrated_probability"].to_numpy(dtype=np.float64))
        probability = np.mean(np.vstack(test_probabilities), axis=0)
        predictions = _prediction_frame(
            spec=derived,
            partition=partition,
            case_ids=first["case_id"].to_numpy(dtype=np.int32),
            case_logits=probability_to_logit(probability),
            probability=probability,
            threshold=threshold,
            view_counts=first["valid_image_count"].to_numpy(dtype=np.int16),
            label_by_case=label_by_case,
        )
        bundle = {
            "schema_version": 1,
            "analysis_version": ANALYSIS_VERSION,
            "config": asdict(derived),
            "partition": partition,
            "component_bundle_sha256": [
                sha256_file(_job_paths(root, spec, partition)["bundle"])
                for spec in component_specs
            ],
            "source_fixed_threshold": threshold,
            "inner_oof_case_ids": inner_case_ids,
            "inner_oof_labels": labels,
            "inner_oof_probability": inner_probability,
        }
        registry = {
            "analysis_version": ANALYSIS_VERSION,
            "partition_id": partition["partition_id"],
            "repeat_id": partition["repeat_id"],
            "outer_fold": partition["outer_fold"],
            "config_id": derived.config_id,
            "representation_id": derived.representation_id,
            "probe_id": derived.probe_id,
            "train_case_count": len(labels),
            "test_case_count": len(predictions),
            "selected_parameter_json": "unweighted_component_probability_average",
            "selected_inner_oof_brier": case_brier(labels, inner_probability),
            "calibration": "component_platt_probability_average",
            "source_fixed_threshold": threshold,
            "candidate_budget": 0,
            "bundle_persisted": True,
        }
        _write_job(
            paths,
            {
                "predictions": predictions,
                "bundle": bundle,
                "tuning_rows": [],
                "preprocessing_audit": [],
                "job_registry_row": registry,
            },
            config,
        )
        job_rows.append(registry)
    return {"job_rows": job_rows, "tuning_rows": tuning_rows}


def _assemble_outputs(
    *,
    root: Path,
    config: dict[str, Any],
    splits: pd.DataFrame,
    store: CleanFeatureStore,
    tuning_rows: list[dict[str, Any]],
    job_rows: list[dict[str, Any]],
    specs: list[ModelSpec],
    partitions: list[dict[str, Any]],
) -> dict[str, Any]:
    output = root / OUTPUT
    prediction_paths = sorted((output / "chunks").glob("*.parquet"))
    predictions = pd.concat(
        [pd.read_parquet(path) for path in prediction_paths],
        ignore_index=True,
    ).sort_values(
        ["representation_id", "probe_id", "repeat_id", "outer_fold", "case_id"],
        kind="stable",
    )
    _validate_prediction_registry(predictions, config, partitions)
    predictions = _cast_case_predictions(predictions)
    predictions_path = output / "case_predictions_clean_v1.parquet"
    predictions.to_parquet(predictions_path, index=False)

    metric_rows: list[dict[str, Any]] = []
    selective_rows: list[dict[str, Any]] = []
    for _, frame in predictions.groupby(
        ["partition_id", "representation_id", "probe_id"],
        sort=True,
        observed=True,
    ):
        metric_rows.extend(prediction_metric_rows(frame))
        selective_rows.extend(selective_metric_rows(frame))
    metrics = _cast_prediction_metrics(pd.DataFrame(metric_rows))
    selective = _cast_selective_metrics(pd.DataFrame(selective_rows))
    metrics.to_parquet(output / "prediction_metrics_clean_v1.parquet", index=False)
    selective.to_parquet(output / "selective_metrics_clean_v1.parquet", index=False)

    tuning = pd.DataFrame(tuning_rows).sort_values(
        ["representation_id", "probe_id", "partition_id", "candidate_index"],
        kind="stable",
    )
    jobs = pd.DataFrame(job_rows).drop_duplicates(
        ["partition_id", "config_id"], keep="last"
    ).sort_values(["representation_id", "probe_id", "partition_id"], kind="stable")
    tuning.to_parquet(output / "tuning_registry_v1.parquet", index=False)
    jobs.to_parquet(output / "model_calibration_registry_v1.parquet", index=False)
    repeat = repeat_summary(predictions)
    repeat.to_csv(output / "repeat_summary_v1.csv", index=False, lineterminator="\n")
    decision = decision_curve_rows(predictions)
    decision.to_parquet(output / "decision_curve_v1.parquet", index=False)
    subgroup = _subgroup_metrics(root, predictions, config)
    subgroup.to_parquet(output / "subgroup_metrics_clean_v1.parquet", index=False)

    for representation_id in config["representations"]["individual_primary_probe"]:
        store.get(representation_id)
    leakage = _build_leakage_audit(
        root=root,
        config=config,
        splits=splits,
        predictions=predictions,
        jobs=jobs,
        store=store,
    )
    write_json(_json_native(leakage), output / "leakage_provenance_audit_v1.json")
    coverage = (
        predictions.groupby(
            ["representation_id", "probe_id", "repeat_id"],
            sort=True,
            observed=True,
        )
        .agg(
            cases=("case_id", "nunique"),
            valid_cases=("valid_case", "sum"),
            partitions=("partition_id", "nunique"),
        )
        .reset_index()
    )
    coverage["complete"] = (
        coverage["cases"].eq(1064)
        & coverage["valid_cases"].eq(1064)
        & coverage["partitions"].eq(5)
    )
    coverage.to_csv(output / "prediction_coverage_v1.csv", index=False, lineterminator="\n")
    if not coverage["complete"].all():
        raise RuntimeError("Phase 6 clean prediction coverage is incomplete.")
    primary = set(config["representations"]["primary_confirmatory"])
    primary_coverage = coverage.loc[
        coverage["representation_id"].isin(primary)
        & coverage["probe_id"].eq("l2_logistic")
    ]
    if len(primary_coverage) != 9 or not primary_coverage["complete"].all():
        raise RuntimeError("Confirmatory Phase 6 coverage gate failed.")
    return {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "created_utc": utc_now(),
        "status": "pass",
        "phase6_gate_passed": True,
        "phase7_fixed_pipeline_evaluation_authorized": True,
        "clean_only": True,
        "perturbed_feature_rows_read": 0,
        "external_datasets_opened": [],
        "predictions": {
            "path": _relative(predictions_path, root),
            "rows": int(len(predictions)),
            "configurations": int(
                predictions[["representation_id", "probe_id"]].drop_duplicates().shape[0]
            ),
            "sha256": sha256_file(predictions_path),
        },
        "prediction_metrics_rows": int(len(metrics)),
        "selective_metrics_rows": int(len(selective)),
        "subgroup_metrics_rows": int(len(subgroup)),
        "tuning_rows": int(len(tuning)),
        "model_partition_rows": int(len(jobs)),
        "coverage_groups": int(len(coverage)),
        "primary_coverage_groups": int(len(primary_coverage)),
        "leakage_audit": leakage,
        "unresolved_issues": [],
    }


def _repeatability_audit(
    *,
    root: Path,
    config: dict[str, Any],
    store: CleanFeatureStore,
    splits: pd.DataFrame,
    label_by_case: dict[int, int],
    specs: list[ModelSpec],
    partitions: list[dict[str, Any]],
) -> dict[str, Any]:
    anchors = [
        (
            next(
                spec
                for spec in specs
                if spec.representation_id == "radiomics_original_intratumoral_bin8"
                and spec.probe_id == "l2_logistic"
            ),
            next(partition for partition in partitions if partition["partition_id"] == "outer_r1_official_f1"),
        ),
        (
            next(
                spec
                for spec in specs
                if spec.representation_id
                == "dinov2_small_block12_lesion_patch_mean_full_frame"
                and spec.probe_id == "l2_logistic"
            ),
            next(partition for partition in partitions if partition["partition_id"] == "outer_r3_seed1702_f5"),
        ),
    ]
    rows = []
    for spec, partition in anchors:
        rerun = _fit_partition(
            root=root,
            config=config,
            store=store,
            splits=splits,
            label_by_case=label_by_case,
            spec=spec,
            partition=partition,
            persist_bundle=False,
        )
        original = pd.read_parquet(_job_paths(root, spec, partition)["prediction"]).sort_values(
            "case_id"
        )
        observed = rerun["predictions"].sort_values("case_id")
        if not np.array_equal(original["case_id"].to_numpy(), observed["case_id"].to_numpy()):
            raise RuntimeError("Repeatability audit case alignment failed.")
        logit_difference = float(
            np.max(np.abs(original["case_logit"].to_numpy() - observed["case_logit"].to_numpy()))
        )
        probability_difference = float(
            np.max(
                np.abs(
                    original["calibrated_probability"].to_numpy()
                    - observed["calibrated_probability"].to_numpy()
                )
            )
        )
        rows.append(
            {
                "config_id": spec.config_id,
                "partition_id": partition["partition_id"],
                "maximum_absolute_logit_difference": logit_difference,
                "maximum_absolute_probability_difference": probability_difference,
                "tolerance": PREDICTION_TOLERANCE,
                "passed": (
                    logit_difference <= PREDICTION_TOLERANCE
                    and probability_difference <= PREDICTION_TOLERANCE
                ),
            }
        )
    passed = all(row["passed"] for row in rows)
    report = {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "created_utc": utc_now(),
        "status": "pass" if passed else "fail",
        "refit_not_resume_only": True,
        "anchors": rows,
    }
    write_json(_json_native(report), root / OUTPUT / "repeatability_audit_v1.json")
    if not passed:
        raise RuntimeError("Phase 6 repeatability tolerance failed.")
    return report


def _prediction_frame(
    *,
    spec: ModelSpec,
    partition: dict[str, Any],
    case_ids: np.ndarray,
    case_logits: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    view_counts: np.ndarray,
    label_by_case: dict[int, int],
) -> pd.DataFrame:
    probability = np.asarray(probability, dtype=np.float64)
    predicted = (probability >= threshold).astype(np.int8)
    return pd.DataFrame(
        {
            "schema_version": np.int16(1),
            "analysis_version": ANALYSIS_VERSION,
            "partition_id": partition["partition_id"],
            "repeat_id": partition["repeat_id"],
            "outer_fold": np.int8(partition["outer_fold"]),
            "case_id": np.asarray(case_ids, dtype=np.int32),
            "representation_id": spec.representation_id,
            "probe_id": spec.probe_id,
            "condition_id": CLEAN_CONDITION,
            "replicate": np.int8(1),
            "pathology_true": [
                "malignant" if label_by_case[int(case_id)] else "benign"
                for case_id in case_ids
            ],
            "case_logit": np.asarray(case_logits, dtype=np.float64),
            "calibrated_probability": probability,
            "source_fixed_threshold": np.float64(threshold),
            "predicted_label": predicted,
            "predictive_entropy": predictive_entropy(probability),
            "valid_case": True,
            "valid_image_count": np.asarray(view_counts, dtype=np.int16),
            "invalid_reason": None,
        }
    )


def _write_job(
    paths: dict[str, Path],
    result: dict[str, Any],
    config: dict[str, Any],
) -> None:
    paths["prediction"].parent.mkdir(parents=True, exist_ok=True)
    result["predictions"].to_parquet(paths["prediction"], index=False)
    prediction_hash = sha256_file(paths["prediction"])
    bundle_hash = None
    if result["bundle"] is not None:
        paths["bundle"].parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(result["bundle"], paths["bundle"], compress=3)
        bundle_hash = sha256_file(paths["bundle"])
    metadata = {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "created_utc": utc_now(),
        "config_sha256": sha256_file(paths["root"] / CONFIG_PATH),
        "phase5_artifact_index_sha256": config["bindings"]["phase5_artifact_index_sha256"],
        "split_sha256": config["bindings"]["phase1_v2_split_sha256"],
        "prediction_path": _relative(paths["prediction"], paths["root"]),
        "prediction_sha256": prediction_hash,
        "bundle_path": (
            None if bundle_hash is None else _relative(paths["bundle"], paths["root"])
        ),
        "bundle_sha256": bundle_hash,
        "tuning_rows": result["tuning_rows"],
        "preprocessing_audit": result["preprocessing_audit"],
        "job_registry_row": result["job_registry_row"],
    }
    write_json(_json_native(metadata), paths["metadata"])


def _verify_resumable_job(
    paths: dict[str, Path],
    config: dict[str, Any],
) -> dict[str, Any]:
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    if metadata["analysis_version"] != ANALYSIS_VERSION:
        raise RuntimeError(f"Resume analysis version mismatch: {paths['metadata']}")
    if metadata["config_sha256"] != sha256_file(paths["root"] / CONFIG_PATH):
        raise RuntimeError(f"Resume config hash mismatch: {paths['metadata']}")
    if metadata["phase5_artifact_index_sha256"] != config["bindings"]["phase5_artifact_index_sha256"]:
        raise RuntimeError(f"Resume Phase 5 binding mismatch: {paths['metadata']}")
    if metadata["prediction_sha256"] != sha256_file(paths["prediction"]):
        raise RuntimeError(f"Resume prediction hash mismatch: {paths['prediction']}")
    if metadata["bundle_path"]:
        if not paths["bundle"].is_file():
            raise RuntimeError(f"Resume model bundle is missing: {paths['bundle']}")
        if metadata["bundle_sha256"] != sha256_file(paths["bundle"]):
            raise RuntimeError(f"Resume model bundle hash mismatch: {paths['bundle']}")
    return metadata


def _job_paths(
    root: Path,
    spec: ModelSpec,
    partition: dict[str, Any],
) -> dict[str, Path]:
    stem = f"{_safe_name(spec.config_id)}__{_safe_name(partition['partition_id'])}"
    return {
        "root": root,
        "prediction": root / OUTPUT / "chunks" / f"{stem}.parquet",
        "metadata": root / OUTPUT / "chunks" / f"{stem}.json",
        "bundle": root / MODEL_OUTPUT / _safe_name(spec.config_id) / f"{partition['partition_id']}.joblib",
    }


def _outer_partitions(splits: pd.DataFrame) -> list[dict[str, Any]]:
    table = (
        splits.loc[splits["partition_scope"].eq("outer")]
        [["partition_id", "repeat_id", "repeat_kind", "outer_fold"]]
        .drop_duplicates()
        .sort_values(["repeat_id", "outer_fold"], kind="stable")
    )
    return [
        {
            "partition_id": str(row.partition_id),
            "repeat_id": str(row.repeat_id),
            "repeat_kind": str(row.repeat_kind),
            "outer_fold": int(row.outer_fold),
        }
        for row in table.itertuples(index=False)
    ]


def _build_leakage_audit(
    *,
    root: Path,
    config: dict[str, Any],
    splits: pd.DataFrame,
    predictions: pd.DataFrame,
    jobs: pd.DataFrame,
    store: CleanFeatureStore,
) -> dict[str, Any]:
    _validate_split_leakage(splits)
    duplicates = predictions.duplicated(
        [
            "partition_id",
            "case_id",
            "representation_id",
            "probe_id",
            "condition_id",
            "replicate",
        ]
    )
    if duplicates.any():
        raise RuntimeError("Case prediction primary key is not unique.")
    outer_test = splits.loc[
        splits["partition_scope"].eq("outer") & splits["role"].eq("test"),
        ["partition_id", "case_id"],
    ]
    observed = predictions[["partition_id", "case_id"]].drop_duplicates()
    if not observed.merge(
        outer_test, on=["partition_id", "case_id"], how="left", indicator=True
    )["_merge"].eq("both").all():
        raise RuntimeError("A prediction is not traceable to an untouched outer-test case.")
    read_audit = pd.DataFrame(store.read_audit).drop_duplicates("representation_id")
    if not read_audit["perturbed_rows_read"].eq(0).all():
        raise RuntimeError("Phase 6 read a perturbed feature row.")
    expected_budget = {
        "l2_logistic": 5,
        "l2_logistic_pca95": 5,
        "l2_logistic_concatenation": 5,
        "linear_svm": 4,
        "rbf_svm": 6,
        "random_forest": 4,
        "xgboost": 2,
        "l2_logistic_isotonic": 0,
        "l2_logistic_probability_average": 0,
    }
    for probe_id, frame in jobs.groupby("probe_id", observed=True):
        if not frame["candidate_budget"].eq(expected_budget[probe_id]).all():
            raise RuntimeError(f"Unequal tuning budget detected for {probe_id}.")
    return {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "created_utc": utc_now(),
        "status": "pass",
        "outer_train_test_disjoint": True,
        "inner_train_validation_disjoint": True,
        "inner_partitions_outer_training_exactly": True,
        "prediction_primary_key_unique": True,
        "all_predictions_outer_test_traceable": True,
        "preprocessing_fit_scope": "training_cases_only",
        "model_fit_unit": "image_with_inverse_view_count_weights",
        "calibration_fit_scope": "outer_training_inner_oof_cases_only",
        "threshold_fit_scope": "outer_training_inner_oof_cases_only",
        "outer_test_selection_signal_used": False,
        "clean_condition_only": True,
        "perturbed_feature_rows_read": 0,
        "feature_read_audit": read_audit.to_dict("records"),
        "equal_tuning_budget_by_probe": expected_budget,
        "external_directories_opened": [],
        "phase5_artifact_index_sha256": config["bindings"]["phase5_artifact_index_sha256"],
        "split_sha256": config["bindings"]["phase1_v2_split_sha256"],
    }


def _subgroup_metrics(
    root: Path,
    predictions: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    cases = pd.read_parquet(root / "data" / "manifests" / "busbra_cases_v1.parquet")
    images = pd.read_parquet(
        root / "data" / "manifests" / "busbra_manifest_v1.parquet",
        columns=[
            "case_id",
            "decoded_image_width",
            "decoded_image_height",
            "metadata_birads",
            "metadata_histology",
        ],
    )
    image_summary = (
        images.assign(
            long_edge=images[["decoded_image_width", "decoded_image_height"]].max(axis=1)
        )
        .groupby("case_id", sort=True, observed=True)
        .agg(
            long_edge=("long_edge", "median"),
            birads=("metadata_birads", lambda values: "|".join(map(str, sorted(set(values))))),
            histology=(
                "metadata_histology",
                lambda values: "|".join(sorted({str(value) for value in values})),
            ),
        )
        .reset_index()
    )
    metadata = cases.merge(image_summary, on="case_id", validate="one_to_one")
    metadata["relative_lesion_area_quartile"] = pd.qcut(
        metadata["lesion_area_fraction_median"],
        q=4,
        labels=["Q1", "Q2", "Q3", "Q4"],
        duplicates="raise",
    ).astype(str)
    metadata["view_count_band"] = metadata["view_count"].map(
        lambda value: "one_image" if int(value) == 1 else "two_images"
    )
    metadata["image_dimension_band"] = pd.cut(
        metadata["long_edge"],
        bins=[-np.inf, 512, 1024, np.inf],
        labels=["le_512", "513_to_1024", "ge_1025"],
    ).astype(str)
    metadata["border_touching"] = metadata["border_touching_any"].map(
        {True: "yes", False: "no"}
    )
    metadata["device"] = metadata["device"].astype(str)
    metadata["birads"] = metadata["birads"].astype(str)
    metadata["histology"] = metadata["histology"].astype(str)
    primary = set(config["representations"]["primary_confirmatory"])
    selected = predictions.loc[
        predictions["representation_id"].isin(primary)
        & predictions["probe_id"].eq("l2_logistic")
    ].merge(
        metadata[
            [
                "case_id",
                "device",
                "birads",
                "relative_lesion_area_quartile",
                "view_count_band",
                "image_dimension_band",
                "border_touching",
                "histology",
            ]
        ],
        on="case_id",
        validate="many_to_one",
    )
    variables = [
        "device",
        "birads",
        "relative_lesion_area_quartile",
        "view_count_band",
        "image_dimension_band",
        "border_touching",
        "histology",
    ]
    rows: list[dict[str, Any]] = []
    from sklearn.metrics import average_precision_score, roc_auc_score

    for keys, frame in selected.groupby(
        ["partition_id", "representation_id"],
        sort=True,
        observed=True,
    ):
        for variable in variables:
            for level, subgroup in frame.groupby(variable, sort=True, observed=True):
                y = subgroup["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
                p = subgroup["calibrated_probability"].to_numpy(dtype=np.float64)
                permitted = len(y) >= 40 and int(y.sum()) >= 10 and int((1 - y).sum()) >= 10
                values = {
                    "roc_auc": float(roc_auc_score(y, p)) if permitted else np.nan,
                    "pr_auc": float(average_precision_score(y, p)) if permitted else np.nan,
                    "brier_score": float(np.mean((p - y) ** 2)) if permitted else np.nan,
                }
                for metric_id, estimate in values.items():
                    rows.append(
                        {
                            "schema_version": np.int16(1),
                            "partition_id": keys[0],
                            "representation_id": keys[1],
                            "condition_id": CLEAN_CONDITION,
                            "subgroup_variable": variable,
                            "subgroup_level": str(level),
                            "metric_id": metric_id,
                            "estimate": estimate,
                            "ci_low": np.nan,
                            "ci_high": np.nan,
                            "raw_p_value": np.nan,
                            "bh_adjusted_p_value": np.nan,
                            "n_cases": np.int32(len(y)),
                            "n_positive": np.int32(y.sum()),
                            "n_negative": np.int32((1 - y).sum()),
                            "inference_permitted": bool(permitted),
                            "status": "estimable" if permitted else "insufficient_cell",
                        }
                    )
    output = pd.DataFrame(rows)
    for column in ("schema_version",):
        output[column] = output[column].astype("int16")
    for column in ("n_cases", "n_positive", "n_negative"):
        output[column] = output[column].astype("int32")
    output["inference_permitted"] = output["inference_permitted"].astype(bool)
    return output


def _validate_prediction_registry(
    predictions: pd.DataFrame,
    config: dict[str, Any],
    partitions: list[dict[str, Any]],
) -> None:
    if set(predictions["condition_id"]) != {CLEAN_CONDITION}:
        raise RuntimeError("Phase 6 prediction registry contains a non-clean condition.")
    if not predictions["valid_case"].all() or predictions["invalid_reason"].notna().any():
        raise RuntimeError("Phase 6 clean prediction registry contains an invalid case.")
    key = [
        "partition_id",
        "case_id",
        "representation_id",
        "probe_id",
        "condition_id",
        "replicate",
    ]
    if predictions.duplicated(key).any():
        raise RuntimeError("Phase 6 prediction key is not unique.")
    counts = (
        predictions.groupby(["representation_id", "probe_id", "repeat_id"], observed=True)
        ["case_id"]
        .nunique()
    )
    if not counts.eq(1064).all():
        raise RuntimeError("Every complete Phase 6 configuration must cover all 1,064 cases.")
    if predictions["partition_id"].nunique() != len(partitions):
        raise RuntimeError("Phase 6 predictions do not cover all outer partitions.")
    if not predictions["calibrated_probability"].between(0.0, 1.0, inclusive="both").all():
        raise RuntimeError("Calibrated probabilities are outside [0, 1].")


def _validate_split_leakage(splits: pd.DataFrame) -> None:
    for partition_id, frame in splits.loc[
        splits["partition_scope"].eq("outer")
    ].groupby("partition_id", observed=True):
        train = set(frame.loc[frame["role"].eq("train"), "case_id"].astype(int))
        test = set(frame.loc[frame["role"].eq("test"), "case_id"].astype(int))
        if train & test or len(train | test) != 1064:
            raise RuntimeError(f"Outer leakage or incomplete partition: {partition_id}")
    outer_train = {
        partition_id: set(frame.loc[frame["role"].eq("train"), "case_id"].astype(int))
        for partition_id, frame in splits.loc[
            splits["partition_scope"].eq("outer")
        ].groupby("partition_id", observed=True)
    }
    for partition_id, frame in splits.loc[
        splits["partition_scope"].eq("inner")
    ].groupby("partition_id", observed=True):
        train = set(frame.loc[frame["role"].eq("train"), "case_id"].astype(int))
        validation = set(
            frame.loc[frame["role"].eq("validation"), "case_id"].astype(int)
        )
        parent = str(frame["parent_partition_id"].iloc[0])
        if train & validation or train | validation != outer_train[parent]:
            raise RuntimeError(f"Inner leakage or parent mismatch: {partition_id}")


def _xgboost_environment_gate() -> dict[str, Any]:
    import xgboost

    rng = np.random.default_rng(1729)
    features = rng.normal(size=(96, 12))
    labels = np.repeat([0, 1], 48)
    parameters = {"max_depth": 2}
    first = fit_estimator("xgboost", parameters, features, labels, np.ones(96))
    second = fit_estimator("xgboost", parameters, features, labels, np.ones(96))
    first_probability = first.predict_proba(features)[:, 1]
    second_probability = second.predict_proba(features)[:, 1]
    maximum_difference = float(np.max(np.abs(first_probability - second_probability)))
    if maximum_difference > 1e-12:
        raise RuntimeError("XGBoost determinism environment gate failed.")
    return {
        "status": "pass",
        "version": xgboost.__version__,
        "synthetic_rows": 96,
        "maximum_absolute_probability_difference": maximum_difference,
        "tolerance": 1e-12,
    }


def freeze_phase6(root: Path) -> dict[str, Any]:
    output = root / OUTPUT
    generated = sorted(
        path
        for path in output.rglob("*")
        if path.is_file() and "chunks" not in path.parts and path.suffix != ".log"
    )
    models = sorted(path for path in (root / MODEL_OUTPUT).rglob("*.joblib") if path.is_file())
    sources = [
        root / ".gitignore",
        root / "configs" / "phase6_benchmark.yaml",
        root / "protocol" / "phase6_pre_fit_clarification_v1.md",
        root / "src" / "bus_feature_reliability" / "phase5.py",
        root / "src" / "bus_feature_reliability" / "phase6.py",
        root / "src" / "bus_feature_reliability" / "phase6_features.py",
        root / "src" / "bus_feature_reliability" / "phase6_models.py",
        root / "src" / "bus_feature_reliability" / "phase6_metrics.py",
        root / "scripts" / "run_phase6.py",
        root / "scripts" / "update_phase6_notebook.py",
        root / "tests" / "test_phase5_integrity.py",
        root / "tests" / "test_phase6_integrity.py",
        root / "notebooks" / "Do Stable Features Travel Study.ipynb",
        root / "phase-6-task.md",
        root / "README.md",
        root / "paper-1.md",
        root / "artifacts" / "provenance" / "phase5_source_evolution_v1.md",
    ]
    bound = [
        root / "artifacts" / "provenance" / "phase5_artifact_hashes_v1.csv",
        root / "splits" / "paper1_outer_inner_v2.parquet",
        root / "protocol" / "statistical_analysis_plan_v1.yaml",
    ]
    phase5_snapshot = sorted(
        path
        for path in (
            root / "artifacts" / "provenance" / "phase5_source_snapshot_v1"
        ).rglob("*")
        if path.is_file()
    )
    records: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for category, paths in (
        ("generated_phase6_artifact", generated),
        ("phase6_model_bundle", models),
        ("phase6_code_protocol_test", sources),
        ("bound_frozen_input", bound),
        ("preserved_phase5_source_snapshot", phase5_snapshot),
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
                    "path": _relative(path, root),
                    "bytes": int(path.stat().st_size),
                    "sha256": sha256_file(path),
                }
            )
    table = pd.DataFrame(records).sort_values(["category", "path"], kind="stable")
    index_path = root / INDEX
    index_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(index_path, index=False, lineterminator="\n")
    digest = sha256_file(index_path)
    (root / SIDECAR).write_text(
        f"{digest}  {INDEX.as_posix()}\n",
        encoding="ascii",
    )
    return {
        "path": INDEX.as_posix(),
        "sha256": digest,
        "rows": int(len(table)),
        "model_bundles": int((table["category"] == "phase6_model_bundle").sum()),
        "source_rows": int((table["category"] == "phase6_code_protocol_test").sum()),
    }


def verify_existing_phase6(root: Path) -> dict[str, Any]:
    index_path = root / INDEX
    expected = (root / SIDECAR).read_text(encoding="ascii").split()[0]
    observed = sha256_file(index_path)
    if observed != expected:
        raise RuntimeError("Phase 6 artifact-index sidecar mismatch.")
    table = pd.read_csv(index_path)
    snapshot_source_count = 0
    for row in table.itertuples(index=False):
        relative = Path(str(row.path))
        if str(row.category) == "phase6_code_protocol_test":
            path = (
                root
                / "artifacts"
                / "provenance"
                / "phase6_source_snapshot_v1"
                / relative
            )
            snapshot_source_count += 1
        else:
            path = root / relative
        if not path.is_file() or path.stat().st_size != int(row.bytes):
            raise RuntimeError(f"Phase 6 indexed artifact missing or resized: {path}")
        if sha256_file(path) != str(row.sha256):
            raise RuntimeError(f"Phase 6 indexed artifact changed: {path}")
    if snapshot_source_count != 17:
        raise RuntimeError(
            f"Expected 17 preserved Phase 6 source rows, found {snapshot_source_count}."
        )
    ready = json.loads(
        (root / OUTPUT / "phase6_clean_benchmark_data_ready_v1.json").read_text(
            encoding="utf-8"
        )
    )
    return {
        "status": "verified_existing_phase6",
        "phase6_gate_passed": bool(ready["phase6_gate_passed"]),
        "phase7_fixed_pipeline_evaluation_authorized": bool(
            ready["phase7_fixed_pipeline_evaluation_authorized"]
        ),
        "artifact_index_sha256": observed,
        "verified_artifact_count": int(len(table)),
        "verified_snapshot_source_count": int(snapshot_source_count),
        "unresolved_issues": ready["unresolved_issues"],
    }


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
    output["valid_image_count"] = output["valid_image_count"].astype("int16")
    output["valid_case"] = output["valid_case"].astype(bool)
    return output


def _cast_prediction_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    order = [
        "schema_version",
        "analysis_domain",
        "repeat_id",
        "outer_fold",
        "held_out_device",
        "representation_id",
        "probe_id",
        "condition_id",
        "metric_id",
        "estimate",
        "n_cases",
        "n_positive",
        "n_negative",
        "threshold_source",
        "status",
        "reason",
    ]
    output = frame[order].copy()
    output["schema_version"] = output["schema_version"].astype("int16")
    output["outer_fold"] = output["outer_fold"].astype("int8")
    for column in ("n_cases", "n_positive", "n_negative"):
        output[column] = output[column].astype("int32")
    return output


def _cast_selective_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    order = [
        "schema_version",
        "partition_id",
        "representation_id",
        "probe_id",
        "condition_id",
        "metric_id",
        "coverage_target",
        "achieved_coverage",
        "estimate",
        "n_cases",
        "tie_rule",
        "status",
    ]
    output = frame[order].copy()
    output["schema_version"] = output["schema_version"].astype("int16")
    output["n_cases"] = output["n_cases"].astype("int32")
    return output


def _labels_for_cases(
    case_ids: np.ndarray,
    label_by_case: dict[int, int],
) -> np.ndarray:
    return np.asarray([label_by_case[int(case_id)] for case_id in case_ids], dtype=np.int8)


def _case_ids_hash(case_ids: Iterable[int]) -> str:
    material = "|".join(map(str, sorted(int(value) for value in case_ids)))
    return hashlib.sha256(material.encode("ascii")).hexdigest()


def _json_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_native(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_native(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    return value


def _safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in value)


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()
