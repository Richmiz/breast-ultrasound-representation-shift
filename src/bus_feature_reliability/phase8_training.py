"""Leakage-safe Phase 8 device holdout and device-decoding training."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from bus_feature_reliability.phase6_features import (
    FeatureMatrix,
    aggregate_case_logits,
    fit_processor,
    inverse_view_weights,
    transform_components,
)
from bus_feature_reliability.phase6_models import (
    ModelSpec,
    case_brier,
    choose_source_threshold,
    decision_logits,
    fit_estimator,
    fit_platt,
    parameter_grid,
    parameter_key,
    predictive_entropy,
    unscaled_probability,
)
from bus_feature_reliability.phase7_features import ConditionKey


ANALYSIS_VERSION = "phase8_device_transport_v1"
CLEAN_KEY = ConditionKey("clean_reference", 1)
H1_CONDITION = "signed_distance_boundary_jitter_0.10_req"
H2_CONDITION = "zero_outside_lesion_plus_0.25_req_ring"


def build_device_holdout_splits(
    cases: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Create the frozen leave-one-device-out and source inner-fold registry."""

    rows: list[dict[str, Any]] = []
    case_ids = cases["case_id"].astype(int).to_numpy()
    for device in config["devices"]:
        target = str(device["device"])
        holdout_id = f"holdout_{_safe_name(device['device_label']).lower()}"
        target_mask = cases["device"].eq(target).to_numpy()
        observed = cases.loc[target_mask]
        _validate_expected_device_counts(observed, device)
        for case in cases.itertuples(index=False):
            rows.append(
                _split_row(
                    holdout_id=holdout_id,
                    held_out_device=target,
                    device_label=str(device["device_label"]),
                    device_role=str(device["role"]),
                    partition_scope="outer",
                    inner_fold=None,
                    role="test" if str(case.device) == target else "train",
                    case=case,
                )
            )
        source = cases.loc[~target_mask].reset_index(drop=True)
        stratification = source["pathology"].astype(str) + "|" + source["device"].astype(str)
        splitter = StratifiedGroupKFold(
            n_splits=int(config["holdout_model"]["inner_folds"]),
            shuffle=True,
            random_state=int(device["inner_seed"]),
        )
        observed_validation: set[int] = set()
        for inner_fold, (train_index, valid_index) in enumerate(
            splitter.split(
                source,
                stratification,
                groups=source["split_group_id"],
            ),
            start=1,
        ):
            fold_train = source.iloc[train_index]
            fold_valid = source.iloc[valid_index]
            if set(fold_train["case_id"]) & set(fold_valid["case_id"]):
                raise RuntimeError(f"Phase 8 inner overlap for {holdout_id}.")
            observed_validation.update(fold_valid["case_id"].astype(int).tolist())
            train_ids = set(fold_train["case_id"].astype(int))
            for case in source.itertuples(index=False):
                rows.append(
                    _split_row(
                        holdout_id=holdout_id,
                        held_out_device=target,
                        device_label=str(device["device_label"]),
                        device_role=str(device["role"]),
                        partition_scope="inner",
                        inner_fold=inner_fold,
                        role="train" if int(case.case_id) in train_ids else "validation",
                        case=case,
                    )
                )
        expected_source = set(case_ids[~target_mask].tolist())
        if observed_validation != expected_source:
            raise RuntimeError(f"Phase 8 inner validation coverage failed: {holdout_id}")
    output = pd.DataFrame(rows)
    output["schema_version"] = output["schema_version"].astype("int16")
    output["inner_fold"] = output["inner_fold"].astype("Int8")
    output["case_id"] = output["case_id"].astype("int32")
    output["split_group_id"] = output["split_group_id"].astype("int32")
    _validate_device_split_registry(output, config)
    return output


def fit_representation_device_holdouts(
    *,
    representation_id: str,
    matrices: dict[ConditionKey, FeatureMatrix],
    cases: pd.DataFrame,
    split_registry: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Fit all four held-out-device malignancy pipelines for one representation."""

    clean = matrices[CLEAN_KEY]
    h1 = [matrices[ConditionKey(H1_CONDITION, replicate)] for replicate in (1, 2, 3)]
    h2 = matrices[ConditionKey(H2_CONDITION, 1)]
    predictions: list[pd.DataFrame] = []
    tuning: list[dict[str, Any]] = []
    source_drift: list[dict[str, Any]] = []
    registries: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    bundles: dict[str, Any] = {}
    label_by_case = {
        int(row.case_id): int(str(row.pathology) == "malignant")
        for row in cases.itertuples(index=False)
    }
    for device in config["devices"]:
        result = fit_one_device_holdout(
            representation_id=representation_id,
            clean=clean,
            h1=h1,
            h2=h2,
            cases=cases,
            split_registry=split_registry,
            device=device,
            label_by_case=label_by_case,
        )
        predictions.append(result["predictions"])
        tuning.extend(result["tuning_rows"])
        source_drift.extend(result["source_drift_rows"])
        registries.append(result["registry"])
        audits.extend(result["preprocessing_audit"])
        bundles[str(device["device_label"])] = result["bundle"]
    return {
        "predictions": pd.concat(predictions, ignore_index=True),
        "tuning": pd.DataFrame(tuning),
        "source_drift": pd.DataFrame(source_drift),
        "registry": pd.DataFrame(registries),
        "preprocessing_audit": audits,
        "bundles": bundles,
    }


def fit_one_device_holdout(
    *,
    representation_id: str,
    clean: FeatureMatrix,
    h1: list[FeatureMatrix],
    h2: FeatureMatrix,
    cases: pd.DataFrame,
    split_registry: pd.DataFrame,
    device: dict[str, Any],
    label_by_case: dict[int, int],
) -> dict[str, Any]:
    """Fit one nested device holdout without reading target-device outcomes in training."""

    holdout_id = f"holdout_{_safe_name(device['device_label']).lower()}"
    split = split_registry.loc[split_registry["holdout_id"].eq(holdout_id)]
    outer = split.loc[split["partition_scope"].eq("outer")]
    train_cases = outer.loc[outer["role"].eq("train"), "case_id"].astype(int).tolist()
    test_cases = outer.loc[outer["role"].eq("test"), "case_id"].astype(int).tolist()
    if set(train_cases) & set(test_cases):
        raise RuntimeError(f"Device train/test overlap: {holdout_id}")
    target_cases = set(cases.loc[cases["device"].eq(device["device"]), "case_id"].astype(int))
    if set(train_cases) & target_cases or set(test_cases) != target_cases:
        raise RuntimeError(f"Target device entered training or left testing: {holdout_id}")
    spec = ModelSpec(
        config_id=f"{representation_id}__l2_logistic__{holdout_id}",
        representation_id=representation_id,
        probe_id="l2_logistic",
        components=(representation_id,),
        persist_bundle=True,
    )
    grids = parameter_grid("l2_logistic")
    candidate_outputs: list[list[dict[str, np.ndarray]]] = [[] for _ in grids]
    preprocessing_audit: list[dict[str, Any]] = []
    inner = split.loc[split["partition_scope"].eq("inner")]
    for inner_fold in sorted(inner["inner_fold"].dropna().astype(int).unique()):
        fold = inner.loc[inner["inner_fold"].eq(inner_fold)]
        fold_train = fold.loc[fold["role"].eq("train"), "case_id"].astype(int).tolist()
        fold_valid = fold.loc[fold["role"].eq("validation"), "case_id"].astype(int).tolist()
        if set(fold_train) | set(fold_valid) != set(train_cases):
            raise RuntimeError(f"Inner device split does not partition source: {holdout_id}")
        processor = fit_processor(clean, fold_train, use_pca=False)
        preprocessing_audit.append(
            {
                "holdout_id": holdout_id,
                "scope": "inner",
                "inner_fold": inner_fold,
                "training_case_ids_sha256": _case_ids_hash(fold_train),
                "validation_case_ids_sha256": _case_ids_hash(fold_valid),
                "component": processor.audit_record(),
            }
        )
        x_train, _, train_image_cases = transform_components([clean], [processor], fold_train)
        x_valid, _, valid_image_cases = transform_components([clean], [processor], fold_valid)
        h1_valid = [transform_components([matrix], [processor], fold_valid)[0] for matrix in h1]
        h2_valid = transform_components([h2], [processor], fold_valid)[0]
        for candidate_index, parameters in enumerate(grids):
            estimator = fit_estimator(
                "l2_logistic",
                parameters,
                x_train,
                _labels_for_cases(train_image_cases, label_by_case),
                inverse_view_weights(train_image_cases),
            )
            clean_image_logits = decision_logits(estimator, "l2_logistic", x_valid)
            h1_image_logits = np.mean(
                np.stack(
                    [decision_logits(estimator, "l2_logistic", values) for values in h1_valid],
                    axis=0,
                ),
                axis=0,
            )
            h2_image_logits = decision_logits(estimator, "l2_logistic", h2_valid)
            case_ids, clean_logits, _ = aggregate_case_logits(valid_image_cases, clean_image_logits)
            h1_case_ids, h1_logits, _ = aggregate_case_logits(valid_image_cases, h1_image_logits)
            h2_case_ids, h2_logits, _ = aggregate_case_logits(valid_image_cases, h2_image_logits)
            if not (
                np.array_equal(case_ids, h1_case_ids) and np.array_equal(case_ids, h2_case_ids)
            ):
                raise RuntimeError("Phase 8 source-drift case alignment failed.")
            candidate_outputs[candidate_index].append(
                {
                    "case_ids": case_ids,
                    "clean_logits": clean_logits,
                    "h1_logits": h1_logits,
                    "h2_logits": h2_logits,
                    "labels": _labels_for_cases(case_ids, label_by_case),
                }
            )
    tuning_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    for candidate_index, (parameters, fold_outputs) in enumerate(
        zip(grids, candidate_outputs, strict=True)
    ):
        combined = {
            name: np.concatenate([row[name] for row in fold_outputs])
            for name in (
                "case_ids",
                "clean_logits",
                "h1_logits",
                "h2_logits",
                "labels",
            )
        }
        order = np.argsort(combined["case_ids"], kind="stable")
        combined = {name: values[order] for name, values in combined.items()}
        if set(combined["case_ids"].tolist()) != set(train_cases) or len(
            combined["case_ids"]
        ) != len(train_cases):
            raise RuntimeError(f"Device inner OOF coverage failed: {holdout_id}")
        score = case_brier(combined["labels"], unscaled_probability(combined["clean_logits"]))
        candidate = {
            **combined,
            "candidate_index": candidate_index,
            "parameters": parameters,
            "selection_score": score,
        }
        candidates.append(candidate)
        tuning_rows.append(
            {
                "analysis_version": ANALYSIS_VERSION,
                "holdout_id": holdout_id,
                "held_out_device": str(device["device_label"]),
                "representation_id": representation_id,
                "probe_id": "l2_logistic",
                "candidate_index": candidate_index,
                "parameter_json": parameter_key(parameters),
                "inner_oof_case_brier": score,
                "selected": False,
                "inner_oof_case_count": len(combined["case_ids"]),
            }
        )
    selected = min(
        candidates,
        key=lambda row: (float(row["selection_score"]), int(row["candidate_index"])),
    )
    tuning_rows[int(selected["candidate_index"])]["selected"] = True
    calibrator = fit_platt(selected["clean_logits"], selected["labels"])
    inner_clean_probability = calibrator.predict(selected["clean_logits"])
    threshold = choose_source_threshold(selected["labels"], inner_clean_probability)
    source_drift_rows = []
    for condition_id, logits in (
        (H1_CONDITION, selected["h1_logits"]),
        (H2_CONDITION, selected["h2_logits"]),
    ):
        perturbed_probability = calibrator.predict(logits)
        source_drift_rows.append(
            {
                "schema_version": 1,
                "analysis_version": ANALYSIS_VERSION,
                "holdout_id": holdout_id,
                "held_out_device": str(device["device_label"]),
                "device_role": str(device["role"]),
                "representation_id": representation_id,
                "condition_id": condition_id,
                "mean_absolute_probability_drift": float(
                    np.mean(np.abs(perturbed_probability - inner_clean_probability))
                ),
                "n_source_cases": len(train_cases),
                "status": "estimable",
                "reason": None,
            }
        )
    processor = fit_processor(clean, train_cases, use_pca=False)
    preprocessing_audit.append(
        {
            "holdout_id": holdout_id,
            "scope": "outer_final",
            "inner_fold": None,
            "training_case_ids_sha256": _case_ids_hash(train_cases),
            "test_case_ids_sha256": _case_ids_hash(test_cases),
            "component": processor.audit_record(),
        }
    )
    x_train, _, train_image_cases = transform_components([clean], [processor], train_cases)
    x_test, _, test_image_cases = transform_components([clean], [processor], test_cases)
    estimator = fit_estimator(
        "l2_logistic",
        selected["parameters"],
        x_train,
        _labels_for_cases(train_image_cases, label_by_case),
        inverse_view_weights(train_image_cases),
    )
    image_logits = decision_logits(estimator, "l2_logistic", x_test)
    case_ids, case_logits, view_counts = aggregate_case_logits(test_image_cases, image_logits)
    probability = calibrator.predict(case_logits)
    predictions = _holdout_prediction_frame(
        representation_id=representation_id,
        holdout_id=holdout_id,
        device=device,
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
        "holdout_id": holdout_id,
        "held_out_device": str(device["device"]),
        "device_label": str(device["device_label"]),
        "device_role": str(device["role"]),
        "selected_parameters": selected["parameters"],
        "processor": processor,
        "estimator": estimator,
        "calibrator": calibrator,
        "source_fixed_threshold": threshold,
        "inner_oof_case_ids": selected["case_ids"],
        "inner_oof_clean_case_logits": selected["clean_logits"],
        "inner_oof_labels": selected["labels"],
        "train_case_ids_sha256": _case_ids_hash(train_cases),
        "test_case_ids_sha256": _case_ids_hash(test_cases),
    }
    registry = {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "holdout_id": holdout_id,
        "held_out_device": str(device["device_label"]),
        "device_role": str(device["role"]),
        "representation_id": representation_id,
        "probe_id": "l2_logistic",
        "train_case_count": len(train_cases),
        "test_case_count": len(test_cases),
        "selected_parameter_json": parameter_key(selected["parameters"]),
        "selected_inner_oof_brier": float(selected["selection_score"]),
        "calibration": "platt_training_devices_inner_oof",
        "source_fixed_threshold": threshold,
        "candidate_budget": len(grids),
        "bundle_persisted": True,
    }
    return {
        "predictions": predictions,
        "tuning_rows": tuning_rows,
        "source_drift_rows": source_drift_rows,
        "registry": registry,
        "preprocessing_audit": preprocessing_audit,
        "bundle": bundle,
    }


def fit_device_decoder(
    *,
    representation_id: str,
    clean: FeatureMatrix,
    cases: pd.DataFrame,
    repeated_splits: pd.DataFrame,
) -> dict[str, Any]:
    """Fit grouped nested multinomial device probes on all 15 outer partitions."""

    device_by_case = {int(row.case_id): str(row.device) for row in cases.itertuples(index=False)}
    all_devices = tuple(sorted(cases["device"].astype(str).unique()))
    predictions: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    outer = repeated_splits.loc[repeated_splits["partition_scope"].eq("outer")]
    partitions = (
        outer[["partition_id", "repeat_id", "outer_fold"]]
        .drop_duplicates()
        .sort_values(["repeat_id", "outer_fold"], kind="stable")
    )
    grid = (0.01, 0.1, 1.0, 10.0, 100.0)
    for partition in partitions.itertuples(index=False):
        partition_rows = outer.loc[outer["partition_id"].eq(partition.partition_id)]
        train_cases = (
            partition_rows.loc[partition_rows["role"].eq("train"), "case_id"].astype(int).tolist()
        )
        test_cases = (
            partition_rows.loc[partition_rows["role"].eq("test"), "case_id"].astype(int).tolist()
        )
        inner = repeated_splits.loc[
            repeated_splits["partition_scope"].eq("inner")
            & repeated_splits["parent_partition_id"].eq(partition.partition_id)
        ]
        candidate_scores: list[list[float]] = [[] for _ in grid]
        for inner_fold in sorted(inner["inner_fold"].dropna().astype(int).unique()):
            fold = inner.loc[inner["inner_fold"].eq(inner_fold)]
            fold_train = fold.loc[fold["role"].eq("train"), "case_id"].astype(int).tolist()
            fold_valid = fold.loc[fold["role"].eq("validation"), "case_id"].astype(int).tolist()
            processor = fit_processor(clean, fold_train, use_pca=False)
            audits.append(
                {
                    "partition_id": str(partition.partition_id),
                    "scope": "device_decoder_inner",
                    "inner_fold": inner_fold,
                    "training_case_ids_sha256": _case_ids_hash(fold_train),
                    "validation_case_ids_sha256": _case_ids_hash(fold_valid),
                    "component": processor.audit_record(),
                }
            )
            x_train, _, train_image_cases = transform_components([clean], [processor], fold_train)
            x_valid, _, valid_image_cases = transform_components([clean], [processor], fold_valid)
            y_train = np.asarray([device_by_case[int(case_id)] for case_id in train_image_cases])
            for candidate_index, c_value in enumerate(grid):
                estimator = _fit_device_estimator(
                    x_train,
                    y_train,
                    inverse_view_weights(train_image_cases),
                    c_value,
                )
                case_ids, case_logits = _aggregate_multiclass_logits(
                    valid_image_cases,
                    estimator.decision_function(x_valid),
                )
                aligned = _align_class_logits(case_logits, estimator.classes_, all_devices)
                predicted = np.asarray(all_devices)[np.argmax(aligned, axis=1)]
                truth = np.asarray([device_by_case[int(case_id)] for case_id in case_ids])
                candidate_scores[candidate_index].append(
                    float(balanced_accuracy_score(truth, predicted))
                )
        means = [float(np.mean(values)) for values in candidate_scores]
        selected_index = min(range(len(grid)), key=lambda index: (-means[index], index))
        for candidate_index, (c_value, score) in enumerate(zip(grid, means, strict=True)):
            tuning_rows.append(
                {
                    "analysis_version": ANALYSIS_VERSION,
                    "partition_id": str(partition.partition_id),
                    "repeat_id": str(partition.repeat_id),
                    "outer_fold": int(partition.outer_fold),
                    "representation_id": representation_id,
                    "probe_id": "multinomial_l2_logistic",
                    "candidate_index": candidate_index,
                    "parameter_json": f'{{"C":{c_value}}}',
                    "inner_oof_balanced_accuracy": score,
                    "selected": candidate_index == selected_index,
                }
            )
        processor = fit_processor(clean, train_cases, use_pca=False)
        audits.append(
            {
                "partition_id": str(partition.partition_id),
                "scope": "device_decoder_outer_final",
                "inner_fold": None,
                "training_case_ids_sha256": _case_ids_hash(train_cases),
                "test_case_ids_sha256": _case_ids_hash(test_cases),
                "component": processor.audit_record(),
            }
        )
        x_train, _, train_image_cases = transform_components([clean], [processor], train_cases)
        x_test, _, test_image_cases = transform_components([clean], [processor], test_cases)
        estimator = _fit_device_estimator(
            x_train,
            np.asarray([device_by_case[int(case_id)] for case_id in train_image_cases]),
            inverse_view_weights(train_image_cases),
            grid[selected_index],
        )
        case_ids, case_logits = _aggregate_multiclass_logits(
            test_image_cases,
            estimator.decision_function(x_test),
        )
        aligned = _align_class_logits(case_logits, estimator.classes_, all_devices)
        predicted = np.asarray(all_devices)[np.argmax(aligned, axis=1)]
        for case_id, predicted_device in zip(case_ids, predicted, strict=True):
            truth = device_by_case[int(case_id)]
            predictions.append(
                {
                    "schema_version": 1,
                    "analysis_version": ANALYSIS_VERSION,
                    "partition_id": str(partition.partition_id),
                    "repeat_id": str(partition.repeat_id),
                    "outer_fold": int(partition.outer_fold),
                    "case_id": int(case_id),
                    "representation_id": representation_id,
                    "probe_id": "multinomial_l2_logistic",
                    "device_true": truth,
                    "device_predicted": str(predicted_device),
                    "correct": bool(truth == str(predicted_device)),
                }
            )
    output = pd.DataFrame(predictions)
    if output.groupby(["repeat_id", "case_id"]).size().ne(1).any():
        raise RuntimeError("Device-decoding OOF registry lacks one row per repeat-case.")
    return {
        "predictions": output,
        "tuning": pd.DataFrame(tuning_rows),
        "preprocessing_audit": audits,
    }


def _holdout_prediction_frame(
    *,
    representation_id: str,
    holdout_id: str,
    device: dict[str, Any],
    case_ids: np.ndarray,
    case_logits: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    view_counts: np.ndarray,
    label_by_case: dict[int, int],
) -> pd.DataFrame:
    predicted = (probability >= threshold).astype(np.int8)
    return pd.DataFrame(
        {
            "schema_version": np.int16(1),
            "analysis_version": ANALYSIS_VERSION,
            "partition_id": holdout_id,
            "holdout_id": holdout_id,
            "held_out_device": str(device["device_label"]),
            "held_out_device_exact": str(device["device"]),
            "device_role": str(device["role"]),
            "case_id": case_ids.astype(np.int32),
            "representation_id": representation_id,
            "probe_id": "l2_logistic",
            "condition_id": "clean_reference",
            "pathology_true": [
                "malignant" if label_by_case[int(case_id)] else "benign" for case_id in case_ids
            ],
            "case_logit": case_logits.astype(np.float64),
            "calibrated_probability": probability.astype(np.float64),
            "source_fixed_threshold": np.float64(threshold),
            "predicted_label": predicted,
            "predictive_entropy": predictive_entropy(probability),
            "valid_case": True,
            "valid_image_count": view_counts.astype(np.int16),
            "invalid_reason": None,
        }
    )


def _fit_device_estimator(
    features: np.ndarray,
    labels: np.ndarray,
    sample_weight: np.ndarray,
    c_value: float,
) -> LogisticRegression:
    estimator = LogisticRegression(
        penalty="l2",
        solver="lbfgs",
        C=float(c_value),
        fit_intercept=True,
        class_weight="balanced",
        max_iter=5000,
        tol=1e-6,
        random_state=1729,
    )
    estimator.fit(features, labels, sample_weight=sample_weight)
    return estimator


def _aggregate_multiclass_logits(
    case_ids: np.ndarray,
    logits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = np.column_stack([-logits, logits])
    frame = pd.DataFrame(logits)
    frame.insert(0, "case_id", np.asarray(case_ids, dtype=np.int32))
    grouped = frame.groupby("case_id", sort=True, observed=True).mean()
    return (
        grouped.index.to_numpy(dtype=np.int32),
        grouped.to_numpy(dtype=np.float64),
    )


def _align_class_logits(
    logits: np.ndarray,
    observed_classes: Iterable[str],
    expected_classes: tuple[str, ...],
) -> np.ndarray:
    observed = tuple(map(str, observed_classes))
    if set(observed) != set(expected_classes):
        raise RuntimeError(
            f"Device decoder class coverage changed: {observed} vs {expected_classes}"
        )
    order = [observed.index(value) for value in expected_classes]
    return logits[:, order]


def _labels_for_cases(
    case_ids: Iterable[int],
    label_by_case: dict[int, int],
) -> np.ndarray:
    return np.asarray([label_by_case[int(value)] for value in case_ids], dtype=np.int8)


def _case_ids_hash(case_ids: Iterable[int]) -> str:
    material = "|".join(map(str, sorted(map(int, case_ids))))
    return hashlib.sha256(material.encode("ascii")).hexdigest()


def _split_row(
    *,
    holdout_id: str,
    held_out_device: str,
    device_label: str,
    device_role: str,
    partition_scope: str,
    inner_fold: int | None,
    role: str,
    case: Any,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "analysis_version": ANALYSIS_VERSION,
        "holdout_id": holdout_id,
        "held_out_device": held_out_device,
        "device_label": device_label,
        "device_role": device_role,
        "partition_scope": partition_scope,
        "inner_fold": inner_fold,
        "role": role,
        "case_id": int(case.case_id),
        "split_group_id": int(case.split_group_id),
        "pathology": str(case.pathology),
        "source_device": str(case.device),
    }


def _validate_expected_device_counts(
    frame: pd.DataFrame,
    device: dict[str, Any],
) -> None:
    observed = {
        "expected_cases": int(len(frame)),
        "expected_benign": int(frame["pathology"].eq("benign").sum()),
        "expected_malignant": int(frame["pathology"].eq("malignant").sum()),
    }
    for key, value in observed.items():
        if value != int(device[key]):
            raise RuntimeError(
                f"Frozen device composition changed for {device['device_label']}: "
                f"{key}={value}, expected {device[key]}"
            )


def _validate_device_split_registry(
    frame: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    if frame["holdout_id"].nunique() != 4:
        raise RuntimeError("Phase 8 requires exactly four device holdouts.")
    for device in config["devices"]:
        holdout_id = f"holdout_{_safe_name(device['device_label']).lower()}"
        part = frame.loc[frame["holdout_id"].eq(holdout_id)]
        outer = part.loc[part["partition_scope"].eq("outer")]
        inner = part.loc[part["partition_scope"].eq("inner")]
        if len(outer) != 1064 or outer["case_id"].nunique() != 1064:
            raise RuntimeError(f"Outer device split coverage failed: {holdout_id}")
        if inner["inner_fold"].nunique() != 3:
            raise RuntimeError(f"Inner device split count failed: {holdout_id}")
        validation = inner.loc[inner["role"].eq("validation")]
        source_count = int(outer["role"].eq("train").sum())
        if validation["case_id"].nunique() != source_count or len(validation) != source_count:
            raise RuntimeError(f"Inner validation coverage failed: {holdout_id}")
        train_groups = set(outer.loc[outer["role"].eq("train"), "split_group_id"].astype(int))
        test_groups = set(outer.loc[outer["role"].eq("test"), "split_group_id"].astype(int))
        if train_groups & test_groups:
            raise RuntimeError(f"Split group crossed device holdout: {holdout_id}")


def _safe_name(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_" for character in value
    )
