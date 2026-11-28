"""Training-only ICC/CCC-filtered radiomics baseline for Phase 7."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd

from bus_feature_reliability.phase6_features import (
    aggregate_case_logits,
    fit_processor,
    inverse_view_weights,
)
from bus_feature_reliability.phase6_metrics import repeat_summary
from bus_feature_reliability.phase6_models import (
    choose_source_threshold,
    decision_logits,
    fit_estimator,
    fit_platt,
    predictive_entropy,
)
from bus_feature_reliability.phase7_features import (
    CLEAN_CONDITION,
    ConditionKey,
    FrozenConditionStore,
    case_mean_matrix,
    icc_a1_columns,
    lin_ccc_columns,
    mean_aligned_matrices,
)


ANALYSIS_VERSION = "phase7_fixed_pipeline_reliability_v1"
RADIOMICS_ID = "radiomics_original_intratumoral_bin8"
BASELINE_ID = "radiomics_stability_filtered_train_only"
PROBE_ID = "l2_logistic_stability_filtered"
H1_CONDITION = "signed_distance_boundary_jitter_0.10_req"
H2_CONDITION = "zero_outside_lesion_plus_0.25_req_ring"


def run_stability_filtered_baseline(
    root: Path,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit the supporting baseline with the filter nested inside calibration folds."""

    cases = pd.read_parquet(
        root / "data" / "manifests" / "busbra_cases_v1.parquet",
        columns=["case_id", "pathology"],
    )
    label_by_case = {
        int(row.case_id): int(str(row.pathology) == "malignant")
        for row in cases.itertuples(index=False)
    }
    splits = pd.read_parquet(root / "splits" / "paper1_outer_inner_v2.parquet")
    store = FrozenConditionStore(root)
    matrices = store.load_representation(RADIOMICS_ID)
    clean = matrices[ConditionKey(CLEAN_CONDITION, 1)]
    h1_parts = [matrices[ConditionKey(H1_CONDITION, replicate)] for replicate in (1, 2, 3)]
    h1 = mean_aligned_matrices(h1_parts)
    h2 = matrices[ConditionKey(H2_CONDITION, 1)]
    prediction_rows: list[pd.DataFrame] = []
    registry_rows: list[dict[str, Any]] = []
    for partition in _outer_partitions(splits):
        partition_id = partition["partition_id"]
        phase6_bundle = joblib.load(_bundle_path(root, partition_id))
        parameters = dict(phase6_bundle["selected_parameters"])
        inner = splits.loc[
            splits["partition_scope"].eq("inner") & splits["parent_partition_id"].eq(partition_id)
        ]
        oof_case_ids: list[np.ndarray] = []
        oof_logits: list[np.ndarray] = []
        inner_estimable = True
        for inner_partition_id in sorted(inner["partition_id"].unique()):
            train_cases = _partition_cases(inner, inner_partition_id, "train")
            validation_cases = _partition_cases(inner, inner_partition_id, "validation")
            processor = fit_processor(clean, train_cases)
            stable_mask, stability = _stable_mask(
                clean,
                h1,
                h2,
                train_cases,
                processor.selected_indices,
            )
            retained = int(stable_mask.sum())
            registry_rows.append(
                _registry_row(
                    partition_id=partition_id,
                    scope="inner_calibration",
                    inner_partition_id=inner_partition_id,
                    case_count=len(train_cases),
                    input_features=len(processor.selected_indices),
                    retained_features=retained,
                    stability=stability,
                    estimable=retained >= 5,
                )
            )
            if retained < 5:
                inner_estimable = False
                break
            train_index = clean.indices_for_cases(train_cases)
            validation_index = clean.indices_for_cases(validation_cases)
            x_train = processor.transform(clean.values[train_index])[:, stable_mask]
            x_validation = processor.transform(clean.values[validation_index])[:, stable_mask]
            estimator = fit_estimator(
                "l2_logistic",
                parameters,
                x_train,
                np.asarray(
                    [label_by_case[int(case_id)] for case_id in clean.case_ids[train_index]],
                    dtype=np.int8,
                ),
                inverse_view_weights(clean.case_ids[train_index]),
            )
            image_logits = decision_logits(
                estimator,
                "l2_logistic",
                x_validation,
            )
            case_ids, case_logits, _ = aggregate_case_logits(
                clean.case_ids[validation_index],
                image_logits,
            )
            oof_case_ids.append(case_ids)
            oof_logits.append(case_logits)
        if not inner_estimable:
            registry_rows.append(
                _registry_row(
                    partition_id=partition_id,
                    scope="outer_final",
                    inner_partition_id=None,
                    case_count=0,
                    input_features=0,
                    retained_features=0,
                    stability={},
                    estimable=False,
                    reason="fewer_than_five_features_in_an_inner_training_fold",
                )
            )
            continue
        calibration_case_ids = np.concatenate(oof_case_ids)
        calibration_logits = np.concatenate(oof_logits)
        order = np.argsort(calibration_case_ids, kind="stable")
        calibration_case_ids = calibration_case_ids[order]
        calibration_logits = calibration_logits[order]
        train_cases = _partition_cases(splits, partition_id, "train")
        if not np.array_equal(
            calibration_case_ids,
            np.asarray(train_cases, dtype=np.int32),
        ):
            raise RuntimeError("Stability-filtered inner-OOF coverage is incomplete.")
        calibration_labels = np.asarray(
            [label_by_case[int(case_id)] for case_id in calibration_case_ids],
            dtype=np.int8,
        )
        calibrator = fit_platt(calibration_logits, calibration_labels)
        calibration_probability = calibrator.predict(calibration_logits)
        threshold = choose_source_threshold(calibration_labels, calibration_probability)

        processor = phase6_bundle["processors"][0]
        stable_mask, stability = _stable_mask(
            clean,
            h1,
            h2,
            train_cases,
            processor.selected_indices,
        )
        retained = int(stable_mask.sum())
        registry_rows.append(
            _registry_row(
                partition_id=partition_id,
                scope="outer_final",
                inner_partition_id=None,
                case_count=len(train_cases),
                input_features=len(processor.selected_indices),
                retained_features=retained,
                stability=stability,
                estimable=retained >= 5,
            )
        )
        if retained < 5:
            continue
        train_index = clean.indices_for_cases(train_cases)
        x_train = processor.transform(clean.values[train_index])[:, stable_mask]
        estimator = fit_estimator(
            "l2_logistic",
            parameters,
            x_train,
            np.asarray(
                [label_by_case[int(case_id)] for case_id in clean.case_ids[train_index]],
                dtype=np.int8,
            ),
            inverse_view_weights(clean.case_ids[train_index]),
        )
        test_cases = _partition_cases(splits, partition_id, "test")
        for condition_id, matrix in (
            (CLEAN_CONDITION, clean),
            (H2_CONDITION, h2),
        ):
            test_index = matrix.indices_for_cases(test_cases)
            logits = decision_logits(
                estimator,
                "l2_logistic",
                processor.transform(matrix.values[test_index])[:, stable_mask],
            )
            prediction_rows.append(
                _prediction_frame(
                    partition=partition,
                    condition_id=condition_id,
                    replicate=1,
                    image_case_ids=matrix.case_ids[test_index],
                    image_logits=logits,
                    calibrator=calibrator,
                    threshold=threshold,
                    label_by_case=label_by_case,
                )
            )
        h1_logits: list[np.ndarray] = []
        h1_image_cases: np.ndarray | None = None
        for matrix in h1_parts:
            test_index = matrix.indices_for_cases(test_cases)
            image_cases = matrix.case_ids[test_index]
            if h1_image_cases is None:
                h1_image_cases = image_cases
            elif not np.array_equal(h1_image_cases, image_cases):
                raise RuntimeError("Stability-filtered H1 image alignment failed.")
            h1_logits.append(
                decision_logits(
                    estimator,
                    "l2_logistic",
                    processor.transform(matrix.values[test_index])[:, stable_mask],
                )
            )
        prediction_rows.append(
            _prediction_frame(
                partition=partition,
                condition_id=H1_CONDITION,
                replicate=0,
                image_case_ids=np.asarray(h1_image_cases, dtype=np.int32),
                image_logits=np.mean(np.stack(h1_logits, axis=0), axis=0),
                calibrator=calibrator,
                threshold=threshold,
                label_by_case=label_by_case,
            )
        )
    registry = pd.DataFrame(registry_rows)
    predictions = (
        pd.concat(prediction_rows, ignore_index=True) if prediction_rows else pd.DataFrame()
    )
    if predictions.empty:
        return predictions, registry, pd.DataFrame()
    summary = repeat_summary(predictions)
    summary["analysis_version"] = ANALYSIS_VERSION
    return predictions, registry, summary


def _stable_mask(
    clean: Any,
    h1: Any,
    h2: Any,
    case_ids: Iterable[int],
    selected_indices: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    observed, clean_values = case_mean_matrix(clean, case_ids)
    h1_cases, h1_values = case_mean_matrix(h1, case_ids)
    h2_cases, h2_values = case_mean_matrix(h2, case_ids)
    if not np.array_equal(observed, h1_cases) or not np.array_equal(observed, h2_cases):
        raise RuntimeError("Stability-filtered feature case alignment failed.")
    clean_selected = clean_values[:, selected_indices]
    h1_selected = h1_values[:, selected_indices]
    h2_selected = h2_values[:, selected_indices]
    ccc_h1 = lin_ccc_columns(clean_selected, h1_selected)
    ccc_h2 = lin_ccc_columns(clean_selected, h2_selected)
    icc = icc_a1_columns(np.stack([clean_selected, h1_selected, h2_selected], axis=1))
    minimum_ccc = np.minimum(ccc_h1, ccc_h2)
    mask = np.isfinite(minimum_ccc) & np.isfinite(icc) & (minimum_ccc >= 0.75) & (icc >= 0.75)
    return mask, {
        "median_minimum_ccc": float(np.nanmedian(minimum_ccc)),
        "median_icc_a1": float(np.nanmedian(icc)),
        "stable_fraction": float(np.mean(mask)),
    }


def _prediction_frame(
    *,
    partition: dict[str, Any],
    condition_id: str,
    replicate: int,
    image_case_ids: np.ndarray,
    image_logits: np.ndarray,
    calibrator: Any,
    threshold: float,
    label_by_case: dict[int, int],
) -> pd.DataFrame:
    case_ids, case_logits, view_counts = aggregate_case_logits(
        image_case_ids,
        image_logits,
    )
    probability = calibrator.predict(case_logits)
    return pd.DataFrame(
        {
            "schema_version": np.int16(1),
            "analysis_version": ANALYSIS_VERSION,
            "partition_id": partition["partition_id"],
            "repeat_id": partition["repeat_id"],
            "outer_fold": np.int8(partition["outer_fold"]),
            "case_id": case_ids.astype(np.int32),
            "representation_id": BASELINE_ID,
            "probe_id": PROBE_ID,
            "condition_id": condition_id,
            "replicate": np.int8(replicate),
            "pathology_true": [
                "malignant" if label_by_case[int(case_id)] else "benign" for case_id in case_ids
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


def _registry_row(
    *,
    partition_id: str,
    scope: str,
    inner_partition_id: str | None,
    case_count: int,
    input_features: int,
    retained_features: int,
    stability: dict[str, float],
    estimable: bool,
    reason: str | None = None,
) -> dict[str, Any]:
    return {
        "analysis_version": ANALYSIS_VERSION,
        "partition_id": partition_id,
        "scope": scope,
        "inner_partition_id": inner_partition_id,
        "training_case_count": case_count,
        "input_selected_features": input_features,
        "retained_stable_features": retained_features,
        "median_minimum_ccc": stability.get("median_minimum_ccc", np.nan),
        "median_icc_a1": stability.get("median_icc_a1", np.nan),
        "stable_fraction": stability.get("stable_fraction", np.nan),
        "minimum_required_features": 5,
        "estimable": estimable,
        "reason": reason
        if reason is not None
        else (None if estimable else "fewer_than_five_stable_features"),
    }


def _outer_partitions(splits: pd.DataFrame) -> list[dict[str, Any]]:
    table = (
        splits.loc[splits["partition_scope"].eq("outer")][
            ["partition_id", "repeat_id", "outer_fold"]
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
    return tuple(
        sorted(
            splits.loc[
                splits["partition_id"].eq(partition_id) & splits["role"].eq(role),
                "case_id",
            ]
            .astype(int)
            .unique()
            .tolist()
        )
    )


def _bundle_path(root: Path, partition_id: str) -> Path:
    return (
        root
        / "artifacts"
        / "models"
        / "phase6"
        / f"{RADIOMICS_ID}__l2_logistic"
        / f"{partition_id}.joblib"
    )
