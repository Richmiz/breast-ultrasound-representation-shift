"""Device-transport metrics and case-bootstrap helpers for Phase 8."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
)

from bus_feature_reliability.phase6_metrics import (
    calibration_intercept_slope,
    integrate_risk_curve,
    tie_block_risk_curve,
)
from bus_feature_reliability.phase6_models import probability_to_logit


def binary_device_metrics(frame: pd.DataFrame) -> dict[str, float]:
    """Compute the registered case-level transport metrics."""

    valid = frame.loc[frame["valid_case"]].copy()
    y = valid["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
    probability = valid["calibrated_probability"].to_numpy(dtype=np.float64)
    predicted = valid["predicted_label"].to_numpy(dtype=np.int8)
    uncertainty = valid["predictive_entropy"].to_numpy(dtype=np.float64)
    intercept, slope = calibration_intercept_slope(y, probability)
    true_positive = int(np.sum((predicted == 1) & (y == 1)))
    false_positive = int(np.sum((predicted == 1) & (y == 0)))
    true_negative = int(np.sum((predicted == 0) & (y == 0)))
    false_negative = int(np.sum((predicted == 0) & (y == 1)))
    brier_loss = (probability - y) ** 2
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
        "brier_score": float(np.mean(brier_loss)),
        "calibration_intercept": float(intercept),
        "calibration_slope": float(slope),
        "sensitivity": _safe_ratio(true_positive, true_positive + false_negative),
        "specificity": _safe_ratio(true_negative, true_negative + false_positive),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "matthews_correlation_coefficient": float(matthews_corrcoef(y, predicted)),
        "aug_rc": integrate_risk_curve(tie_block_risk_curve(uncertainty, brier_loss)),
    }


def internal_repeat_metrics(frame: pd.DataFrame) -> dict[str, float]:
    """Compute one Phase 6 repeat-level reference from clean OOF predictions."""

    return binary_device_metrics(frame)


def bootstrap_device_metrics(
    frame: pd.DataFrame,
    *,
    metric_ids: Iterable[str],
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    """Pathology-stratified case bootstrap for one representation-device pair."""

    metric_ids = tuple(metric_ids)
    y = frame["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
    probability = frame["calibrated_probability"].to_numpy(dtype=np.float64)
    predicted = frame["predicted_label"].to_numpy(dtype=np.int8)
    uncertainty = frame["predictive_entropy"].to_numpy(dtype=np.float64)
    strata = [np.flatnonzero(y == value) for value in (0, 1)]
    if any(len(index) == 0 for index in strata):
        raise RuntimeError("Device bootstrap requires both pathology classes.")
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []
    for bootstrap_id in range(1, replicates + 1):
        sampled = np.concatenate(
            [rng.choice(index, size=len(index), replace=True) for index in strata]
        )
        sampled_y = y[sampled]
        sampled_probability = probability[sampled]
        sampled_predicted = predicted[sampled]
        sampled_uncertainty = uncertainty[sampled]
        values = _bootstrap_metric_values(
            sampled_y,
            sampled_probability,
            sampled_predicted,
            sampled_uncertainty,
        )
        for metric_id in metric_ids:
            rows.append(
                {
                    "bootstrap_id": bootstrap_id,
                    "metric_id": metric_id,
                    "estimate": float(values[metric_id]),
                }
            )
    return pd.DataFrame(rows)


def adverse_degradation(
    metric_id: str,
    held_out_estimate: float,
    internal_estimate: float,
) -> float:
    """Return a positive value when the registered H5 direction worsens."""

    if metric_id in {"brier_score", "aug_rc"}:
        return float(held_out_estimate - internal_estimate)
    if metric_id == "calibration_slope":
        return float(abs(held_out_estimate - 1.0) - abs(internal_estimate - 1.0))
    if metric_id in {
        "roc_auc",
        "pr_auc",
        "sensitivity",
        "specificity",
        "balanced_accuracy",
        "matthews_correlation_coefficient",
    }:
        return float(internal_estimate - held_out_estimate)
    if metric_id == "calibration_intercept":
        return float(abs(held_out_estimate) - abs(internal_estimate))
    raise ValueError(f"No frozen degradation direction for metric: {metric_id}")


def repeated_device_decoding_balanced_accuracy(
    frame: pd.DataFrame,
) -> tuple[float, dict[str, float]]:
    """Mean the three frozen repeat-level device-decoding estimates."""

    by_repeat: dict[str, float] = {}
    for repeat_id, part in frame.groupby("repeat_id", sort=True, observed=True):
        by_repeat[str(repeat_id)] = float(
            balanced_accuracy_score(part["device_true"], part["device_predicted"])
        )
    return float(np.mean(list(by_repeat.values()))), by_repeat


def bootstrap_device_decoding(
    frame: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> np.ndarray:
    """Device-stratified case bootstrap of the mean repeated balanced accuracy."""

    devices = sorted(frame["device_true"].unique())
    case_table = frame[["case_id", "device_true"]].drop_duplicates()
    if case_table["case_id"].nunique() * frame["repeat_id"].nunique() != len(frame):
        raise RuntimeError("Device-decoding predictions lack repeat-by-case coverage.")
    case_by_device = {
        device: case_table.loc[case_table["device_true"].eq(device), "case_id"].to_numpy(
            dtype=np.int32
        )
        for device in devices
    }
    indexed = frame.set_index(["repeat_id", "case_id"]).sort_index()
    repeats = sorted(frame["repeat_id"].unique())
    rng = np.random.default_rng(seed)
    output = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sampled_cases = np.concatenate(
            [rng.choice(cases, size=len(cases), replace=True) for cases in case_by_device.values()]
        )
        estimates = []
        for repeat_id in repeats:
            sampled = indexed.loc[(repeat_id, sampled_cases), :].reset_index()
            estimates.append(
                balanced_accuracy_score(sampled["device_true"], sampled["device_predicted"])
            )
        output[index] = float(np.mean(estimates))
    return output


def _bootstrap_metric_values(
    labels: np.ndarray,
    probability: np.ndarray,
    predicted: np.ndarray,
    uncertainty: np.ndarray,
) -> dict[str, float]:
    true_positive = int(np.sum((predicted == 1) & (labels == 1)))
    false_positive = int(np.sum((predicted == 1) & (labels == 0)))
    true_negative = int(np.sum((predicted == 0) & (labels == 0)))
    false_negative = int(np.sum((predicted == 0) & (labels == 1)))
    brier_loss = (probability - labels) ** 2
    intercept, slope = _fast_calibration_intercept_slope(labels, probability)
    return {
        "roc_auc": float(roc_auc_score(labels, probability)),
        "pr_auc": float(average_precision_score(labels, probability)),
        "brier_score": float(np.mean(brier_loss)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "sensitivity": _safe_ratio(true_positive, true_positive + false_negative),
        "specificity": _safe_ratio(true_negative, true_negative + false_positive),
        "balanced_accuracy": float(
            0.5
            * (
                _safe_ratio(true_positive, true_positive + false_negative)
                + _safe_ratio(true_negative, true_negative + false_positive)
            )
        ),
        "matthews_correlation_coefficient": float(matthews_corrcoef(labels, predicted)),
        "aug_rc": integrate_risk_curve(tie_block_risk_curve(uncertainty, brier_loss)),
    }


def _fast_calibration_intercept_slope(
    labels: np.ndarray,
    probability: np.ndarray,
) -> tuple[float, float]:
    """Unpenalized two-parameter logistic calibration fit via Newton updates."""

    x = probability_to_logit(probability)
    design = np.column_stack([np.ones(len(x), dtype=np.float64), x])
    beta = np.array([0.0, 1.0], dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    for _ in range(40):
        eta = np.clip(design @ beta, -35.0, 35.0)
        fitted = 1.0 / (1.0 + np.exp(-eta))
        weight = np.clip(fitted * (1.0 - fitted), 1e-10, None)
        gradient = design.T @ (labels - fitted)
        information = design.T @ (design * weight[:, None])
        information.flat[::3] += 1e-10
        try:
            step = np.linalg.solve(information, gradient)
        except np.linalg.LinAlgError:
            return np.nan, np.nan
        beta += step
        if float(np.max(np.abs(step))) < 1e-8:
            break
        if not np.isfinite(beta).all() or float(np.max(np.abs(beta))) > 1e5:
            return np.nan, np.nan
    return float(beta[0]), float(beta[1])


def _safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else np.nan
