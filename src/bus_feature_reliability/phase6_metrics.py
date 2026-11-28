"""Registered clean prediction, calibration, threshold, and selective metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    roc_auc_score,
)

from bus_feature_reliability.phase6_models import probability_to_logit


TIE_RULE = "include_equal_uncertainty_as_one_block"
THRESHOLD_SOURCE = "outer_training_inner_oof_target_sensitivity_0.95"


def prediction_metric_rows(predictions: pd.DataFrame) -> list[dict[str, Any]]:
    valid = predictions.loc[predictions["valid_case"]].copy()
    y = valid["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
    p = valid["calibrated_probability"].to_numpy(dtype=np.float64)
    predicted = valid["predicted_label"].to_numpy(dtype=np.int8)
    threshold = float(valid["source_fixed_threshold"].iloc[0])
    base = {
        "schema_version": np.int16(1),
        "analysis_domain": "repeated_outer",
        "repeat_id": str(valid["repeat_id"].iloc[0]),
        "outer_fold": np.int8(valid["outer_fold"].iloc[0]),
        "held_out_device": None,
        "representation_id": str(valid["representation_id"].iloc[0]),
        "probe_id": str(valid["probe_id"].iloc[0]),
        "condition_id": str(valid["condition_id"].iloc[0]),
        "n_cases": np.int32(len(valid)),
        "n_positive": np.int32(y.sum()),
        "n_negative": np.int32((1 - y).sum()),
        "threshold_source": THRESHOLD_SOURCE,
    }
    intercept, slope = calibration_intercept_slope(y, p)
    true_positive = int(np.sum((predicted == 1) & (y == 1)))
    false_positive = int(np.sum((predicted == 1) & (y == 0)))
    true_negative = int(np.sum((predicted == 0) & (y == 0)))
    false_negative = int(np.sum((predicted == 0) & (y == 1)))
    values: dict[str, float] = {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier_score": float(np.mean((p - y) ** 2)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "sensitivity": _safe_ratio(true_positive, true_positive + false_negative),
        "specificity": _safe_ratio(true_negative, true_negative + false_positive),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "matthews_correlation_coefficient": float(matthews_corrcoef(y, predicted)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "positive_predictive_value": float(
            precision_score(y, predicted, zero_division=np.nan)
        ),
        "negative_predictive_value": _safe_ratio(
            true_negative, true_negative + false_negative
        ),
        "net_benefit_at_source_fixed_threshold": float(
            true_positive / len(y)
            - false_positive / len(y) * threshold / (1.0 - threshold)
        ),
    }
    rows = []
    for metric_id, estimate in values.items():
        finite = bool(np.isfinite(estimate))
        rows.append(
            {
                **base,
                "metric_id": metric_id,
                "estimate": float(estimate) if finite else np.nan,
                "status": "estimable" if finite else "invalid",
                "reason": None if finite else "zero_denominator_or_unidentifiable",
            }
        )
    return rows


def selective_metric_rows(predictions: pd.DataFrame) -> list[dict[str, Any]]:
    valid = predictions.loc[predictions["valid_case"]].copy()
    y = valid["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
    p = valid["calibrated_probability"].to_numpy(dtype=np.float64)
    predicted = valid["predicted_label"].to_numpy(dtype=np.int8)
    uncertainty = valid["predictive_entropy"].to_numpy(dtype=np.float64)
    brier_loss = (p - y) ** 2
    error_loss = (predicted != y).astype(np.float64)
    brier_curve = tie_block_risk_curve(uncertainty, brier_loss)
    error_curve = tie_block_risk_curve(uncertainty, error_loss)
    base = {
        "schema_version": np.int16(1),
        "partition_id": str(valid["partition_id"].iloc[0]),
        "representation_id": str(valid["representation_id"].iloc[0]),
        "probe_id": str(valid["probe_id"].iloc[0]),
        "condition_id": str(valid["condition_id"].iloc[0]),
        "n_cases": np.int32(len(valid)),
        "tie_rule": TIE_RULE,
        "status": "estimable",
    }
    rows: list[dict[str, Any]] = [
        _selective_row(
            base,
            metric_id="aug_rc",
            coverage_target=np.nan,
            achieved_coverage=1.0,
            estimate=integrate_risk_curve(brier_curve),
        ),
        _selective_row(
            base,
            metric_id="aurc",
            coverage_target=np.nan,
            achieved_coverage=1.0,
            estimate=integrate_risk_curve(error_curve),
        ),
    ]
    incorrect = error_loss.astype(np.int8)
    failure_auc = (
        float(roc_auc_score(incorrect, uncertainty))
        if np.unique(incorrect).size == 2
        else np.nan
    )
    rows.append(
        _selective_row(
            base,
            metric_id="failure_detection_roc_auc",
            coverage_target=np.nan,
            achieved_coverage=1.0,
            estimate=failure_auc,
            status="estimable" if np.isfinite(failure_auc) else "invalid",
        )
    )
    for target in (0.80, 0.90, 0.95):
        achieved_brier, brier = risk_at_coverage(brier_curve, target)
        achieved_error, error = risk_at_coverage(error_curve, target)
        rows.append(
            _selective_row(
                base,
                metric_id="brier_at_coverage",
                coverage_target=target,
                achieved_coverage=achieved_brier,
                estimate=brier,
            )
        )
        rows.append(
            _selective_row(
                base,
                metric_id="error_at_coverage",
                coverage_target=target,
                achieved_coverage=achieved_error,
                estimate=error,
            )
        )
    for limit in (0.05, 0.10, 0.20):
        achieved = coverage_at_error_limit(error_curve, limit)
        rows.append(
            _selective_row(
                base,
                metric_id=f"coverage_at_error_limit_{limit:.2f}",
                coverage_target=np.nan,
                achieved_coverage=achieved,
                estimate=achieved,
            )
        )
    return rows


def tie_block_risk_curve(
    uncertainty: np.ndarray,
    loss: np.ndarray,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "uncertainty": np.asarray(uncertainty, dtype=np.float64),
            "loss": np.asarray(loss, dtype=np.float64),
        }
    ).sort_values("uncertainty", kind="stable")
    grouped = (
        frame.groupby("uncertainty", sort=True, observed=True)
        .agg(block_count=("loss", "size"), block_loss=("loss", "sum"))
        .reset_index()
    )
    grouped["retained_count"] = grouped["block_count"].cumsum()
    grouped["retained_loss"] = grouped["block_loss"].cumsum()
    grouped["coverage"] = grouped["retained_count"] / len(frame)
    grouped["risk"] = grouped["retained_loss"] / grouped["retained_count"]
    return grouped[["uncertainty", "coverage", "risk", "retained_count"]]


def integrate_risk_curve(curve: pd.DataFrame) -> float:
    coverage = np.concatenate([[0.0], curve["coverage"].to_numpy(dtype=np.float64)])
    risk = np.concatenate([[0.0], curve["risk"].to_numpy(dtype=np.float64)])
    return float(np.trapz(risk, coverage))


def risk_at_coverage(curve: pd.DataFrame, target: float) -> tuple[float, float]:
    eligible = curve.loc[curve["coverage"] >= target]
    row = eligible.iloc[0] if not eligible.empty else curve.iloc[-1]
    return float(row["coverage"]), float(row["risk"])


def coverage_at_error_limit(curve: pd.DataFrame, error_limit: float) -> float:
    eligible = curve.loc[curve["risk"] <= error_limit, "coverage"]
    return float(eligible.max()) if not eligible.empty else 0.0


def calibration_intercept_slope(
    labels: np.ndarray,
    probability: np.ndarray,
) -> tuple[float, float]:
    labels = np.asarray(labels, dtype=np.int8)
    logits = probability_to_logit(probability).reshape(-1, 1)
    if np.unique(labels).size < 2 or np.unique(logits).size < 2:
        return np.nan, np.nan
    model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=5000,
        tol=1e-8,
        random_state=1729,
    )
    model.fit(logits, labels)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def repeat_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    keys = ["repeat_id", "representation_id", "probe_id", "condition_id"]
    for key, frame in predictions.groupby(keys, sort=True, observed=True):
        y = frame["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
        p = frame["calibrated_probability"].to_numpy(dtype=np.float64)
        predicted = frame["predicted_label"].to_numpy(dtype=np.int8)
        intercept, slope = calibration_intercept_slope(y, p)
        values = {
            "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p),
            "brier_score": np.mean((p - y) ** 2),
            "calibration_intercept": intercept,
            "calibration_slope": slope,
            "balanced_accuracy": balanced_accuracy_score(y, predicted),
            "matthews_correlation_coefficient": matthews_corrcoef(y, predicted),
        }
        for metric_id, estimate in values.items():
            rows.append(
                {
                    "analysis_version": "phase6_clean_nested_v1",
                    "repeat_id": key[0],
                    "repeat_kind": (
                        "official_fold_audit" if key[0] == "r1_official" else "regenerated"
                    ),
                    "representation_id": key[1],
                    "probe_id": key[2],
                    "condition_id": key[3],
                    "metric_id": metric_id,
                    "estimate": float(estimate),
                    "n_cases": int(len(frame)),
                    "n_positive": int(y.sum()),
                    "n_negative": int((1 - y).sum()),
                }
            )
    return pd.DataFrame(rows)


def decision_curve_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    keys = ["repeat_id", "representation_id", "probe_id", "condition_id"]
    thresholds = np.round(np.arange(0.05, 0.501, 0.01), 2)
    for key, frame in predictions.groupby(keys, sort=True, observed=True):
        y = frame["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
        p = frame["calibrated_probability"].to_numpy(dtype=np.float64)
        n = len(y)
        prevalence = float(y.mean())
        for threshold in thresholds:
            predicted = p >= threshold
            true_positive = int(np.sum(predicted & (y == 1)))
            false_positive = int(np.sum(predicted & (y == 0)))
            weight = threshold / (1.0 - threshold)
            rows.extend(
                [
                    {
                        "repeat_id": key[0],
                        "representation_id": key[1],
                        "probe_id": key[2],
                        "condition_id": key[3],
                        "probability_threshold": threshold,
                        "strategy": "model",
                        "net_benefit": true_positive / n - false_positive / n * weight,
                    },
                    {
                        "repeat_id": key[0],
                        "representation_id": key[1],
                        "probe_id": key[2],
                        "condition_id": key[3],
                        "probability_threshold": threshold,
                        "strategy": "treat_all",
                        "net_benefit": prevalence - (1.0 - prevalence) * weight,
                    },
                    {
                        "repeat_id": key[0],
                        "representation_id": key[1],
                        "probe_id": key[2],
                        "condition_id": key[3],
                        "probability_threshold": threshold,
                        "strategy": "treat_none",
                        "net_benefit": 0.0,
                    },
                ]
            )
    return pd.DataFrame(rows)


def _safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else np.nan


def _selective_row(
    base: dict[str, Any],
    *,
    metric_id: str,
    coverage_target: float,
    achieved_coverage: float,
    estimate: float,
    status: str = "estimable",
) -> dict[str, Any]:
    return {
        **base,
        "metric_id": metric_id,
        "coverage_target": coverage_target,
        "achieved_coverage": achieved_coverage,
        "estimate": estimate,
        "status": status,
    }
