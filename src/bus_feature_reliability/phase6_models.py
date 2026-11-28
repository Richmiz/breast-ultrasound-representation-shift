"""Deterministic low-capacity probes and calibration for Phase 6."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC


EPSILON = 1e-12


@dataclass(frozen=True)
class ModelSpec:
    config_id: str
    representation_id: str
    probe_id: str
    components: tuple[str, ...]
    use_pca: bool = False
    calibration: str = "platt"
    persist_bundle: bool = False


@dataclass
class PlattCalibrator:
    model: LogisticRegression

    def predict(self, logits: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(np.asarray(logits).reshape(-1, 1))[:, 1]


@dataclass
class IsotonicCalibrator:
    model: IsotonicRegression

    def predict(self, logits: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(np.asarray(logits)), dtype=np.float64)


def parameter_grid(probe_id: str) -> list[dict[str, Any]]:
    if probe_id in {"l2_logistic", "l2_logistic_pca95", "l2_logistic_concatenation"}:
        return [{"C": value} for value in (0.01, 0.1, 1.0, 10.0, 100.0)]
    if probe_id == "linear_svm":
        return [{"C": value} for value in (0.01, 0.1, 1.0, 10.0)]
    if probe_id == "rbf_svm":
        return [
            {"C": c_value, "gamma": gamma}
            for c_value in (0.1, 1.0, 10.0)
            for gamma in ("scale", 0.01)
        ]
    if probe_id == "random_forest":
        return [
            {"max_depth": depth, "min_samples_leaf": leaf}
            for depth in (None, 10)
            for leaf in (1, 5)
        ]
    if probe_id == "xgboost":
        return [{"max_depth": depth} for depth in (2, 4)]
    raise ValueError(f"Unknown probe grid: {probe_id}")


def parameter_key(parameters: dict[str, Any]) -> str:
    return json.dumps(parameters, sort_keys=True, separators=(",", ":"))


def make_estimator(probe_id: str, parameters: dict[str, Any]) -> Any:
    if probe_id in {"l2_logistic", "l2_logistic_pca95", "l2_logistic_concatenation"}:
        return LogisticRegression(
            penalty="l2",
            solver="liblinear",
            C=float(parameters["C"]),
            fit_intercept=True,
            class_weight=None,
            max_iter=5000,
            tol=1e-6,
            random_state=1729,
        )
    if probe_id == "linear_svm":
        return LinearSVC(
            C=float(parameters["C"]),
            class_weight=None,
            max_iter=10000,
            random_state=1729,
            dual="auto",
        )
    if probe_id == "rbf_svm":
        return SVC(
            C=float(parameters["C"]),
            gamma=parameters["gamma"],
            probability=False,
            class_weight=None,
            random_state=1729,
        )
    if probe_id == "random_forest":
        return RandomForestClassifier(
            n_estimators=500,
            max_depth=parameters["max_depth"],
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            max_features="sqrt",
            class_weight=None,
            n_jobs=2,
            random_state=1729,
        )
    if probe_id == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=200,
            max_depth=int(parameters["max_depth"]),
            learning_rate=0.05,
            subsample=1.0,
            colsample_bytree=1.0,
            min_child_weight=1,
            reg_lambda=1.0,
            n_jobs=2,
            random_state=1729,
            tree_method="hist",
            eval_metric="logloss",
        )
    raise ValueError(f"Unknown probe: {probe_id}")


def fit_estimator(
    probe_id: str,
    parameters: dict[str, Any],
    features: np.ndarray,
    labels: np.ndarray,
    sample_weight: np.ndarray,
) -> Any:
    estimator = make_estimator(probe_id, parameters)
    estimator.fit(features, labels, sample_weight=sample_weight)
    return estimator


def decision_logits(estimator: Any, probe_id: str, features: np.ndarray) -> np.ndarray:
    if probe_id in {
        "l2_logistic",
        "l2_logistic_pca95",
        "l2_logistic_concatenation",
        "linear_svm",
        "rbf_svm",
    }:
        logits = estimator.decision_function(features)
    else:
        probability = estimator.predict_proba(features)[:, 1]
        logits = probability_to_logit(probability)
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    if not np.isfinite(logits).all():
        raise RuntimeError(f"Probe produced non-finite logits: {probe_id}")
    return logits


def fit_platt(logits: np.ndarray, labels: np.ndarray) -> PlattCalibrator:
    model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        fit_intercept=True,
        max_iter=5000,
        tol=1e-8,
        random_state=1729,
    )
    model.fit(np.asarray(logits).reshape(-1, 1), np.asarray(labels, dtype=np.int8))
    return PlattCalibrator(model=model)


def fit_isotonic(logits: np.ndarray, labels: np.ndarray) -> IsotonicCalibrator:
    model = IsotonicRegression(out_of_bounds="clip", increasing=True)
    model.fit(np.asarray(logits), np.asarray(labels, dtype=np.int8))
    return IsotonicCalibrator(model=model)


def unscaled_probability(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    positive = values >= 0
    output = np.empty_like(values)
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    output[~positive] = exp_values / (1.0 + exp_values)
    return np.clip(output, EPSILON, 1.0 - EPSILON)


def probability_to_logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probability, dtype=np.float64), EPSILON, 1.0 - EPSILON)
    return np.log(clipped / (1.0 - clipped))


def case_brier(labels: np.ndarray, probability: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.float64)
    probability = np.asarray(probability, dtype=np.float64)
    return float(np.mean((probability - labels) ** 2))


def choose_source_threshold(
    labels: np.ndarray,
    probability: np.ndarray,
    *,
    target_sensitivity: float = 0.95,
) -> float:
    labels = np.asarray(labels, dtype=np.int8)
    probability = np.asarray(probability, dtype=np.float64)
    positives = int(labels.sum())
    if positives == 0:
        raise RuntimeError("Source threshold is not estimable without a positive training case.")
    valid: list[float] = []
    for threshold in np.unique(probability):
        predicted = probability >= threshold
        sensitivity = float(np.sum(predicted & (labels == 1)) / positives)
        if sensitivity >= target_sensitivity:
            valid.append(float(threshold))
    if not valid:
        raise RuntimeError("No unique training probability satisfies the sensitivity target.")
    return max(valid)


def predictive_entropy(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probability, dtype=np.float64), EPSILON, 1.0 - EPSILON)
    entropy = -(clipped * np.log2(clipped) + (1.0 - clipped) * np.log2(1.0 - clipped))
    return np.clip(entropy, 0.0, 1.0)
