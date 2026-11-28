"""Clean-only feature loading and fold-contained Phase 6 preprocessing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler

from bus_feature_reliability.representation_pilot import decode_embedding


CLEAN_CONDITION = "clean_reference"
RADIOMICS_ID = "radiomics_original_intratumoral_bin8"
RADIOMICS_METADATA = {
    "schema_version",
    "extraction_version",
    "image_id",
    "case_id",
    "representation_id",
    "condition_id",
    "condition_instance_id",
    "replicate",
    "input_image_sha256",
    "input_mask_sha256",
    "rendered_image_sha256",
    "rendered_mask_sha256",
    "recipe_sha256",
}
FAMILY_ORDER = {
    "firstorder": 0,
    "glcm": 1,
    "glrlm": 2,
    "glszm": 3,
    "gldm": 4,
    "ngtdm": 5,
    "shape2D": 6,
}


@dataclass(frozen=True)
class FeatureMatrix:
    representation_id: str
    kind: str
    image_ids: np.ndarray
    case_ids: np.ndarray
    values: np.ndarray
    feature_names: tuple[str, ...]

    def indices_for_cases(self, case_ids: Iterable[int]) -> np.ndarray:
        wanted = np.fromiter((int(value) for value in case_ids), dtype=np.int32)
        return np.flatnonzero(np.isin(self.case_ids, wanted))


@dataclass
class FeatureProcessor:
    kind: str
    feature_names_in: tuple[str, ...]
    selected_indices: np.ndarray
    imputation_values: np.ndarray
    scaler: RobustScaler | StandardScaler
    pca: PCA | None
    fit_case_ids: tuple[int, ...]
    missing_fraction: np.ndarray
    removed_missing: tuple[str, ...]
    removed_constant: tuple[str, ...]
    removed_near_zero_variance: tuple[str, ...]
    removed_correlation: tuple[str, ...]

    @property
    def output_dimension(self) -> int:
        if self.pca is not None:
            return int(self.pca.n_components_)
        return int(len(self.selected_indices))

    def transform(self, values: np.ndarray) -> np.ndarray:
        selected = np.asarray(values[:, self.selected_indices], dtype=np.float64)
        missing = ~np.isfinite(selected)
        if missing.any():
            selected = selected.copy()
            selected[missing] = np.take(self.imputation_values, np.nonzero(missing)[1])
        scaled = self.scaler.transform(selected)
        if self.pca is not None:
            scaled = self.pca.transform(scaled)
        if not np.isfinite(scaled).all():
            raise RuntimeError("Fold-contained preprocessing produced a non-finite value.")
        return np.asarray(scaled, dtype=np.float64)

    def audit_record(self) -> dict[str, Any]:
        fit_case_material = "|".join(map(str, self.fit_case_ids))
        return {
            "kind": self.kind,
            "fit_case_count": len(self.fit_case_ids),
            "fit_case_ids_sha256": hashlib.sha256(
                fit_case_material.encode("ascii")
            ).hexdigest(),
            "input_dimension": len(self.feature_names_in),
            "selected_dimension": int(len(self.selected_indices)),
            "output_dimension": self.output_dimension,
            "removed_missing": list(self.removed_missing),
            "removed_constant": list(self.removed_constant),
            "removed_near_zero_variance": list(self.removed_near_zero_variance),
            "removed_correlation": list(self.removed_correlation),
            "pca_components": None if self.pca is None else int(self.pca.n_components_),
            "pca_explained_variance": (
                None
                if self.pca is None
                else float(np.sum(self.pca.explained_variance_ratio_))
            ),
        }


class CleanFeatureStore:
    """Lazily decode only `clean_reference` rows from frozen Phase 5 stores."""

    def __init__(self, root: Path, allowed_representations: Iterable[str]) -> None:
        self.root = root
        self.allowed = set(allowed_representations)
        self._cache: dict[str, FeatureMatrix] = {}
        manifest = pd.read_parquet(
            root / "data" / "manifests" / "busbra_manifest_v1.parquet",
            columns=["image_id", "case_id"],
        ).sort_values("image_id", kind="stable")
        self.expected_image_ids = manifest["image_id"].astype(str).to_numpy()
        self.expected_case_ids = manifest["case_id"].astype(np.int32).to_numpy()
        if len(manifest) != 1875 or manifest["case_id"].nunique() != 1064:
            raise RuntimeError("Canonical BUS-BRA manifest count changed.")
        self.read_audit: list[dict[str, Any]] = []

    def get(self, representation_id: str) -> FeatureMatrix:
        if representation_id not in self.allowed:
            raise ValueError(f"Representation is outside the frozen Phase 6 scope: {representation_id}")
        if representation_id not in self._cache:
            self._cache[representation_id] = self._load(representation_id)
        return self._cache[representation_id]

    def _load(self, representation_id: str) -> FeatureMatrix:
        if representation_id == RADIOMICS_ID:
            return self._load_radiomics(representation_id)
        return self._load_embedding(representation_id)

    def _load_radiomics(self, representation_id: str) -> FeatureMatrix:
        path = self.root / "artifacts" / "features" / "phase5" / "radiomics_primary_v1.parquet"
        schema_names = pq.ParquetFile(path).schema_arrow.names
        feature_names = sorted(
            (name for name in schema_names if name not in RADIOMICS_METADATA),
            key=_radiomics_feature_sort_key,
        )
        columns = ["image_id", "case_id", "condition_id", "condition_instance_id", *feature_names]
        frame = pq.read_table(
            path,
            columns=columns,
            filters=[
                ("representation_id", "=", representation_id),
                ("condition_id", "=", CLEAN_CONDITION),
                ("condition_instance_id", "=", CLEAN_CONDITION),
                ("replicate", "=", 1),
            ],
        ).to_pandas()
        matrix = self._validate_and_order(
            frame=frame,
            representation_id=representation_id,
            kind="radiomics",
            feature_names=feature_names,
        )
        self.read_audit.append(_read_record(path, representation_id, len(frame)))
        return matrix

    def _load_embedding(self, representation_id: str) -> FeatureMatrix:
        if representation_id.startswith("dinov2_"):
            filename = "dinov2_v1.parquet"
        elif representation_id.startswith("biomedclip_"):
            filename = "biomedclip_v1.parquet"
        elif representation_id.startswith("efficientnet_"):
            filename = "efficientnet_b0_v1.parquet"
        else:
            raise ValueError(f"Unknown frozen representation store: {representation_id}")
        path = self.root / "artifacts" / "embeddings" / "phase5" / filename
        frame = pq.read_table(
            path,
            columns=[
                "image_id",
                "case_id",
                "condition_id",
                "condition_instance_id",
                "replicate",
                "dimension",
                "storage_dtype",
                "embedding_bytes",
                "finite",
            ],
            filters=[
                ("representation_id", "=", representation_id),
                ("condition_id", "=", CLEAN_CONDITION),
                ("condition_instance_id", "=", CLEAN_CONDITION),
                ("replicate", "=", 1),
            ],
        ).to_pandas()
        if not frame["finite"].all() or set(frame["storage_dtype"]) != {"float16"}:
            raise RuntimeError(f"Frozen embedding integrity failed: {representation_id}")
        dimensions = frame["dimension"].astype(int).unique()
        if len(dimensions) != 1:
            raise RuntimeError(f"Embedding dimension is not constant: {representation_id}")
        dimension = int(dimensions[0])
        frame = frame.sort_values("image_id", kind="stable").reset_index(drop=True)
        values = np.vstack(
            [
                decode_embedding(payload, dimension).astype(np.float32, copy=False)
                for payload in frame["embedding_bytes"]
            ]
        )
        feature_names = tuple(f"embedding_{index:04d}" for index in range(dimension))
        matrix = self._validate_arrays(
            frame=frame,
            representation_id=representation_id,
            kind="embedding",
            values=values,
            feature_names=feature_names,
        )
        self.read_audit.append(_read_record(path, representation_id, len(frame)))
        return matrix

    def _validate_and_order(
        self,
        *,
        frame: pd.DataFrame,
        representation_id: str,
        kind: str,
        feature_names: list[str],
    ) -> FeatureMatrix:
        frame = frame.sort_values("image_id", kind="stable").reset_index(drop=True)
        values = frame[feature_names].to_numpy(dtype=np.float64, copy=True)
        return self._validate_arrays(
            frame=frame,
            representation_id=representation_id,
            kind=kind,
            values=values,
            feature_names=tuple(feature_names),
        )

    def _validate_arrays(
        self,
        *,
        frame: pd.DataFrame,
        representation_id: str,
        kind: str,
        values: np.ndarray,
        feature_names: tuple[str, ...],
    ) -> FeatureMatrix:
        if len(frame) != 1875:
            raise RuntimeError(
                f"Clean feature coverage is incomplete for {representation_id}: {len(frame)}"
            )
        image_ids = frame["image_id"].astype(str).to_numpy()
        case_ids = frame["case_id"].astype(np.int32).to_numpy()
        if not np.array_equal(image_ids, self.expected_image_ids):
            raise RuntimeError(f"Image alignment changed for {representation_id}.")
        if not np.array_equal(case_ids, self.expected_case_ids):
            raise RuntimeError(f"Case alignment changed for {representation_id}.")
        if values.shape != (1875, len(feature_names)):
            raise RuntimeError(f"Feature shape is invalid for {representation_id}: {values.shape}")
        return FeatureMatrix(
            representation_id=representation_id,
            kind=kind,
            image_ids=image_ids,
            case_ids=case_ids,
            values=values,
            feature_names=feature_names,
        )


def fit_processor(
    matrix: FeatureMatrix,
    train_case_ids: Iterable[int],
    *,
    use_pca: bool = False,
) -> FeatureProcessor:
    fit_cases = tuple(sorted({int(value) for value in train_case_ids}))
    if not fit_cases:
        raise ValueError("At least one training case is required.")
    indices = matrix.indices_for_cases(fit_cases)
    observed_cases = set(matrix.case_ids[indices].tolist())
    if observed_cases != set(fit_cases):
        raise RuntimeError("Fold-contained preprocessing is missing a training case.")
    case_values = _case_mean_matrix(matrix.values[indices], matrix.case_ids[indices])
    missing_fraction = np.mean(~np.isfinite(case_values), axis=0)
    missing_keep = missing_fraction <= 0.20
    removed_missing = tuple(
        name for name, keep in zip(matrix.feature_names, missing_keep, strict=True) if not keep
    )
    candidate_indices = np.flatnonzero(missing_keep)
    if candidate_indices.size == 0:
        raise RuntimeError("All features failed the frozen missingness gate.")
    candidate = case_values[:, candidate_indices]
    medians = np.nanmedian(np.where(np.isfinite(candidate), candidate, np.nan), axis=0)
    finite_median = np.isfinite(medians)
    if not finite_median.all():
        removed_missing = (*removed_missing, *(
            matrix.feature_names[candidate_indices[index]]
            for index in np.flatnonzero(~finite_median)
        ))
        candidate_indices = candidate_indices[finite_median]
        candidate = candidate[:, finite_median]
        medians = medians[finite_median]
    candidate = _impute(candidate, medians)

    unique_keep = np.array([np.unique(candidate[:, column]).size >= 2 for column in range(candidate.shape[1])])
    removed_constant = tuple(
        matrix.feature_names[index]
        for index, keep in zip(candidate_indices, unique_keep, strict=True)
        if not keep
    )
    candidate_indices = candidate_indices[unique_keep]
    candidate = candidate[:, unique_keep]
    medians = medians[unique_keep]
    if candidate.shape[1] == 0:
        raise RuntimeError("All features failed the frozen constant filter.")

    if matrix.kind == "radiomics":
        nzv_keep = np.array(
            [_most_frequent_fraction(candidate[:, column]) < 0.99 for column in range(candidate.shape[1])]
        )
    else:
        nzv_keep = np.ones(candidate.shape[1], dtype=bool)
    removed_nzv = tuple(
        matrix.feature_names[index]
        for index, keep in zip(candidate_indices, nzv_keep, strict=True)
        if not keep
    )
    candidate_indices = candidate_indices[nzv_keep]
    candidate = candidate[:, nzv_keep]
    medians = medians[nzv_keep]
    if candidate.shape[1] == 0:
        raise RuntimeError("All features failed the frozen near-zero-variance filter.")

    removed_correlation: tuple[str, ...] = ()
    if matrix.kind == "radiomics" and candidate.shape[1] > 1:
        keep_positions, removed_positions = _spearman_prune(candidate, threshold=0.90)
        removed_correlation = tuple(
            matrix.feature_names[candidate_indices[position]]
            for position in removed_positions
        )
        candidate_indices = candidate_indices[keep_positions]
        candidate = candidate[:, keep_positions]
        medians = medians[keep_positions]

    if matrix.kind == "radiomics":
        scaler: RobustScaler | StandardScaler = RobustScaler(
            with_centering=True,
            with_scaling=True,
            quantile_range=(25.0, 75.0),
        )
    else:
        scaler = StandardScaler(with_mean=True, with_std=True)
    scaled = scaler.fit_transform(candidate)
    pca: PCA | None = None
    if use_pca:
        pca = PCA(n_components=0.95, svd_solver="full")
        pca.fit(scaled)
    return FeatureProcessor(
        kind=matrix.kind,
        feature_names_in=matrix.feature_names,
        selected_indices=np.asarray(candidate_indices, dtype=np.int32),
        imputation_values=np.asarray(medians, dtype=np.float64),
        scaler=scaler,
        pca=pca,
        fit_case_ids=fit_cases,
        missing_fraction=np.asarray(missing_fraction, dtype=np.float64),
        removed_missing=removed_missing,
        removed_constant=removed_constant,
        removed_near_zero_variance=removed_nzv,
        removed_correlation=removed_correlation,
    )


def transform_components(
    matrices: list[FeatureMatrix],
    processors: list[FeatureProcessor],
    case_ids: Iterable[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(matrices) != len(processors):
        raise ValueError("Component and processor counts differ.")
    index = matrices[0].indices_for_cases(case_ids)
    image_ids = matrices[0].image_ids[index]
    observed_case_ids = matrices[0].case_ids[index]
    parts = []
    for matrix, processor in zip(matrices, processors, strict=True):
        other_index = matrix.indices_for_cases(case_ids)
        if not np.array_equal(matrix.image_ids[other_index], image_ids):
            raise RuntimeError("Hybrid component image alignment failed.")
        parts.append(processor.transform(matrix.values[other_index]))
    return np.concatenate(parts, axis=1), image_ids, observed_case_ids


def inverse_view_weights(case_ids: np.ndarray) -> np.ndarray:
    unique, counts = np.unique(case_ids, return_counts=True)
    lookup = dict(zip(unique.tolist(), counts.tolist(), strict=True))
    weights = np.array([1.0 / lookup[int(case_id)] for case_id in case_ids], dtype=np.float64)
    totals = pd.Series(weights).groupby(case_ids).sum().to_numpy()
    if not np.allclose(totals, 1.0, atol=1e-12, rtol=0.0):
        raise RuntimeError("Inverse-view weights do not sum to one per case.")
    return weights


def aggregate_case_logits(
    case_ids: np.ndarray,
    logits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = pd.DataFrame({"case_id": case_ids.astype(np.int32), "logit": logits})
    grouped = frame.groupby("case_id", sort=True, observed=True)
    output = grouped["logit"].mean()
    counts = grouped.size()
    return (
        output.index.to_numpy(dtype=np.int32),
        output.to_numpy(dtype=np.float64),
        counts.to_numpy(dtype=np.int16),
    )


def _case_mean_matrix(values: np.ndarray, case_ids: np.ndarray) -> np.ndarray:
    frame = pd.DataFrame(values)
    frame.insert(0, "case_id", case_ids)
    return (
        frame.groupby("case_id", sort=True, observed=True)
        .mean()
        .to_numpy(dtype=np.float64)
    )


def _impute(values: np.ndarray, medians: np.ndarray) -> np.ndarray:
    output = np.asarray(values, dtype=np.float64).copy()
    missing = ~np.isfinite(output)
    if missing.any():
        output[missing] = np.take(medians, np.nonzero(missing)[1])
    return output


def _most_frequent_fraction(values: np.ndarray) -> float:
    _, counts = np.unique(values, return_counts=True)
    return float(counts.max() / counts.sum())


def _spearman_prune(values: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    correlation = spearmanr(values, axis=0).statistic
    correlation = np.atleast_2d(correlation)
    keep: list[int] = []
    removed: list[int] = []
    for candidate in range(values.shape[1]):
        if any(abs(float(correlation[candidate, prior])) > threshold for prior in keep):
            removed.append(candidate)
        else:
            keep.append(candidate)
    return np.asarray(keep, dtype=np.int32), np.asarray(removed, dtype=np.int32)


def _radiomics_feature_sort_key(name: str) -> tuple[int, str]:
    parts = name.split("_", 2)
    family = parts[1] if len(parts) >= 3 else ""
    return FAMILY_ORDER.get(family, 999), name


def _read_record(path: Path, representation_id: str, rows: int) -> dict[str, Any]:
    return {
        "path": path.as_posix(),
        "representation_id": representation_id,
        "condition_id": CLEAN_CONDITION,
        "condition_instance_id": CLEAN_CONDITION,
        "replicate": 1,
        "rows_read": int(rows),
        "perturbed_rows_read": 0,
    }
