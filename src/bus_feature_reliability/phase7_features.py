"""Frozen-condition loading and stability statistics for Phase 7."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata
from sklearn.metrics import pairwise_distances

from bus_feature_reliability.phase6_features import (
    FAMILY_ORDER,
    RADIOMICS_ID,
    RADIOMICS_METADATA,
    FeatureMatrix,
)
from bus_feature_reliability.representation_pilot import decode_embedding


CLEAN_CONDITION = "clean_reference"


@dataclass(frozen=True)
class ConditionKey:
    condition_id: str
    replicate: int


class FrozenConditionStore:
    """Load one complete representation at a time from frozen Phase 5 stores."""

    def __init__(self, root: Path) -> None:
        self.root = root
        manifest = pd.read_parquet(
            root / "data" / "manifests" / "busbra_manifest_v1.parquet",
            columns=["image_id", "case_id"],
        ).sort_values("image_id", kind="stable")
        self.expected_image_ids = manifest["image_id"].astype(str).to_numpy()
        self.expected_case_ids = manifest["case_id"].astype(np.int32).to_numpy()
        if len(manifest) != 1875 or manifest["case_id"].nunique() != 1064:
            raise RuntimeError("Canonical BUS-BRA manifest count changed.")
        self.read_audit: list[dict[str, object]] = []

    def load_representation(
        self,
        representation_id: str,
    ) -> dict[ConditionKey, FeatureMatrix]:
        if representation_id == RADIOMICS_ID:
            return self._load_radiomics(representation_id)
        return self._load_embedding(representation_id)

    def _load_radiomics(
        self,
        representation_id: str,
    ) -> dict[ConditionKey, FeatureMatrix]:
        path = self.root / "artifacts" / "features" / "phase5" / "radiomics_primary_v1.parquet"
        feature_names = sorted(
            (
                name
                for name in pq.ParquetFile(path).schema_arrow.names
                if name not in RADIOMICS_METADATA
            ),
            key=_radiomics_feature_sort_key,
        )
        columns = [
            "image_id",
            "case_id",
            "condition_id",
            "condition_instance_id",
            "replicate",
            *feature_names,
        ]
        frame = pq.read_table(
            path,
            columns=columns,
            filters=[("representation_id", "=", representation_id)],
        ).to_pandas()
        output: dict[ConditionKey, FeatureMatrix] = {}
        for key, part in frame.groupby(
            ["condition_id", "replicate"],
            sort=True,
            observed=True,
        ):
            condition_id, replicate = str(key[0]), int(key[1])
            ordered = part.sort_values("image_id", kind="stable").reset_index(drop=True)
            output[ConditionKey(condition_id, replicate)] = self._matrix(
                ordered,
                representation_id,
                "radiomics",
                ordered[feature_names].to_numpy(dtype=np.float64, copy=True),
                tuple(feature_names),
            )
        self.read_audit.append(
            {
                "path": path.relative_to(self.root).as_posix(),
                "representation_id": representation_id,
                "rows_read": int(len(frame)),
                "condition_keys": int(len(output)),
            }
        )
        return output

    def _load_embedding(
        self,
        representation_id: str,
    ) -> dict[ConditionKey, FeatureMatrix]:
        if representation_id.startswith("dinov2_"):
            filename = "dinov2_v1.parquet"
        elif representation_id.startswith("biomedclip_"):
            filename = "biomedclip_v1.parquet"
        elif representation_id.startswith("efficientnet_"):
            filename = "efficientnet_b0_v1.parquet"
        else:
            raise ValueError(f"Unknown frozen representation: {representation_id}")
        path = self.root / "artifacts" / "embeddings" / "phase5" / filename
        columns = [
            "image_id",
            "case_id",
            "condition_id",
            "condition_instance_id",
            "replicate",
            "dimension",
            "storage_dtype",
            "embedding_bytes",
            "finite",
        ]
        frame = pq.read_table(
            path,
            columns=columns,
            filters=[("representation_id", "=", representation_id)],
        ).to_pandas()
        if not frame["finite"].all() or set(frame["storage_dtype"]) != {"float16"}:
            raise RuntimeError(f"Frozen embedding integrity failed: {representation_id}")
        dimensions = frame["dimension"].astype(int).unique()
        if len(dimensions) != 1:
            raise RuntimeError(f"Embedding dimension changed: {representation_id}")
        dimension = int(dimensions[0])
        feature_names = tuple(f"embedding_{index:04d}" for index in range(dimension))
        output: dict[ConditionKey, FeatureMatrix] = {}
        for key, part in frame.groupby(
            ["condition_id", "replicate"],
            sort=True,
            observed=True,
        ):
            condition_id, replicate = str(key[0]), int(key[1])
            ordered = part.sort_values("image_id", kind="stable").reset_index(drop=True)
            values = np.vstack(
                [
                    decode_embedding(payload, dimension).astype(np.float32, copy=False)
                    for payload in ordered["embedding_bytes"]
                ]
            )
            output[ConditionKey(condition_id, replicate)] = self._matrix(
                ordered,
                representation_id,
                "embedding",
                values,
                feature_names,
            )
        self.read_audit.append(
            {
                "path": path.relative_to(self.root).as_posix(),
                "representation_id": representation_id,
                "rows_read": int(len(frame)),
                "condition_keys": int(len(output)),
            }
        )
        return output

    def _matrix(
        self,
        frame: pd.DataFrame,
        representation_id: str,
        kind: str,
        values: np.ndarray,
        feature_names: tuple[str, ...],
    ) -> FeatureMatrix:
        if len(frame) != 1875:
            raise RuntimeError(
                f"Incomplete condition coverage for {representation_id}: {len(frame)}"
            )
        image_ids = frame["image_id"].astype(str).to_numpy()
        case_ids = frame["case_id"].astype(np.int32).to_numpy()
        if not np.array_equal(image_ids, self.expected_image_ids):
            raise RuntimeError(f"Image alignment changed for {representation_id}.")
        if not np.array_equal(case_ids, self.expected_case_ids):
            raise RuntimeError(f"Case alignment changed for {representation_id}.")
        if values.shape != (1875, len(feature_names)):
            raise RuntimeError(
                f"Frozen feature shape is invalid for {representation_id}: {values.shape}"
            )
        return FeatureMatrix(
            representation_id=representation_id,
            kind=kind,
            image_ids=image_ids,
            case_ids=case_ids,
            values=values,
            feature_names=feature_names,
        )


def analysis_matrices(
    matrices: dict[ConditionKey, FeatureMatrix],
    stochastic_conditions: dict[str, list[int]],
) -> Iterator[tuple[ConditionKey, FeatureMatrix]]:
    """Yield deterministic matrices and registered within-image stochastic means."""

    by_condition: dict[str, list[ConditionKey]] = {}
    for key in matrices:
        if key.condition_id == CLEAN_CONDITION:
            continue
        by_condition.setdefault(key.condition_id, []).append(key)
    for condition_id in sorted(by_condition):
        if condition_id in stochastic_conditions:
            replicates = stochastic_conditions[condition_id]
            parts = [matrices[ConditionKey(condition_id, value)] for value in replicates]
            yield ConditionKey(condition_id, 0), mean_aligned_matrices(parts)
        else:
            keys = sorted(by_condition[condition_id], key=lambda item: item.replicate)
            if len(keys) != 1:
                raise RuntimeError(
                    f"Deterministic condition has unexpected replicates: {condition_id}"
                )
            yield keys[0], matrices[keys[0]]


def mean_aligned_matrices(matrices: list[FeatureMatrix]) -> FeatureMatrix:
    if not matrices:
        raise ValueError("At least one matrix is required.")
    reference = matrices[0]
    for matrix in matrices[1:]:
        if not np.array_equal(matrix.image_ids, reference.image_ids):
            raise RuntimeError("Stochastic image alignment failed.")
        if not np.array_equal(matrix.case_ids, reference.case_ids):
            raise RuntimeError("Stochastic case alignment failed.")
        if matrix.feature_names != reference.feature_names:
            raise RuntimeError("Stochastic feature alignment failed.")
    values = np.mean(
        np.stack([matrix.values for matrix in matrices], axis=0, dtype=np.float64),
        axis=0,
    )
    return FeatureMatrix(
        representation_id=reference.representation_id,
        kind=reference.kind,
        image_ids=reference.image_ids,
        case_ids=reference.case_ids,
        values=values,
        feature_names=reference.feature_names,
    )


def case_mean_matrix(
    matrix: FeatureMatrix,
    case_ids: Iterable[int],
) -> tuple[np.ndarray, np.ndarray]:
    wanted = tuple(sorted({int(case_id) for case_id in case_ids}))
    index = matrix.indices_for_cases(wanted)
    frame = pd.DataFrame(np.asarray(matrix.values[index], dtype=np.float64))
    frame.insert(0, "case_id", matrix.case_ids[index])
    grouped = frame.groupby("case_id", sort=True, observed=True).mean()
    observed = grouped.index.to_numpy(dtype=np.int32)
    if not np.array_equal(observed, np.asarray(wanted, dtype=np.int32)):
        raise RuntimeError("Case-mean feature coverage is incomplete.")
    return observed, grouped.to_numpy(dtype=np.float64)


def lin_ccc_columns(clean: np.ndarray, perturbed: np.ndarray) -> np.ndarray:
    clean, perturbed = _finite_pair(clean, perturbed)
    mean_clean = np.mean(clean, axis=0)
    mean_perturbed = np.mean(perturbed, axis=0)
    variance_clean = np.var(clean, axis=0, ddof=1)
    variance_perturbed = np.var(perturbed, axis=0, ddof=1)
    covariance = np.sum(
        (clean - mean_clean) * (perturbed - mean_perturbed),
        axis=0,
    ) / max(len(clean) - 1, 1)
    denominator = variance_clean + variance_perturbed + (mean_clean - mean_perturbed) ** 2
    return np.divide(
        2.0 * covariance,
        denominator,
        out=np.full_like(covariance, np.nan),
        where=denominator > 0,
    )


def spearman_columns(clean: np.ndarray, perturbed: np.ndarray) -> np.ndarray:
    clean, perturbed = _finite_pair(clean, perturbed)
    output = np.full(clean.shape[1], np.nan, dtype=np.float64)
    for column in range(clean.shape[1]):
        left = rankdata(clean[:, column], method="average")
        right = rankdata(perturbed[:, column], method="average")
        left -= left.mean()
        right -= right.mean()
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        if denominator > 0:
            output[column] = float(np.dot(left, right) / denominator)
    return output


def icc_a1_columns(measurements: np.ndarray) -> np.ndarray:
    """Two-way random, absolute-agreement, single-measure ICC(A,1)."""

    values = np.asarray(measurements, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("ICC input must have shape (cases, conditions, features).")
    n_cases, n_raters, _ = values.shape
    if n_cases < 2 or n_raters < 2 or not np.isfinite(values).all():
        return np.full(values.shape[2], np.nan, dtype=np.float64)
    row_mean = values.mean(axis=1)
    column_mean = values.mean(axis=0)
    grand_mean = values.mean(axis=(0, 1))
    ms_rows = n_raters * np.sum((row_mean - grand_mean) ** 2, axis=0) / (n_cases - 1)
    ms_columns = n_cases * np.sum((column_mean - grand_mean) ** 2, axis=0) / (n_raters - 1)
    residual = values - row_mean[:, None, :] - column_mean[None, :, :] + grand_mean[None, None, :]
    ms_error = np.sum(residual**2, axis=(0, 1)) / ((n_cases - 1) * (n_raters - 1))
    denominator = ms_rows + (n_raters - 1) * ms_error + n_raters * (ms_columns - ms_error) / n_cases
    return np.divide(
        ms_rows - ms_error,
        denominator,
        out=np.full_like(ms_rows, np.nan),
        where=np.abs(denominator) > 0,
    )


def centered_linear_cka(clean: np.ndarray, perturbed: np.ndarray) -> float:
    clean, perturbed = _finite_pair(clean, perturbed)
    left = clean - clean.mean(axis=0, keepdims=True)
    right = perturbed - perturbed.mean(axis=0, keepdims=True)
    cross = np.linalg.norm(left.T @ right, ord="fro") ** 2
    denominator = np.linalg.norm(left.T @ left, ord="fro") * np.linalg.norm(
        right.T @ right, ord="fro"
    )
    return float(cross / denominator) if denominator > 0 else np.nan


def cosine_knn_overlap(
    clean: np.ndarray,
    perturbed: np.ndarray,
    *,
    k: int = 10,
) -> float:
    clean, perturbed = _finite_pair(clean, perturbed)
    if len(clean) <= k:
        return np.nan
    clean_distance = pairwise_distances(clean, metric="cosine")
    perturbed_distance = pairwise_distances(perturbed, metric="cosine")
    np.fill_diagonal(clean_distance, np.inf)
    np.fill_diagonal(perturbed_distance, np.inf)
    clean_neighbours = np.argsort(clean_distance, axis=1, kind="stable")[:, :k]
    perturbed_neighbours = np.argsort(
        perturbed_distance,
        axis=1,
        kind="stable",
    )[:, :k]
    overlap = [
        len(set(left.tolist()).intersection(right.tolist())) / k
        for left, right in zip(
            clean_neighbours,
            perturbed_neighbours,
            strict=True,
        )
    ]
    return float(np.mean(overlap))


def cosine_distance_rows(clean: np.ndarray, perturbed: np.ndarray) -> np.ndarray:
    clean, perturbed = _finite_pair(clean, perturbed)
    denominator = np.linalg.norm(clean, axis=1) * np.linalg.norm(perturbed, axis=1)
    similarity = np.divide(
        np.sum(clean * perturbed, axis=1),
        denominator,
        out=np.zeros(len(clean), dtype=np.float64),
        where=denominator > 0,
    )
    return 1.0 - np.clip(similarity, -1.0, 1.0)


def normalized_l2_rows(clean: np.ndarray, perturbed: np.ndarray) -> np.ndarray:
    clean, perturbed = _finite_pair(clean, perturbed)
    denominator = np.linalg.norm(clean, axis=1)
    return np.divide(
        np.linalg.norm(perturbed - clean, axis=1),
        denominator,
        out=np.full(len(clean), np.nan, dtype=np.float64),
        where=denominator > 0,
    )


def feature_family(feature_name: str) -> str | None:
    if feature_name.startswith("embedding_"):
        return "embedding"
    parts = feature_name.split("_", 2)
    return parts[1] if len(parts) >= 3 else None


def _finite_pair(
    clean: np.ndarray,
    perturbed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    left = np.asarray(clean, dtype=np.float64)
    right = np.asarray(perturbed, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError("Clean and perturbed matrices must be aligned.")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        medians = np.nanmedian(
            np.where(np.isfinite(left), left, np.nan),
            axis=0,
        )
        medians = np.where(np.isfinite(medians), medians, 0.0)
        left = left.copy()
        right = right.copy()
        for values in (left, right):
            missing = ~np.isfinite(values)
            values[missing] = np.take(medians, np.nonzero(missing)[1])
    return left, right


def _radiomics_feature_sort_key(name: str) -> tuple[int, str, str]:
    parts = name.split("_", 2)
    family = parts[1] if len(parts) >= 3 else ""
    feature = parts[2] if len(parts) >= 3 else name
    return FAMILY_ORDER.get(family, 99), family, feature
