"""Shared, label-blind utilities for immutable Phase 5 feature extraction."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from PIL import Image

from bus_feature_reliability.perturbations import (
    PerturbationResult,
    apply_condition,
    canonical_recipe_sha256,
    condition_catalog,
    decoded_array_sha256,
)


SCHEMA_VERSION = 1
ARTIFACT_VERSION = "v1"
LABEL_FREE_MANIFEST_COLUMNS = [
    "image_id",
    "case_id",
    "image_relative_path",
    "mask_relative_path",
    "image_file_sha256",
    "mask_file_sha256",
    "decoded_image_width",
    "decoded_image_height",
    "border_touching",
    "lesion_area_fraction",
]
STATUS_COLUMNS = [
    "schema_version",
    "extraction_version",
    "image_id",
    "case_id",
    "representation_id",
    "condition_id",
    "condition_instance_id",
    "replicate",
    "status",
    "reason",
    "input_sha256",
    "input_mask_sha256",
    "rendered_image_sha256",
    "rendered_mask_sha256",
    "recipe_sha256",
]
EMBEDDING_COLUMNS = [
    "schema_version",
    "extraction_version",
    "image_id",
    "case_id",
    "encoder",
    "representation_id",
    "condition_id",
    "condition_instance_id",
    "replicate",
    "dimension",
    "storage_dtype",
    "embedding_bytes",
    "embedding_sha256",
    "finite",
    "input_image_sha256",
    "input_mask_sha256",
    "rendered_image_sha256",
    "rendered_mask_sha256",
    "recipe_sha256",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def sidecar_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".sha256")


def verify_file_sidecar(path: Path) -> str:
    sidecar = sidecar_path(path)
    if not path.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f"Artifact or sidecar missing: {path}")
    expected = sidecar.read_text(encoding="ascii").split()[0]
    observed = sha256_file(path)
    if observed != expected:
        raise RuntimeError(f"Checksum mismatch for {path}")
    return observed


def write_sidecar(path: Path) -> str:
    digest = sha256_file(path)
    with sidecar_path(path).open("w", encoding="ascii", newline="\n") as handle:
        handle.write(f"{digest}  {path.name}\n")
    return digest


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def file_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": relative(path, root),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def load_phase5_config(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / "configs" / "phase5_extraction.yaml").read_text(encoding="utf-8"))


def verify_bound_hash(path: Path, expected: str) -> None:
    observed = sha256_file(path)
    if observed != expected:
        raise RuntimeError(f"Frozen binding changed for {path}: {observed} != {expected}")


def load_label_blind_manifest(root: Path, config: dict[str, Any]) -> pd.DataFrame:
    path = root / str(config["protocol"]["source_manifest"])
    source = pd.read_parquet(path, columns=LABEL_FREE_MANIFEST_COLUMNS)
    source = source.sort_values(["case_id", "image_id"], kind="mergesort").reset_index(drop=True)
    if len(source) != int(config["protocol"]["source_images"]):
        raise RuntimeError("Phase 5 source image count differs from the frozen manifest.")
    if source["case_id"].nunique() != int(config["protocol"]["source_cases"]):
        raise RuntimeError("Phase 5 source case count differs from the frozen manifest.")
    if not source["image_id"].is_unique:
        raise RuntimeError("Phase 5 source image IDs are not unique.")
    return source


def _clean_condition() -> dict[str, Any]:
    return {
        "family": "reference",
        "operation": "clean_reference",
        "condition_id": "clean_reference",
        "level": "reference",
        "replicate": 1,
        "parameters": {},
        "render_in_phase3": True,
        "negative_control": False,
    }


def load_condition_instances(
    root: Path,
    *,
    include_radiomics_only: bool,
) -> list[dict[str, Any]]:
    perturbation_config = yaml.safe_load(
        (root / "configs" / "perturbations.yaml").read_text(encoding="utf-8")
    )
    expanded = condition_catalog(perturbation_config)
    registry = pd.read_csv(
        root / "artifacts" / "perturbations" / "perturbation_recipe_registry_v1.csv"
    )
    if len(expanded) != len(registry):
        raise RuntimeError("Frozen perturbation catalog and Phase 3 registry row counts differ.")
    conditions = [_clean_condition()]
    conditions.extend(
        condition
        for condition in expanded
        if bool(condition["render_in_phase3"]) or include_radiomics_only
    )
    counts: dict[str, int] = {}
    for condition in conditions:
        key = str(condition["condition_id"])
        counts[key] = counts.get(key, 0) + 1
    result = []
    for condition in conditions:
        row = dict(condition)
        condition_id = str(row["condition_id"])
        replicate = int(row["replicate"])
        row["condition_instance_id"] = (
            f"{condition_id}__replicate_{replicate}" if counts[condition_id] > 1 else condition_id
        )
        result.append(row)
    if len({row["condition_instance_id"] for row in result}) != len(result):
        raise RuntimeError("Phase 5 condition-instance IDs are not unique.")
    return result


def load_source_pair(root: Path, source: object) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(root / str(source.image_relative_path)) as handle:
        image = np.asarray(handle.convert("L"), dtype=np.uint8)
    with Image.open(root / str(source.mask_relative_path)) as handle:
        mask = np.asarray(handle.convert("L"), dtype=np.uint8)
    if image.shape != mask.shape:
        raise RuntimeError(f"Image-mask shape mismatch for {source.image_id}.")
    if not set(np.unique(mask).tolist()).issubset({0, 255}) or not bool(mask.any()):
        raise RuntimeError(f"Invalid frozen source mask for {source.image_id}.")
    return image, mask


def _clean_result(image: np.ndarray, mask: np.ndarray) -> PerturbationResult:
    return PerturbationResult(
        image=np.ascontiguousarray(image),
        mask=np.where(mask > 0, 255, 0).astype(np.uint8),
        valid=True,
        invalid_reason="",
        metadata={"seed_uint32": 0},
    )


def render_condition(
    image: np.ndarray,
    mask: np.ndarray,
    condition: dict[str, Any],
    *,
    image_id: str,
    base_seed: int,
) -> PerturbationResult:
    operation = str(condition["operation"])
    if operation == "clean_reference":
        return _clean_result(image, mask)
    if not bool(condition["render_in_phase3"]):
        raise ValueError(f"Condition is not image-renderable: {condition['condition_id']}")
    return apply_condition(
        image,
        mask,
        condition,
        image_id=image_id,
        base_seed=base_seed,
    )


def recipe_and_render_hashes(
    *,
    source: object,
    condition: dict[str, Any],
    result: PerturbationResult,
) -> dict[str, Any]:
    seed = int(result.metadata.get("seed_uint32", 0))
    recipe = {
        "schema_version": SCHEMA_VERSION,
        "image_id": str(source.image_id),
        "operation": str(condition["operation"]),
        "condition_id": str(condition["condition_id"]),
        "level": str(condition["level"]),
        "replicate": int(condition["replicate"]),
        "parameters": dict(condition["parameters"]),
        "seed_uint32": seed,
        "input_image_sha256": str(source.image_file_sha256),
        "input_mask_sha256": str(source.mask_file_sha256),
    }
    return {
        "recipe_sha256": canonical_recipe_sha256(recipe),
        "rendered_image_sha256": decoded_array_sha256(result.image),
        "rendered_mask_sha256": decoded_array_sha256(result.mask),
        "seed_uint32": seed,
    }


def status_row(
    *,
    source: object,
    representation_id: str,
    condition: dict[str, Any],
    hashes: dict[str, Any],
    status: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "extraction_version": ARTIFACT_VERSION,
        "image_id": str(source.image_id),
        "case_id": int(source.case_id),
        "representation_id": representation_id,
        "condition_id": str(condition["condition_id"]),
        "condition_instance_id": str(condition["condition_instance_id"]),
        "replicate": int(condition["replicate"]),
        "status": status,
        "reason": reason,
        "input_sha256": str(source.image_file_sha256),
        "input_mask_sha256": str(source.mask_file_sha256),
        "rendered_image_sha256": str(hashes["rendered_image_sha256"]),
        "rendered_mask_sha256": str(hashes["rendered_mask_sha256"]),
        "recipe_sha256": str(hashes["recipe_sha256"]),
    }


def embedding_row(
    *,
    source: object,
    encoder: str,
    representation_id: str,
    condition: dict[str, Any],
    hashes: dict[str, Any],
    vector: np.ndarray,
) -> dict[str, Any]:
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    finite = bool(np.isfinite(array).all())
    if not finite:
        raise ValueError("Embedding contains non-finite values.")
    stored = np.ascontiguousarray(array.astype(np.float16))
    payload = stored.tobytes()
    payload_hash = hashlib.sha256(payload).hexdigest()
    return {
        "schema_version": SCHEMA_VERSION,
        "extraction_version": ARTIFACT_VERSION,
        "image_id": str(source.image_id),
        "case_id": int(source.case_id),
        "encoder": encoder,
        "representation_id": representation_id,
        "condition_id": str(condition["condition_id"]),
        "condition_instance_id": str(condition["condition_instance_id"]),
        "replicate": int(condition["replicate"]),
        "dimension": int(np.asarray(vector).size),
        "storage_dtype": "float16",
        "embedding_bytes": payload,
        "embedding_sha256": payload_hash,
        "finite": finite,
        "input_image_sha256": str(source.image_file_sha256),
        "input_mask_sha256": str(source.mask_file_sha256),
        "rendered_image_sha256": str(hashes["rendered_image_sha256"]),
        "rendered_mask_sha256": str(hashes["rendered_mask_sha256"]),
        "recipe_sha256": str(hashes["recipe_sha256"]),
    }


def validate_status_frame(frame: pd.DataFrame) -> None:
    missing = set(STATUS_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Phase 5 status frame is missing columns: {sorted(missing)}")
    keys = ["image_id", "representation_id", "condition_instance_id"]
    if frame.duplicated(keys).any():
        raise ValueError("Phase 5 status keys are not unique.")
    if not set(frame["status"]).issubset({"success", "invalid", "error"}):
        raise ValueError("Phase 5 status frame contains an unknown status.")


def validate_embedding_frame(frame: pd.DataFrame) -> None:
    missing = set(EMBEDDING_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Phase 5 embedding frame is missing columns: {sorted(missing)}")
    keys = ["image_id", "representation_id", "condition_instance_id"]
    if frame.duplicated(keys).any():
        raise ValueError("Phase 5 embedding keys are not unique.")
    if not frame["finite"].all():
        raise ValueError("Phase 5 embedding frame contains nonfinite values.")
    if set(frame["storage_dtype"]) != {"float16"}:
        raise ValueError("Phase 5 embeddings must use float16 storage.")


def write_parquet_chunk(
    frame: pd.DataFrame,
    path: Path,
    *,
    key_columns: Sequence[str],
) -> dict[str, Any]:
    if frame.duplicated(list(key_columns)).any():
        raise ValueError(f"Duplicate Phase 5 chunk keys for {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = frame.sort_values(list(key_columns), kind="mergesort").reset_index(drop=True)
    if path.is_file():
        digest = verify_file_sidecar(path)
        stored = pd.read_parquet(path)
        stored = stored.sort_values(list(key_columns), kind="mergesort").reset_index(drop=True)
        pd.testing.assert_frame_equal(ordered, stored, check_like=True)
        return {
            "path": path.as_posix(),
            "sha256": digest,
            "bytes": int(path.stat().st_size),
            "rows": int(len(stored)),
            "status": "verified_existing_chunk",
        }
    temporary = path.with_suffix(path.suffix + ".tmp")
    ordered.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, path)
    digest = write_sidecar(path)
    return {
        "path": path.as_posix(),
        "sha256": digest,
        "bytes": int(path.stat().st_size),
        "rows": int(len(ordered)),
        "status": "written_chunk",
    }


def merge_parquet_chunks(
    chunk_paths: Iterable[Path],
    output_path: Path,
) -> dict[str, Any]:
    paths = sorted(Path(path) for path in chunk_paths)
    if not paths:
        raise ValueError("At least one Phase 5 chunk is required.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    writer: pq.ParquetWriter | None = None
    total_rows = 0
    try:
        for path in paths:
            verify_file_sidecar(path)
            table = pq.read_table(path)
            if writer is None:
                writer = pq.ParquetWriter(
                    temporary,
                    table.schema,
                    compression="zstd",
                )
            elif table.schema != writer.schema:
                raise RuntimeError(f"Chunk schema changed before merge: {path}")
            writer.write_table(table)
            total_rows += int(table.num_rows)
    finally:
        if writer is not None:
            writer.close()
    os.replace(temporary, output_path)
    digest = write_sidecar(output_path)
    return {
        "path": output_path.as_posix(),
        "sha256": digest,
        "bytes": int(output_path.stat().st_size),
        "rows": total_rows,
    }


def chunk_groups(frame: pd.DataFrame, chunk_images: int) -> list[pd.DataFrame]:
    return [
        frame.iloc[start : start + chunk_images].copy()
        for start in range(0, len(frame), chunk_images)
    ]
