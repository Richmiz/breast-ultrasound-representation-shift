"""Pure representation-pilot utilities for alignment and resumable artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from bus_feature_reliability.preprocessing import LetterboxTransform


TARGET_SIZE = 224
PATCH_SIZE = 14
TOKEN_GRID_SIZE = 16
EMBEDDING_SCHEMA_VERSION = 1
EMBEDDING_REQUIRED_COLUMNS = [
    "schema_version",
    "pilot_version",
    "image_id",
    "case_id",
    "encoder",
    "representation_id",
    "condition_id",
    "dimension",
    "storage_dtype",
    "embedding_bytes",
    "embedding_sha256",
    "finite",
    "input_image_sha256",
    "input_mask_sha256",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def decoded_array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    prefix = (f"{contiguous.shape}|{contiguous.dtype.str}|").encode("ascii")
    return hashlib.sha256(prefix + contiguous.tobytes()).hexdigest()


def as_gray_uint8(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 2 or array.dtype != np.uint8:
        raise ValueError("Expected a two-dimensional uint8 grayscale image.")
    return np.ascontiguousarray(array)


def as_binary_mask(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError("Expected a two-dimensional mask.")
    values = set(np.unique(array).tolist())
    if not values.issubset({0, 1, 255}):
        raise ValueError(f"Mask must be binary; observed {sorted(values)}.")
    binary = np.ascontiguousarray(array > 0)
    if not bool(binary.any()):
        raise ValueError("Mask must be nonempty.")
    return binary


def grayscale_to_rgb(image: np.ndarray) -> np.ndarray:
    gray = as_gray_uint8(image)
    return np.repeat(gray[:, :, None], 3, axis=2)


def equivalent_radius(mask: np.ndarray) -> float:
    binary = as_binary_mask(mask)
    return float(np.sqrt(float(binary.sum()) / np.pi))


def relative_dilation(mask: np.ndarray, fraction: float) -> np.ndarray:
    if fraction < 0:
        raise ValueError("Relative dilation fraction must be nonnegative.")
    binary = as_binary_mask(mask)
    radius = equivalent_radius(binary) * float(fraction)
    return np.ascontiguousarray(ndimage.distance_transform_edt(~binary) <= radius)


def letterbox_mask(
    mask: np.ndarray,
    transform: LetterboxTransform,
) -> np.ndarray:
    """Apply an image letterbox geometry to a binary mask with nearest sampling."""

    binary = as_binary_mask(mask)
    expected_size = (transform.source_height, transform.source_width)
    if binary.shape != expected_size:
        raise ValueError(
            f"Mask shape {binary.shape} does not match transform source {expected_size}."
        )
    resized = Image.fromarray((binary * 255).astype(np.uint8)).resize(
        (transform.resized_width, transform.resized_height),
        Image.Resampling.NEAREST,
    )
    canvas = Image.new(
        "L",
        (transform.target_size, transform.target_size),
        color=0,
    )
    canvas.paste(resized, (transform.pad_left, transform.pad_top))
    output = np.asarray(canvas, dtype=np.uint8) > 0
    if not bool(output.any()):
        raise ValueError("Letterbox mapping unexpectedly emptied the mask.")
    return np.ascontiguousarray(output)


def patch_overlap_weights(
    transformed_mask: np.ndarray,
    *,
    patch_size: int = PATCH_SIZE,
) -> np.ndarray:
    """Return fractional mask overlap for every non-overlapping patch."""

    binary = as_binary_mask(transformed_mask)
    height, width = binary.shape
    if height % patch_size or width % patch_size:
        raise ValueError("Mask dimensions must be divisible by patch size.")
    grid_height = height // patch_size
    grid_width = width // patch_size
    weights = binary.reshape(
        grid_height,
        patch_size,
        grid_width,
        patch_size,
    ).mean(axis=(1, 3))
    if not bool(weights.sum() > 0):
        raise ValueError("No token receives lesion overlap.")
    if float(weights.min()) < 0 or float(weights.max()) > 1:
        raise RuntimeError("Fractional patch weights escaped [0, 1].")
    return np.ascontiguousarray(weights.astype(np.float32))


def lesion_and_context_weights(
    mask: np.ndarray,
    transform: LetterboxTransform,
    *,
    ring_fraction: float = 0.25,
    patch_size: int = PATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lesion = as_binary_mask(mask)
    lesion_plus_ring = relative_dilation(lesion, ring_fraction)
    transformed_lesion = letterbox_mask(lesion, transform)
    transformed_context = letterbox_mask(lesion_plus_ring, transform)
    lesion_weights = patch_overlap_weights(
        transformed_lesion,
        patch_size=patch_size,
    )
    context_weights = patch_overlap_weights(
        transformed_context,
        patch_size=patch_size,
    )
    if bool((context_weights + 1e-7 < lesion_weights).any()):
        raise RuntimeError("Lesion-plus-ring weights do not contain lesion weights.")
    return (
        transformed_lesion,
        transformed_context,
        lesion_weights,
        context_weights,
    )


def alignment_metrics(
    transformed_mask: np.ndarray,
    weights: np.ndarray,
    *,
    patch_size: int = PATCH_SIZE,
) -> dict[str, float | bool]:
    binary = as_binary_mask(transformed_mask)
    grid = np.asarray(weights, dtype=np.float64)
    expected = (
        binary.shape[0] // patch_size,
        binary.shape[1] // patch_size,
    )
    if grid.shape != expected:
        raise ValueError(f"Weight grid {grid.shape} does not match {expected}.")
    active = grid > 0
    active_pixels = np.repeat(
        np.repeat(active, patch_size, axis=0),
        patch_size,
        axis=1,
    )
    recall = float(np.logical_and(active_pixels, binary).sum() / binary.sum())
    cover_pixels = int(active_pixels.sum())
    precision = float(binary.sum() / cover_pixels) if cover_pixels else 0.0

    mask_y, mask_x = np.nonzero(binary)
    mask_centroid = np.array([mask_y.mean(), mask_x.mean()], dtype=np.float64)
    grid_y, grid_x = np.indices(grid.shape)
    token_centers = np.stack(
        [
            (grid_y + 0.5) * patch_size - 0.5,
            (grid_x + 0.5) * patch_size - 0.5,
        ],
        axis=-1,
    )
    weighted_centroid = (token_centers * grid[:, :, None]).sum(axis=(0, 1)) / grid.sum()
    diagonal = float(np.hypot(*binary.shape))
    centroid_error = float(np.linalg.norm(mask_centroid - weighted_centroid) / diagonal)
    return {
        "mask_recall_from_active_tokens": recall,
        "active_token_cover_precision": precision,
        "normalized_centroid_error": centroid_error,
        "fractional_weight_min": float(grid.min()),
        "fractional_weight_max": float(grid.max()),
        "fractional_weight_sum": float(grid.sum()),
        "weight_bounds_passed": bool(grid.min() >= 0 and grid.max() <= 1),
    }


def transform_record(transform: LetterboxTransform) -> dict[str, Any]:
    payload = asdict(transform)
    payload["transform_sha256"] = canonical_json_sha256(payload)
    return payload


def encode_embedding(vector: np.ndarray) -> tuple[bytes, str, bool]:
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    finite = bool(np.isfinite(array).all())
    if not finite:
        raise ValueError("Embedding contains non-finite values.")
    stored = np.ascontiguousarray(array.astype(np.float16))
    payload = stored.tobytes()
    return payload, hashlib.sha256(payload).hexdigest(), finite


def decode_embedding(payload: bytes, dimension: int) -> np.ndarray:
    output = np.frombuffer(payload, dtype=np.float16)
    if output.size != int(dimension):
        raise ValueError(f"Embedding byte length decodes to {output.size}, expected {dimension}.")
    return output.copy()


def validate_embedding_frame(frame: pd.DataFrame) -> None:
    missing = set(EMBEDDING_REQUIRED_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Embedding frame is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Embedding frame must not be empty.")
    if frame.duplicated(["image_id", "representation_id", "condition_id"]).any():
        raise ValueError("Embedding keys are not unique.")
    if not frame["finite"].all():
        raise ValueError("Embedding frame contains a non-finite row.")
    if set(frame["storage_dtype"]) != {"float16"}:
        raise ValueError("Pilot embedding storage dtype must be float16.")
    for row in frame.itertuples(index=False):
        expected_bytes = int(row.dimension) * np.dtype(np.float16).itemsize
        if len(row.embedding_bytes) != expected_bytes:
            raise ValueError(f"Embedding byte length mismatch for {row.image_id}.")
        if hashlib.sha256(row.embedding_bytes).hexdigest() != row.embedding_sha256:
            raise ValueError(f"Embedding checksum mismatch for {row.image_id}.")


def _sidecar_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".sha256")


def verify_file_sidecar(path: Path) -> str:
    sidecar = _sidecar_path(path)
    if not path.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f"Artifact or sidecar missing for {path}.")
    expected = sidecar.read_text(encoding="ascii").split()[0]
    observed = sha256_file(path)
    if expected != observed:
        raise RuntimeError(f"Artifact checksum mismatch: {path}")
    return observed


def write_embedding_chunk(
    frame: pd.DataFrame,
    path: Path,
) -> dict[str, Any]:
    """Atomically write or verify one idempotent embedding chunk."""

    validate_embedding_frame(frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    key_columns = ["image_id", "representation_id", "condition_id"]
    expected_keys = frame[key_columns].sort_values(key_columns).reset_index(drop=True)
    if path.exists():
        observed_hash = verify_file_sidecar(path)
        stored = pd.read_parquet(path)
        validate_embedding_frame(stored)
        observed_keys = stored[key_columns].sort_values(key_columns).reset_index(drop=True)
        pd.testing.assert_frame_equal(expected_keys, observed_keys)
        return {
            "path": path.as_posix(),
            "sha256": observed_hash,
            "bytes": int(path.stat().st_size),
            "status": "verified_existing_chunk",
        }

    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, path)
    observed_hash = sha256_file(path)
    sidecar = _sidecar_path(path)
    sidecar.write_text(
        f"{observed_hash}  {path.name}\n",
        encoding="ascii",
        newline="\n",
    )
    return {
        "path": path.as_posix(),
        "sha256": observed_hash,
        "bytes": int(path.stat().st_size),
        "status": "written_chunk",
    }


def merge_embedding_chunks(
    chunk_paths: Iterable[Path],
    output_path: Path,
) -> dict[str, Any]:
    paths = sorted(Path(path) for path in chunk_paths)
    if not paths:
        raise ValueError("At least one embedding chunk is required.")
    frames = []
    for path in paths:
        verify_file_sidecar(path)
        frames.append(pd.read_parquet(path))
    merged = pd.concat(frames, ignore_index=True)
    validate_embedding_frame(merged)
    sort_columns = ["encoder", "representation_id", "image_id", "condition_id"]
    merged = merged.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    merged.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, output_path)
    observed_hash = sha256_file(output_path)
    _sidecar_path(output_path).write_text(
        f"{observed_hash}  {output_path.name}\n",
        encoding="ascii",
        newline="\n",
    )
    return {
        "path": output_path.as_posix(),
        "sha256": observed_hash,
        "bytes": int(output_path.stat().st_size),
        "rows": int(len(merged)),
        "unique_images": int(merged["image_id"].nunique()),
        "unique_representations": int(merged["representation_id"].nunique()),
    }
