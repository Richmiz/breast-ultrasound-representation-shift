"""Phase 1 BUS-BRA provenance, quality audit, and split registry.

This module is deliberately limited to data auditing and case-grouped split
construction. It does not extract radiomics or model embeddings and it never
writes inside the raw ``BUSBRA`` directory.
"""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import imagehash
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy import ndimage
from skimage.metrics import structural_similarity


SCHEMA_VERSION = 1
ARTIFACT_VERSION = "v1"
ZENODO_RECORD_URL = "https://zenodo.org/records/8231412"
ZENODO_DOI = "10.5281/zenodo.8231412"
ZENODO_RECORD_VERSION = "1.0"
ZENODO_ARCHIVE_NAME = "BUSBRA.zip"
ZENODO_ARCHIVE_CHECKSUM = "md5:1f8b2be6476d58fc97bfb5e5a1ea9bab"
DATASET_PAPER_DOI = "10.1002/mp.16812"
DATASET_PAPER_CITATION = (
    "Gómez-Flores W, Gregorio-Calas MJ, Pereira WCA. BUS-BRA: A Breast "
    "Ultrasound Dataset for Assessing Computer-aided Diagnosis Systems. "
    "Medical Physics. 2024;51:3110-3123. doi:10.1002/mp.16812."
)
ZENODO_LICENSE = "Creative Commons Attribution 4.0 International (CC BY 4.0)"
RAW_ROOT_POLICY = (
    "BUSBRA/ is immutable source data. Phase code may read it but must never "
    "rename, rewrite, recompress, delete, or create files below it. All "
    "derived outputs are written to data/manifests, artifacts, or splits."
)


@dataclass(frozen=True)
class Phase1Paths:
    """Canonical Phase 1 project paths."""

    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "BUSBRA"

    @property
    def manifests(self) -> Path:
        return self.root / "data" / "manifests"

    @property
    def qa(self) -> Path:
        return self.root / "artifacts" / "qa"

    @property
    def contact_sheets(self) -> Path:
        return self.qa / "contact_sheets"

    @property
    def provenance(self) -> Path:
        return self.root / "artifacts" / "provenance"

    @property
    def splits(self) -> Path:
        return self.root / "splits"

    @property
    def config(self) -> Path:
        return self.root / "configs" / "study.yaml"

    def create_output_directories(self) -> None:
        for directory in (
            self.manifests,
            self.qa,
            self.contact_sheets,
            self.provenance,
            self.splits,
        ):
            directory.mkdir(parents=True, exist_ok=True)


class UnionFind:
    """Small deterministic union-find implementation for duplicate components."""

    def __init__(self, values: Iterable[int]) -> None:
        self.parent = {int(value): int(value) for value in values}

    def find(self, value: int) -> int:
        value = int(value)
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        low, high = sorted((left_root, right_root))
        self.parent[high] = low

    def components(self) -> list[list[int]]:
        grouped: dict[int, list[int]] = {}
        for value in sorted(self.parent):
            grouped.setdefault(self.find(value), []).append(value)
        return [members for members in grouped.values() if len(members) > 1]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file without loading it fully into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def decoded_pixel_sha256(array: np.ndarray) -> str:
    """Hash ``height|width|uint8 grayscale bytes`` exactly as registered."""

    if array.ndim != 2 or array.dtype != np.uint8:
        raise ValueError("Decoded pixel hashes require a two-dimensional uint8 array.")
    height, width = array.shape
    prefix = f"{height}|{width}|".encode("ascii")
    return _sha256_bytes(prefix + np.ascontiguousarray(array).tobytes())


def _relative_posix(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, lineterminator="\n")


def _write_json(payload: dict[str, Any], path: Path) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def load_study_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def inventory_raw_files(paths: Phase1Paths) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Hash and decode every raw file while retaining an immutable inventory."""

    records: list[dict[str, Any]] = []
    lookup: dict[str, dict[str, Any]] = {}
    for path in sorted(item for item in paths.raw.rglob("*") if item.is_file()):
        relative = _relative_posix(path, paths.raw)
        suffix = path.suffix.lower()
        if relative.startswith("Images/"):
            role = "image"
        elif relative.startswith("Masks/"):
            role = "mask"
        elif suffix == ".csv":
            role = "metadata"
        elif path.name == "LICENSE.txt":
            role = "license"
        else:
            role = "other"

        stat = path.stat()
        record: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "inventory_version": ARTIFACT_VERSION,
            "relative_path": relative,
            "file_role": role,
            "bytes": int(stat.st_size),
            "last_write_time_utc": datetime.fromtimestamp(
                stat.st_mtime, tz=timezone.utc
            ).isoformat(),
            "sha256": sha256_file(path),
            "decoded_pixel_sha256": "",
            "decoded_mode": "",
            "decoded_dtype": "",
            "decoded_width": pd.NA,
            "decoded_height": pd.NA,
            "decode_status": "not_applicable",
        }
        if suffix == ".png":
            with Image.open(path) as opened:
                original_mode = opened.mode
                grayscale = np.asarray(opened.convert("L"), dtype=np.uint8)
            record.update(
                {
                    "decoded_pixel_sha256": decoded_pixel_sha256(grayscale),
                    "decoded_mode": original_mode,
                    "decoded_dtype": str(grayscale.dtype),
                    "decoded_width": int(grayscale.shape[1]),
                    "decoded_height": int(grayscale.shape[0]),
                    "decode_status": "pass",
                }
            )
        records.append(record)
        lookup[relative] = record

    frame = pd.DataFrame.from_records(records)
    frame["decoded_width"] = frame["decoded_width"].astype("Int64")
    frame["decoded_height"] = frame["decoded_height"].astype("Int64")
    return frame, lookup


def raw_inventory_sha256(file_hashes: pd.DataFrame) -> str:
    """Hash the sorted extracted-file inventory as a single snapshot."""

    lines = [
        f"{row.relative_path}|{int(row.bytes)}|{row.sha256}"
        for row in file_hashes.sort_values("relative_path").itertuples(index=False)
    ]
    return _sha256_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def _parse_bbox(raw: str) -> tuple[int, int, int, int]:
    parsed = ast.literal_eval(raw)
    if not isinstance(parsed, list) or len(parsed) != 4:
        raise ValueError(f"Unexpected BUS-BRA BBOX value: {raw!r}")
    values = tuple(int(value) for value in parsed)
    if any(value < 0 for value in values):
        raise ValueError(f"Negative BUS-BRA BBOX value: {raw!r}")
    return values


def _mask_geometry(mask: np.ndarray) -> dict[str, Any]:
    foreground = mask > 0
    if not bool(foreground.any()):
        raise ValueError("Mask is empty.")
    y_values, x_values = np.nonzero(foreground)
    x_min = int(x_values.min())
    x_max = int(x_values.max())
    y_min = int(y_values.min())
    y_max = int(y_values.max())
    structure = np.ones((3, 3), dtype=np.uint8)
    component_count = int(ndimage.label(foreground, structure=structure)[1])
    filled = ndimage.binary_fill_holes(foreground)
    hole_count = int(ndimage.label(filled & ~foreground, structure=structure)[1])
    touched_edges = [
        name
        for name, touched in (
            ("top", bool(foreground[0, :].any())),
            ("bottom", bool(foreground[-1, :].any())),
            ("left", bool(foreground[:, 0].any())),
            ("right", bool(foreground[:, -1].any())),
        )
        if touched
    ]
    return {
        "mask_area_pixels": int(foreground.sum()),
        "lesion_area_fraction": float(foreground.mean()),
        "mask_component_count": component_count,
        "mask_hole_count": hole_count,
        "border_touching": bool(touched_edges),
        "border_edges": "|".join(touched_edges),
        "mask_bbox_x0": x_min,
        "mask_bbox_y0": y_min,
        "mask_bbox_width_pixels": x_max - x_min + 1,
        "mask_bbox_height_pixels": y_max - y_min + 1,
        # BUS-BRA CSV uses 1-based minima and x_max-x_min/y_max-y_min extents.
        "mask_bbox_metadata_x": x_min + 1,
        "mask_bbox_metadata_y": y_min + 1,
        "mask_bbox_metadata_width_extent": x_max - x_min,
        "mask_bbox_metadata_height_extent": y_max - y_min,
    }


def _mask_file_name(image_id: str) -> str:
    if not image_id.startswith("bus_"):
        raise ValueError(f"Unexpected BUS-BRA image ID: {image_id}")
    return f"mask_{image_id[4:]}.png"


def _assert_id_sets(
    metadata: pd.DataFrame,
    official_folds: pd.DataFrame,
    images: set[str],
    masks: set[str],
) -> None:
    metadata_ids = set(metadata["ID"].astype(str))
    official_ids = set(official_folds["ID"].astype(str))
    image_ids = {Path(name).stem for name in images}
    mask_ids = {"bus_" + Path(name).stem[5:] for name in masks}
    if not metadata["ID"].is_unique or not official_folds["ID"].is_unique:
        raise ValueError("Metadata and official-fold IDs must be unique.")
    if not (metadata_ids == official_ids == image_ids == mask_ids):
        details = {
            "metadata_minus_images": sorted(metadata_ids - image_ids),
            "images_minus_metadata": sorted(image_ids - metadata_ids),
            "metadata_minus_masks": sorted(metadata_ids - mask_ids),
            "masks_minus_metadata": sorted(mask_ids - metadata_ids),
            "metadata_minus_official": sorted(metadata_ids - official_ids),
            "official_minus_metadata": sorted(official_ids - metadata_ids),
        }
        raise ValueError(f"Incomplete BUS-BRA one-to-one ID join: {details}")


def build_image_manifest(
    paths: Phase1Paths,
    file_lookup: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build and validate the canonical one-row-per-image manifest."""

    metadata = pd.read_csv(paths.raw / "bus_data.csv")
    official = pd.read_csv(paths.raw / "5-fold-cv.csv")
    images = {path.name for path in (paths.raw / "Images").glob("*.png")}
    masks = {path.name for path in (paths.raw / "Masks").glob("*.png")}
    _assert_id_sets(metadata, official, images, masks)

    joined = metadata.merge(
        official[["ID", "Pathology", "kFold"]].rename(
            columns={
                "Pathology": "official_pathology",
                "kFold": "official_outer_fold",
            }
        ),
        on="ID",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("The metadata-to-official-fold merge was incomplete.")
    if not joined["Pathology"].eq(joined["official_pathology"]).all():
        raise ValueError("Official-fold pathology conflicts with bus_data.csv.")

    rows: list[dict[str, Any]] = []
    phash_ints: list[int] = []
    for source in joined.sort_values(["Case", "ID"]).itertuples(index=False):
        image_relative = f"Images/{source.ID}.png"
        mask_relative = f"Masks/{_mask_file_name(source.ID)}"
        image_path = paths.raw / Path(image_relative)
        mask_path = paths.raw / Path(mask_relative)
        with Image.open(image_path) as opened_image:
            image_original_mode = opened_image.mode
            image = np.asarray(opened_image.convert("L"), dtype=np.uint8)
        with Image.open(mask_path) as opened_mask:
            mask_original_mode = opened_mask.mode
            mask = np.asarray(opened_mask.convert("L"), dtype=np.uint8)

        mask_values = sorted(int(value) for value in np.unique(mask))
        geometry = _mask_geometry(mask)
        bbox = _parse_bbox(source.BBOX)
        derived_bbox_for_metadata = (
            geometry["mask_bbox_metadata_x"],
            geometry["mask_bbox_metadata_y"],
            geometry["mask_bbox_metadata_width_extent"],
            geometry["mask_bbox_metadata_height_extent"],
        )
        dimension_matches_metadata = (
            int(source.Width) == image.shape[1] and int(source.Height) == image.shape[0]
        )
        image_mask_dimensions_match = image.shape == mask.shape
        mask_is_binary = mask_values == [0, 255]
        bbox_matches = bbox == derived_bbox_for_metadata
        image_hash = imagehash.phash(
            Image.fromarray(image), hash_size=8, highfreq_factor=4
        )
        phash_ints.append(int(str(image_hash), 16))

        flags: list[str] = []
        if not dimension_matches_metadata:
            flags.append("metadata_dimension_mismatch")
        if not image_mask_dimensions_match:
            flags.append("image_mask_dimension_mismatch")
        if not bbox_matches:
            flags.append("metadata_bbox_disagreement")
        if geometry["border_touching"]:
            flags.append("border_touching_mask")
        if not mask_is_binary:
            flags.append("nonbinary_mask")
        if geometry["mask_component_count"] != 1:
            flags.append("mask_component_count_not_one")
        if geometry["mask_hole_count"] != 0:
            flags.append("mask_contains_holes")
        if int(image.max()) == int(image.min()):
            flags.append("constant_image")

        image_file = file_lookup[image_relative]
        mask_file = file_lookup[mask_relative]
        row: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "manifest_version": ARTIFACT_VERSION,
            "image_id": str(source.ID),
            "case_id": int(source.Case),
            "filename_suffix": str(source.ID).rsplit("-", maxsplit=1)[-1],
            "image_relative_path": f"BUSBRA/{image_relative}",
            "mask_relative_path": f"BUSBRA/{mask_relative}",
            "metadata_histology": str(source.Histology),
            "metadata_pathology": str(source.Pathology),
            "metadata_birads": int(source.BIRADS),
            "metadata_device": str(source.Device),
            "metadata_side": str(source.Side),
            "metadata_width": int(source.Width),
            "metadata_height": int(source.Height),
            "metadata_bbox_raw": str(source.BBOX),
            "metadata_bbox_x": bbox[0],
            "metadata_bbox_y": bbox[1],
            "metadata_bbox_width_extent": bbox[2],
            "metadata_bbox_height_extent": bbox[3],
            "decoded_image_width": int(image.shape[1]),
            "decoded_image_height": int(image.shape[0]),
            "decoded_image_mode": image_original_mode,
            "decoded_image_dtype": str(image.dtype),
            "decoded_mask_width": int(mask.shape[1]),
            "decoded_mask_height": int(mask.shape[0]),
            "decoded_mask_mode": mask_original_mode,
            "decoded_mask_dtype": str(mask.dtype),
            "mask_unique_values": "|".join(str(value) for value in mask_values),
            **geometry,
            "dimension_matches_metadata": dimension_matches_metadata,
            "image_mask_dimensions_match": image_mask_dimensions_match,
            "mask_is_binary_0_255": mask_is_binary,
            "mask_is_nonempty": bool((mask > 0).any()),
            "bbox_matches_mask_metadata_convention": bbox_matches,
            "image_intensity_min": int(image.min()),
            "image_intensity_max": int(image.max()),
            "image_intensity_mean": float(image.mean()),
            "image_intensity_std": float(image.std()),
            "image_zero_fraction": float((image == 0).mean()),
            "image_255_fraction": float((image == 255).mean()),
            "artifact_check_passed": int(image.max()) > int(image.min()),
            "official_outer_fold": int(source.official_outer_fold),
            "image_file_sha256": image_file["sha256"],
            "image_decoded_pixel_sha256": image_file["decoded_pixel_sha256"],
            "mask_file_sha256": mask_file["sha256"],
            "mask_decoded_pixel_sha256": mask_file["decoded_pixel_sha256"],
            "image_phash64": str(image_hash),
            "exact_duplicate_group_id": "",
            "near_duplicate_candidate_group_id": "",
            "confirmed_duplicate_group_id": "",
            "split_group_id": str(int(source.Case)),
            "anomaly_flags": "|".join(flags),
            "qc_decision": "retain",
            "downstream_geometry_policy": (
                "use_decoded_dimensions_and_mask_derived_bbox;preserve_original_metadata"
            ),
        }
        rows.append(row)

    manifest = pd.DataFrame.from_records(rows)
    duplicate_audit = apply_duplicate_groups(
        paths=paths,
        manifest=manifest,
        phash_ints=phash_ints,
    )
    return manifest, duplicate_audit


def _assign_duplicate_group_ids(
    manifest: pd.DataFrame,
    *,
    pairs: Sequence[tuple[int, int]],
    id_column: str,
    prefix: str,
) -> list[list[int]]:
    union_find = UnionFind(manifest["case_id"].astype(int).unique())
    for left_index, right_index in pairs:
        left_case = int(manifest.iloc[left_index]["case_id"])
        right_case = int(manifest.iloc[right_index]["case_id"])
        if left_case != right_case:
            union_find.union(left_case, right_case)
    components = union_find.components()
    for component_index, cases in enumerate(components, start=1):
        group_id = f"{prefix}_{component_index:03d}"
        manifest.loc[manifest["case_id"].isin(cases), id_column] = group_id
    return components


def apply_duplicate_groups(
    *,
    paths: Phase1Paths,
    manifest: pd.DataFrame,
    phash_ints: Sequence[int],
) -> dict[str, Any]:
    """Find exact/pHash candidates and conservatively construct split groups."""

    exact_pairs: list[tuple[int, int]] = []
    for _, group in manifest.groupby("image_decoded_pixel_sha256", sort=True):
        indices = list(group.index)
        for offset, left in enumerate(indices):
            for right in indices[offset + 1 :]:
                exact_pairs.append((int(left), int(right)))

    phash_pairs: list[dict[str, Any]] = []
    candidate_index_pairs: list[tuple[int, int]] = []
    for left in range(len(phash_ints)):
        for right in range(left + 1, len(phash_ints)):
            distance = int((int(phash_ints[left]) ^ int(phash_ints[right])).bit_count())
            if distance > 4:
                continue
            left_row = manifest.iloc[left]
            right_row = manifest.iloc[right]
            same_case = int(left_row.case_id) == int(right_row.case_id)
            candidate: dict[str, Any] = {
                "left_index": left,
                "right_index": right,
                "left_image_id": str(left_row.image_id),
                "right_image_id": str(right_row.image_id),
                "left_case_id": int(left_row.case_id),
                "right_case_id": int(right_row.case_id),
                "phash_hamming_distance": distance,
                "same_case": same_case,
                "same_decoded_hash": (
                    left_row.image_decoded_pixel_sha256
                    == right_row.image_decoded_pixel_sha256
                ),
                "adjudication": "",
                "mean_absolute_pixel_difference": None,
                "structural_similarity": None,
                "contact_sheet_path": "",
            }
            if candidate["same_decoded_hash"]:
                candidate["adjudication"] = "confirmed_exact_decoded_pixels"
            else:
                left_image = np.asarray(
                    Image.open(paths.root / str(left_row.image_relative_path)).convert("L"),
                    dtype=np.uint8,
                )
                right_image = np.asarray(
                    Image.open(paths.root / str(right_row.image_relative_path)).convert("L"),
                    dtype=np.uint8,
                )
                if left_image.shape == right_image.shape:
                    candidate["mean_absolute_pixel_difference"] = float(
                        np.abs(left_image.astype(np.int16) - right_image.astype(np.int16)).mean()
                    )
                    candidate["structural_similarity"] = float(
                        structural_similarity(left_image, right_image, data_range=255)
                    )
                candidate["adjudication"] = (
                    "uncertain_candidate_conservatively_cogrouped_pending_human_review"
                )
            phash_pairs.append(candidate)
            candidate_index_pairs.append((left, right))

    exact_components = _assign_duplicate_group_ids(
        manifest,
        pairs=exact_pairs,
        id_column="exact_duplicate_group_id",
        prefix="exact_decoded_component_v1",
    )
    _assign_duplicate_group_ids(
        manifest,
        pairs=candidate_index_pairs,
        id_column="near_duplicate_candidate_group_id",
        prefix="phash_candidate_component_v1",
    )

    split_pairs = list(exact_pairs)
    split_pairs.extend(candidate_index_pairs)
    confirmed_components = _assign_duplicate_group_ids(
        manifest,
        pairs=split_pairs,
        id_column="confirmed_duplicate_group_id",
        prefix="duplicate_split_component_v1",
    )
    for component_index, cases in enumerate(confirmed_components, start=1):
        split_group = f"duplicate_split_component_v1_{component_index:03d}"
        manifest.loc[manifest["case_id"].isin(cases), "split_group_id"] = split_group

    # Add deterministic image-level candidate IDs, including same-case pairs.
    candidate_image_union = UnionFind(range(len(manifest)))
    for left, right in candidate_index_pairs:
        candidate_image_union.union(left, right)
    for component_index, indices in enumerate(candidate_image_union.components(), start=1):
        group_id = f"phash_image_component_v1_{component_index:03d}"
        manifest.loc[indices, "near_duplicate_candidate_group_id"] = group_id

    cross_case_candidates = [
        pair for pair in phash_pairs if pair["left_case_id"] != pair["right_case_id"]
    ]
    return {
        "hash_size": 8,
        "highfreq_factor": 4,
        "candidate_hamming_distance_max": 4,
        "decoded_exact_pair_count": len(exact_pairs),
        "decoded_exact_cross_case_pair_count": sum(
            int(manifest.iloc[left].case_id) != int(manifest.iloc[right].case_id)
            for left, right in exact_pairs
        ),
        "exact_cross_case_components": exact_components,
        "phash_candidate_pair_count": len(phash_pairs),
        "phash_cross_case_candidate_pair_count": len(cross_case_candidates),
        "phash_candidates": phash_pairs,
        "cross_case_split_components": confirmed_components,
        "official_duplicate_safe": all(
            manifest.loc[manifest["case_id"].isin(component), "official_outer_fold"].nunique()
            == 1
            for component in confirmed_components
        ),
    }


def build_case_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    """Collapse the image manifest to one auditable row per BUS-BRA case."""

    rows: list[dict[str, Any]] = []
    for case_id, group in manifest.groupby("case_id", sort=True):
        pathology_values = sorted(group["metadata_pathology"].unique())
        device_values = sorted(group["metadata_device"].unique())
        birads_values = sorted(int(value) for value in group["metadata_birads"].unique())
        histology_values = sorted(group["metadata_histology"].unique())
        fold_values = sorted(int(value) for value in group["official_outer_fold"].unique())
        split_groups = sorted(group["split_group_id"].astype(str).unique())
        flags = sorted(
            {
                flag
                for packed in group["anomaly_flags"].astype(str)
                for flag in packed.split("|")
                if flag
            }
        )
        if len(pathology_values) != 1:
            flags.append("inconsistent_case_pathology")
        if len(device_values) != 1:
            flags.append("inconsistent_case_device")
        if len(birads_values) != 1:
            flags.append("case_birads_disagreement")
        if len(fold_values) != 1:
            flags.append("official_fold_separates_case")
        if len(split_groups) != 1:
            flags.append("inconsistent_split_group")
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "manifest_version": ARTIFACT_VERSION,
                "case_id": int(case_id),
                "image_ids": "|".join(group["image_id"].astype(str)),
                "view_count": int(len(group)),
                "pathology": "|".join(pathology_values),
                "pathology_consistent": len(pathology_values) == 1,
                "device": "|".join(device_values),
                "device_consistent": len(device_values) == 1,
                "histology_values": "|".join(histology_values),
                "histology_consistent": len(histology_values) == 1,
                "birads_values": "|".join(str(value) for value in birads_values),
                "birads_consistent": len(birads_values) == 1,
                "side_values": "|".join(sorted(group["metadata_side"].astype(str).unique())),
                "official_outer_fold": fold_values[0] if len(fold_values) == 1 else pd.NA,
                "official_outer_fold_consistent": len(fold_values) == 1,
                "split_group_id": split_groups[0] if len(split_groups) == 1 else "",
                "lesion_area_pixels_min": int(group["mask_area_pixels"].min()),
                "lesion_area_pixels_median": float(group["mask_area_pixels"].median()),
                "lesion_area_pixels_max": int(group["mask_area_pixels"].max()),
                "lesion_area_fraction_min": float(group["lesion_area_fraction"].min()),
                "lesion_area_fraction_median": float(group["lesion_area_fraction"].median()),
                "lesion_area_fraction_max": float(group["lesion_area_fraction"].max()),
                "border_touching_any": bool(group["border_touching"].any()),
                "dimension_mismatch_any": bool((~group["dimension_matches_metadata"]).any()),
                "bbox_disagreement_any": bool(
                    (~group["bbox_matches_mask_metadata_convention"]).any()
                ),
                "anomaly_flags": "|".join(sorted(set(flags))),
                "qc_decision": "retain",
            }
        )
    result = pd.DataFrame.from_records(rows)
    result["official_outer_fold"] = result["official_outer_fold"].astype("Int64")
    return result


def supplied_validation_leakage(
    metadata: pd.DataFrame,
    folds: pd.DataFrame,
) -> dict[str, Any]:
    """Count paired cases whose supplied image-level validation flags disagree."""

    merged = metadata[["ID", "Case"]].merge(
        folds,
        on="ID",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError("Validation leakage audit had an incomplete ID merge.")
    paired_cases = set(
        metadata.groupby("Case").size().loc[lambda counts: counts > 1].index.astype(int)
    )
    affected: set[int] = set()
    by_column: dict[str, int] = {}
    examples: dict[str, list[int]] = {}
    for column in sorted(
        (name for name in folds if name.startswith("valid_")),
        key=lambda value: int(value.split("_")[1]),
    ):
        group_nunique = (
            merged.loc[merged["Case"].isin(paired_cases)]
            .groupby("Case")[column]
            .nunique(dropna=True)
        )
        leaking = set(group_nunique.loc[lambda counts: counts > 1].index.astype(int))
        affected.update(leaking)
        by_column[column] = len(leaking)
        examples[column] = sorted(leaking)[:10]
    return {
        "paired_case_count": len(paired_cases),
        "affected_paired_case_count": len(affected),
        "affected_fraction": len(affected) / len(paired_cases),
        "affected_case_ids_sha256": _sha256_bytes(
            ("|".join(str(value) for value in sorted(affected)) + "\n").encode("ascii")
        ),
        "by_valid_column": by_column,
        "example_case_ids_by_valid_column": examples,
    }
