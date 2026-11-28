"""Phase 3 perturbation-engine execution and label-blinded quality control."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import wasserstein_distance
from skimage.metrics import structural_similarity

from bus_feature_reliability.perturbations import (
    apply_condition,
    canonical_recipe_sha256,
    condition_catalog,
    decoded_array_sha256,
)
from bus_feature_reliability.phase1 import sha256_file
from bus_feature_reliability.phase1_splits import device_family
from bus_feature_reliability.phase2 import canonical_uint32_seed


SCHEMA_VERSION = 1
ARTIFACT_VERSION = "v1"
PHASE2_INDEX_SHA256 = "ee72f54809abb7fa8683606f67115183f5cc4f1ecfd2f074e07d9b2efc1e148c"
PHASE1_V2_SPLIT_SHA256 = "1097f9ec41ee676bb5d563d5c0ebc3205539f1740d24a8c6378f47820b44cd82"
QC_TARGET_IMAGES = 200


def _relative_posix(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": _relative_posix(path, root),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def _verify_file(path: Path, expected_bytes: int, expected_sha256: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact is missing: {path}")
    if int(path.stat().st_size) != int(expected_bytes):
        raise RuntimeError(f"Artifact size changed: {path}")
    if sha256_file(path) != expected_sha256:
        raise RuntimeError(f"Artifact hash changed: {path}")


def verify_phase2_binding(root: Path) -> dict[str, Any]:
    """Verify Phase 2 and resolve its historical sources through the snapshot."""

    index_path = root / "protocol" / "phase2_artifact_hashes_v1.csv"
    sidecar_path = root / "protocol" / "phase2_artifact_hashes_v1.sha256"
    audit_path = root / "protocol" / "phase2_freeze_audit_v1.json"
    source_snapshot = root / "protocol" / "phase2_source_snapshot_v1"
    observed = sha256_file(index_path)
    sidecar = sidecar_path.read_text(encoding="ascii").split()[0]
    if observed != PHASE2_INDEX_SHA256 or sidecar != observed:
        raise RuntimeError("Phase 2 index or sidecar changed.")
    index = pd.read_csv(index_path)
    live_count = 0
    snapshot_count = 0
    for row in index.itertuples(index=False):
        if str(row.category) == "phase2_code_protocol_test":
            path = source_snapshot / str(row.path)
            snapshot_count += 1
        else:
            path = root / str(row.path)
            live_count += 1
        _verify_file(path, int(row.bytes), str(row.sha256))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit["phase2_gate_passed"] or not audit["phase3_authorized"]:
        raise RuntimeError("Phase 2 does not authorize Phase 3.")
    if audit["phase4_feature_extraction_authorized"]:
        raise RuntimeError("Phase 2 pre-diagnostic boundary unexpectedly changed.")
    if audit["unresolved_analysis_choices"]:
        raise RuntimeError("Phase 2 contains unresolved analysis choices.")
    return {
        "phase2_artifact_index_sha256": observed,
        "phase2_gate_passed": True,
        "phase3_authorized": True,
        "phase4_feature_extraction_authorized": False,
        "unresolved_analysis_choice_count": 0,
        "verified_live_artifact_count": live_count,
        "verified_snapshot_source_count": snapshot_count,
    }


def find_forbidden_diagnostic_artifacts(root: Path) -> list[str]:
    allowed_names = {"README.md", ".gitkeep"}
    guarded = [
        root / "artifacts" / "features",
        root / "artifacts" / "embeddings",
        root / "results" / "metrics",
        root / "results" / "tables",
        root / "results" / "figures",
    ]
    return sorted(
        _relative_posix(path, root)
        for directory in guarded
        if directory.exists()
        for path in directory.rglob("*")
        if path.is_file() and path.name not in allowed_names
    )


def verify_external_seal(root: Path) -> list[str]:
    names = ("BrEaST", "Breast-Lesions-USG", "BUS-UCLM", "BUSI")
    opened = [name for name in names if (root / name).exists()]
    if opened:
        raise RuntimeError(f"External datasets must remain sealed: {opened}")
    return opened


def _quartile(values: pd.Series, cutpoints: list[float]) -> pd.Series:
    return pd.cut(
        values,
        bins=[-np.inf, *cutpoints, np.inf],
        labels=["Q1", "Q2", "Q3", "Q4"],
        include_lowest=True,
        right=True,
    ).astype("string")


def select_label_blinded_qc_sample(
    manifest: pd.DataFrame,
    phase2_config: dict[str, Any],
    *,
    target_images: int = QC_TARGET_IMAGES,
) -> pd.DataFrame:
    """Select the frozen 200-image sample without reading pathology or outcomes."""

    allowed_columns = [
        "image_id",
        "case_id",
        "image_relative_path",
        "mask_relative_path",
        "metadata_device",
        "lesion_area_fraction",
        "image_file_sha256",
        "mask_file_sha256",
    ]
    frame = manifest[allowed_columns].copy()
    frame["device_family"] = frame["metadata_device"].map(device_family)
    case_area = frame.groupby("case_id")["lesion_area_fraction"].median()
    cutpoints = phase2_config["subgroups"]["definitions"]["lesion_area_quartile"][
        "frozen_cutpoints"
    ]
    frame["case_median_lesion_area_fraction"] = frame["case_id"].map(case_area)
    frame["lesion_area_quartile"] = _quartile(
        frame["case_median_lesion_area_fraction"],
        [float(value) for value in cutpoints],
    )
    frame["selection_seed_uint32"] = frame["image_id"].map(
        lambda image_id: canonical_uint32_seed(1729, "phase3_qc_sample", image_id)
    )
    frame["selection_stratum"] = frame["device_family"] + "|" + frame["lesion_area_quartile"]
    rare_devices = {"Toshiba Aplio 300", "U-Systems"}
    rare = frame.loc[frame["device_family"].isin(rare_devices)].copy()
    rare["selection_reason"] = "include_all_rare_device_images"
    if len(rare) > target_images:
        raise RuntimeError("Rare-device rule alone exceeds the frozen QC target.")
    remaining_count = target_images - len(rare)
    common = frame.loc[~frame["image_id"].isin(rare["image_id"])].copy()
    stratum_counts = common["selection_stratum"].value_counts().sort_index()
    ideal = stratum_counts / stratum_counts.sum() * remaining_count
    allocation = np.floor(ideal).astype(int)
    leftover = remaining_count - int(allocation.sum())
    remainder_order = sorted(
        stratum_counts.index,
        key=lambda value: (
            -(float(ideal[value]) - int(allocation[value])),
            str(value),
        ),
    )
    for stratum in remainder_order[:leftover]:
        allocation[stratum] += 1
    selected_common: list[pd.DataFrame] = []
    for stratum, count in allocation.items():
        candidates = common.loc[common["selection_stratum"].eq(stratum)].sort_values(
            ["selection_seed_uint32", "image_id"],
            kind="mergesort",
        )
        chosen = candidates.head(int(count)).copy()
        chosen["selection_reason"] = "proportional_common_device_size_stratum"
        selected_common.append(chosen)
    selected = pd.concat([rare, *selected_common], ignore_index=True)
    selected = selected.sort_values(
        ["device_family", "lesion_area_quartile", "selection_seed_uint32", "image_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    if len(selected) != target_images or not selected["image_id"].is_unique:
        raise RuntimeError("Label-blinded QC sampling did not produce 200 unique images.")
    prohibited = {"metadata_pathology", "metadata_histology", "metadata_birads"}
    if prohibited.intersection(selected.columns):
        raise RuntimeError("A prohibited diagnostic label entered the QC sample.")
    return selected


def _histogram_wasserstein(clean: np.ndarray, perturbed: np.ndarray) -> float:
    bins = np.arange(256, dtype=np.float64)
    clean_weights = np.bincount(clean.ravel(), minlength=256).astype(np.float64)
    perturbed_weights = np.bincount(perturbed.ravel(), minlength=256).astype(np.float64)
    return float(
        wasserstein_distance(
            bins,
            bins,
            u_weights=clean_weights,
            v_weights=perturbed_weights,
        )
    )


def _dice_allow_empty(left: np.ndarray, right: np.ndarray) -> float:
    left_binary = np.asarray(left) > 0
    right_binary = np.asarray(right) > 0
    denominator = int(left_binary.sum()) + int(right_binary.sum())
    if denominator == 0:
        return 1.0
    return 2.0 * float(np.logical_and(left_binary, right_binary).sum()) / denominator


def _recipe_registry(catalog: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for condition in catalog:
        base_recipe = {
            "schema_version": SCHEMA_VERSION,
            "condition_id": condition["condition_id"],
            "family": condition["family"],
            "operation": condition["operation"],
            "level": condition["level"],
            "replicate": int(condition["replicate"]),
            "parameters": condition["parameters"],
            "render_in_phase3": bool(condition["render_in_phase3"]),
            "negative_control": bool(condition["negative_control"]),
            "implementation": "bus_feature_reliability.perturbations.apply_condition",
        }
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "registry_version": ARTIFACT_VERSION,
                "condition_id": condition["condition_id"],
                "family": condition["family"],
                "operation": condition["operation"],
                "level": condition["level"],
                "replicate": int(condition["replicate"]),
                "parameters_json": json.dumps(
                    condition["parameters"],
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                "render_in_phase3": bool(condition["render_in_phase3"]),
                "negative_control": bool(condition["negative_control"]),
                "base_recipe_sha256": canonical_recipe_sha256(base_recipe),
            }
        )
    return pd.DataFrame.from_records(rows)


def execute_label_blinded_qc(
    *,
    root: Path,
    sample: pd.DataFrame,
    catalog: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Render every image/mask condition for the frozen 200-image QC sample."""

    started = time.perf_counter()
    renderable = [condition for condition in catalog if condition["render_in_phase3"]]
    manifest_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    for source in sample.itertuples(index=False):
        image_path = root / str(source.image_relative_path)
        mask_path = root / str(source.mask_relative_path)
        with Image.open(image_path) as image_handle:
            image = np.asarray(image_handle.convert("L"), dtype=np.uint8)
        with Image.open(mask_path) as mask_handle:
            mask = np.asarray(mask_handle.convert("L"), dtype=np.uint8)
        input_area = int((mask > 0).sum())
        for condition in renderable:
            result = apply_condition(
                image,
                mask,
                condition,
                image_id=str(source.image_id),
            )
            parameters = dict(condition["parameters"])
            seed = int(result.metadata["seed_uint32"])
            recipe = {
                "schema_version": SCHEMA_VERSION,
                "image_id": str(source.image_id),
                "operation": condition["operation"],
                "condition_id": condition["condition_id"],
                "level": condition["level"],
                "replicate": int(condition["replicate"]),
                "parameters": parameters,
                "seed_uint32": seed,
                "input_image_sha256": str(source.image_file_sha256),
                "input_mask_sha256": str(source.mask_file_sha256),
            }
            recipe_hash = canonical_recipe_sha256(recipe)
            output_mask_binary = result.mask > 0
            output_area = int(output_mask_binary.sum())
            intensity_bounds_passed = (
                result.image.dtype == np.uint8
                and int(result.image.min()) >= 0
                and int(result.image.max()) <= 255
            )
            mask_binary_passed = set(np.unique(result.mask).tolist()).issubset({0, 255})
            valid = bool(result.valid and intensity_bounds_passed and mask_binary_passed)
            invalid_reasons = [
                reason
                for reason in (
                    result.invalid_reason,
                    "" if intensity_bounds_passed else "intensity_bounds_failure",
                    "" if mask_binary_passed else "mask_binary_failure",
                )
                if reason
            ]
            same_geometry = result.image.shape == image.shape
            mask_same_geometry = result.mask.shape == mask.shape
            ssim = (
                float(structural_similarity(image, result.image, data_range=255))
                if same_geometry
                else np.nan
            )
            histogram_distance = _histogram_wasserstein(image, result.image)
            dice = _dice_allow_empty(mask, result.mask) if mask_same_geometry else np.nan
            relative_area_change = (
                (output_area - input_area) / input_area
                if mask_same_geometry and input_area > 0
                else np.nan
            )
            overlay_pass = (
                bool(result.metadata.get("overlay_corner"))
                if condition["operation"] == "synthetic_corner_overlay"
                else True
            )
            manifest_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "analysis_version": ARTIFACT_VERSION,
                    "image_id": str(source.image_id),
                    "case_id": int(source.case_id),
                    "condition_id": condition["condition_id"],
                    "operation": condition["operation"],
                    "level": condition["level"],
                    "replicate": int(condition["replicate"]),
                    "seed_uint32": seed,
                    "input_image_sha256": str(source.image_file_sha256),
                    "input_mask_sha256": str(source.mask_file_sha256),
                    "recipe_sha256": recipe_hash,
                    "valid": valid,
                    "invalid_reason": "|".join(invalid_reasons),
                    "qc_sample": True,
                }
            )
            metric_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "qc_version": ARTIFACT_VERSION,
                    "image_id": str(source.image_id),
                    "case_id": int(source.case_id),
                    "device_family": str(source.device_family),
                    "lesion_area_quartile": str(source.lesion_area_quartile),
                    "condition_id": condition["condition_id"],
                    "family": condition["family"],
                    "operation": condition["operation"],
                    "level": condition["level"],
                    "replicate": int(condition["replicate"]),
                    "seed_uint32": seed,
                    "valid": valid,
                    "invalid_reason": "|".join(invalid_reasons),
                    "output_image_sha256": decoded_array_sha256(result.image),
                    "output_mask_sha256": decoded_array_sha256(result.mask),
                    "input_mask_area_pixels": input_area,
                    "output_mask_area_pixels": output_area,
                    "mask_dice": dice,
                    "relative_mask_area_change": relative_area_change,
                    "ssim": ssim,
                    "histogram_wasserstein": histogram_distance,
                    "intensity_min": int(result.image.min()),
                    "intensity_max": int(result.image.max()),
                    "intensity_bounds_passed": intensity_bounds_passed,
                    "mask_binary_passed": mask_binary_passed,
                    "overlay_nonintersection_passed": overlay_pass,
                    "output_height": int(result.image.shape[0]),
                    "output_width": int(result.image.shape[1]),
                    "operation_metadata_json": json.dumps(
                        result.metadata,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                }
            )
    runtime_seconds = time.perf_counter() - started
    return (
        pd.DataFrame.from_records(manifest_rows),
        pd.DataFrame.from_records(metric_rows),
        runtime_seconds,
    )


def summarize_qc(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = ["condition_id", "family", "operation", "level"]
    for keys, group in metrics.groupby(group_columns, sort=False):
        condition_id, family, operation, level = keys
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "summary_version": ARTIFACT_VERSION,
                "condition_id": condition_id,
                "family": family,
                "operation": operation,
                "level": level,
                "evaluated_rows": int(len(group)),
                "unique_images": int(group["image_id"].nunique()),
                "valid_rows": int(group["valid"].sum()),
                "invalid_rows": int((~group["valid"]).sum()),
                "valid_fraction": float(group["valid"].mean()),
                "median_mask_dice": float(group["mask_dice"].median()),
                "median_relative_mask_area_change": float(
                    group["relative_mask_area_change"].median()
                ),
                "median_ssim": float(group["ssim"].median()),
                "median_histogram_wasserstein": float(group["histogram_wasserstein"].median()),
                "all_intensity_bounds_passed": bool(group["intensity_bounds_passed"].all()),
                "all_masks_binary": bool(group["mask_binary_passed"].all()),
                "all_overlay_nonintersections_passed": bool(
                    group["overlay_nonintersection_passed"].all()
                ),
            }
        )
    return pd.DataFrame.from_records(rows)


def _ordered_values(
    summary: pd.DataFrame,
    operation: str,
    condition_ids: list[str],
    metric: str,
) -> list[float]:
    values: list[float] = []
    operation_rows = summary.loc[summary["operation"].eq(operation)].set_index("condition_id")
    for condition_id in condition_ids:
        values.append(float(operation_rows.loc[condition_id, metric]))
    return values


def build_severity_decision_log(summary: pd.DataFrame) -> pd.DataFrame:
    """Apply frozen technical coverage and aggregate severity-order rules."""

    monotonic_rules = [
        {
            "operation": "relative_erosion",
            "condition_ids": [
                "relative_erosion_0.05_req",
                "relative_erosion_0.10_req",
                "relative_erosion_0.20_req",
            ],
            "metric": "median_relative_mask_area_change",
            "direction": "nonincreasing",
        },
        {
            "operation": "relative_dilation",
            "condition_ids": [
                "relative_dilation_0.05_req",
                "relative_dilation_0.10_req",
                "relative_dilation_0.20_req",
            ],
            "metric": "median_relative_mask_area_change",
            "direction": "nondecreasing",
        },
        {
            "operation": "signed_distance_boundary_jitter",
            "condition_ids": [
                "signed_distance_boundary_jitter_0.05_req",
                "signed_distance_boundary_jitter_0.10_req",
            ],
            "metric": "median_mask_dice",
            "direction": "nonincreasing",
        },
        {
            "operation": "multiplicative_speckle",
            "condition_ids": [
                "multiplicative_speckle_sigma_0.03",
                "multiplicative_speckle_sigma_0.07",
            ],
            "metric": "median_ssim",
            "direction": "nonincreasing",
        },
        {
            "operation": "gaussian_blur",
            "condition_ids": [
                "gaussian_blur_sigma_0.5px",
                "gaussian_blur_sigma_1.0px",
            ],
            "metric": "median_ssim",
            "direction": "nonincreasing",
        },
        {
            "operation": "jpeg",
            "condition_ids": ["jpeg_quality_90", "jpeg_quality_70"],
            "metric": "median_ssim",
            "direction": "nonincreasing",
        },
    ]
    operation_monotonic: dict[str, tuple[bool, str]] = {}
    for rule in monotonic_rules:
        values = _ordered_values(
            summary,
            rule["operation"],
            rule["condition_ids"],
            rule["metric"],
        )
        differences = np.diff(values)
        if rule["direction"] == "nonincreasing":
            passed = bool((differences <= 1e-12).all())
        else:
            passed = bool((differences >= -1e-12).all())
        detail = f"{rule['metric']}={json.dumps(values)}; " f"expected={rule['direction']}"
        operation_monotonic[rule["operation"]] = (passed, detail)

    primary_conditions = {
        "signed_distance_boundary_jitter_0.10_req",
        "zero_outside_lesion_plus_0.25_req_ring",
    }
    rows = []
    for source in summary.itertuples(index=False):
        primary = str(source.condition_id) in primary_conditions
        minimum_valid_fraction = 0.95 if primary else 0.90
        coverage_passed = float(source.valid_fraction) >= minimum_valid_fraction
        technical_passed = bool(
            source.all_intensity_bounds_passed
            and source.all_masks_binary
            and source.all_overlay_nonintersections_passed
        )
        monotonic_passed, monotonic_detail = operation_monotonic.get(
            str(source.operation),
            (True, "not_applicable"),
        )
        passed = coverage_passed and technical_passed and monotonic_passed
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "decision_version": ARTIFACT_VERSION,
                "condition_id": source.condition_id,
                "family": source.family,
                "operation": source.operation,
                "level": source.level,
                "primary_h1_or_h2_condition": primary,
                "minimum_valid_fraction": minimum_valid_fraction,
                "observed_valid_fraction": float(source.valid_fraction),
                "coverage_gate_passed": coverage_passed,
                "technical_gate_passed": technical_passed,
                "severity_order_gate_passed": monotonic_passed,
                "severity_order_evidence": monotonic_detail,
                "automated_decision": (
                    "retain_pending_blinded_visual_review"
                    if passed
                    else "stop_and_review_before_feature_extraction"
                ),
            }
        )
    return pd.DataFrame.from_records(rows)


def _outline(mask: np.ndarray) -> np.ndarray:
    binary = np.asarray(mask) > 0
    return binary & ~ndimage_binary_erosion(binary)


def ndimage_binary_erosion(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    return ndimage.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool))


def _thumbnail_with_mask(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    size: int = 168,
) -> Image.Image:
    base = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="L").convert("RGB")
    resized = base.resize((size, size), Image.Resampling.BILINEAR)
    mask_resized = (
        np.asarray(
            Image.fromarray(
                np.where(np.asarray(mask) > 0, 255, 0).astype(np.uint8),
                mode="L",
            ).resize((size, size), Image.Resampling.NEAREST)
        )
        > 0
    )
    outline = _outline(mask_resized)
    array = np.asarray(resized).copy()
    array[outline] = np.array([255, 48, 48], dtype=np.uint8)
    return Image.fromarray(array, mode="RGB")


def _find_condition(
    catalog: list[dict[str, Any]],
    condition_id: str,
    replicate: int = 1,
) -> dict[str, Any]:
    matches = [
        condition
        for condition in catalog
        if condition["condition_id"] == condition_id
        and int(condition["replicate"]) == int(replicate)
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one condition {condition_id} replicate {replicate}; "
            f"found {len(matches)}."
        )
    return matches[0]


def _representative_rows(sample: pd.DataFrame) -> pd.DataFrame:
    selected: list[pd.Series] = []
    for device in ["GE Logiq 5", "GE Logiq 7", "Toshiba Aplio 300", "U-Systems"]:
        candidates = sample.loc[sample["device_family"].eq(device)].sort_values(
            ["lesion_area_quartile", "selection_seed_uint32", "image_id"],
            kind="mergesort",
        )
        if candidates.empty:
            continue
        preferred_quartile = {
            "GE Logiq 5": "Q1",
            "GE Logiq 7": "Q2",
            "Toshiba Aplio 300": "Q3",
            "U-Systems": "Q4",
        }[device]
        preferred = candidates.loc[candidates["lesion_area_quartile"].eq(preferred_quartile)]
        selected.append((preferred if not preferred.empty else candidates).iloc[0])
    return pd.DataFrame(selected).reset_index(drop=True)


def _contact_sheet(
    *,
    root: Path,
    representatives: pd.DataFrame,
    catalog: list[dict[str, Any]],
    columns: list[tuple[str, str, int]],
    path: Path,
) -> None:
    cell_width = 180
    cell_height = 204
    label_height = 34
    sheet = Image.new(
        "RGB",
        (cell_width * len(columns), cell_height * len(representatives)),
        color=(245, 245, 245),
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for row_index, source in representatives.iterrows():
        with Image.open(root / str(source["image_relative_path"])) as handle:
            image = np.asarray(handle.convert("L"), dtype=np.uint8)
        with Image.open(root / str(source["mask_relative_path"])) as handle:
            mask = np.asarray(handle.convert("L"), dtype=np.uint8)
        for column_index, (label, condition_id, replicate) in enumerate(columns):
            if condition_id == "clean_reference":
                output_image, output_mask = image, mask
            elif condition_id == "clean_letterbox_reference":
                condition = {
                    "operation": "resize_interpolation",
                    "condition_id": condition_id,
                    "level": "bicubic",
                    "replicate": 1,
                    "parameters": {"interpolation": "bicubic", "target_size": 224},
                }
                result = apply_condition(
                    image,
                    mask,
                    condition,
                    image_id=str(source["image_id"]),
                )
                output_image, output_mask = result.image, result.mask
            else:
                condition = _find_condition(catalog, condition_id, replicate)
                result = apply_condition(
                    image,
                    mask,
                    condition,
                    image_id=str(source["image_id"]),
                )
                output_image, output_mask = result.image, result.mask
            thumbnail = _thumbnail_with_mask(output_image, output_mask)
            x = column_index * cell_width + 6
            y = row_index * cell_height + label_height
            sheet.paste(thumbnail, (x, y))
            if column_index == 0:
                row_label = (
                    f"{source['image_id']} | {source['device_family']} | "
                    f"{source['lesion_area_quartile']}"
                )
                draw.text((x, row_index * cell_height + 2), row_label, fill=(0, 0, 0), font=font)
            draw.text(
                (x, row_index * cell_height + 18),
                label,
                fill=(20, 20, 20),
                font=font,
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, format="PNG", optimize=True)


def create_contact_sheets(
    *,
    root: Path,
    sample: pd.DataFrame,
    catalog: list[dict[str, Any]],
    output_dir: Path,
) -> list[Path]:
    representatives = _representative_rows(sample)
    specifications = [
        (
            "mask_severity_v1.png",
            [
                ("Clean", "clean_reference", 1),
                ("Erode 5%", "relative_erosion_0.05_req", 1),
                ("Erode 20%", "relative_erosion_0.20_req", 1),
                ("Dilate 20%", "relative_dilation_0.20_req", 1),
                ("Jitter 10% r1", "signed_distance_boundary_jitter_0.10_req", 1),
                ("Jitter 10% r2", "signed_distance_boundary_jitter_0.10_req", 2),
                ("Jitter 10% r3", "signed_distance_boundary_jitter_0.10_req", 3),
                ("Shift control", "translated_mask_0.50_req_control", 1),
            ],
        ),
        (
            "appearance_context_v1.png",
            [
                ("Clean", "clean_reference", 1),
                ("Gamma 0.80", "gamma_0.80", 1),
                ("Gamma 1.20", "gamma_1.20", 1),
                ("Speckle .07", "multiplicative_speckle_sigma_0.07", 1),
                ("Blur 1px", "gaussian_blur_sigma_1.0px", 1),
                ("JPEG 70", "jpeg_quality_70", 1),
                ("H2 background", "zero_outside_lesion_plus_0.25_req_ring", 1),
                ("Corner control", "synthetic_corner_overlay_16px_control", 1),
            ],
        ),
        (
            "crop_alignment_v1.png",
            [
                ("Clean letterbox", "clean_letterbox_reference", 1),
                ("Bilinear", "resize_interpolation_bilinear", 1),
                ("Crop 0.5req", "lesion_centered_crop_margin_0.5_req", 1),
                ("Crop 1.0req", "lesion_centered_crop_margin_1.0_req", 1),
                ("Crop 2.0req", "lesion_centered_crop_margin_2.0_req", 1),
            ],
        ),
    ]
    paths: list[Path] = []
    for filename, columns in specifications:
        path = output_dir / filename
        _contact_sheet(
            root=root,
            representatives=representatives,
            catalog=catalog,
            columns=columns,
            path=path,
        )
        paths.append(path)
    return paths


def _preliminary_report(
    *,
    path: Path,
    sample: pd.DataFrame,
    recipe_registry: pd.DataFrame,
    manifest: pd.DataFrame,
    summary: pd.DataFrame,
    decisions: pd.DataFrame,
    contact_sheets: list[Path],
    runtime_seconds: float,
    root: Path,
) -> None:
    primary = decisions.loc[decisions["primary_h1_or_h2_condition"]]
    lines = [
        "# Paper 1 Phase 3 preliminary label-blinded QC report v1",
        "",
        "Status: **AWAITING BLINDED VISUAL REVIEW AND NOTEBOOK EXECUTION**",
        "",
        f"- QC images: `{sample['image_id'].nunique()}`.",
        f"- Rendered manifest rows: `{len(manifest)}`.",
        f"- Canonical recipe rows: `{len(recipe_registry)}`.",
        f"- Renderable conditions including stochastic replicates: "
        f"`{recipe_registry['render_in_phase3'].sum()}`.",
        f"- Runtime: `{runtime_seconds:.2f}` seconds.",
        "- Pathology, histology, BI-RADS, and model outputs were absent from the "
        "sample and QC tables.",
        "",
        "## Sample composition",
        "",
        "| Device | Images |",
        "|---|---:|",
        *[
            f"| {device} | {count} |"
            for device, count in sample["device_family"].value_counts().items()
        ],
        "",
        "## Automated primary-condition gates",
        "",
        "| Condition | Valid fraction | Coverage | Technical | Severity order |",
        "|---|---:|---|---|---|",
        *[
            (
                f"| `{row.condition_id}` | {row.observed_valid_fraction:.3f} | "
                f"{'PASS' if row.coverage_gate_passed else 'FAIL'} | "
                f"{'PASS' if row.technical_gate_passed else 'FAIL'} | "
                f"{'PASS' if row.severity_order_gate_passed else 'FAIL'} |"
            )
            for row in primary.itertuples(index=False)
        ],
        "",
        "## Blinded contact sheets",
        "",
        *[f"- `{_relative_posix(item, root)}`" for item in contact_sheets],
        "",
        "The final Phase 3 gate is not issued until these sheets are reviewed "
        "without diagnostic labels and the executed notebook records the saved "
        "quantitative views.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def generate_phase3_qc_data(root: Path) -> dict[str, Any]:
    """Generate label-blinded QC data and visual review surfaces."""

    phase2_binding = verify_phase2_binding(root)
    forbidden = find_forbidden_diagnostic_artifacts(root)
    if forbidden:
        raise RuntimeError(f"Diagnostic artifacts exist before Phase 3: {forbidden}")
    external_opened = verify_external_seal(root)
    phase2_config = yaml.safe_load(
        (root / "configs" / "phase2_analysis.yaml").read_text(encoding="utf-8")
    )
    perturbation_config = yaml.safe_load(
        (root / "configs" / "perturbations.yaml").read_text(encoding="utf-8")
    )
    source_manifest = pd.read_parquet(root / "data" / "manifests" / "busbra_manifest_v1.parquet")
    sample = select_label_blinded_qc_sample(source_manifest, phase2_config)
    catalog = condition_catalog(perturbation_config)
    recipe_registry = _recipe_registry(catalog)

    perturbation_dir = root / "artifacts" / "perturbations"
    qa_dir = root / "artifacts" / "qa" / "phase3"
    contacts_dir = qa_dir / "contact_sheets"
    perturbation_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    sample_path = qa_dir / "qc_sample_v1.csv"
    sample_output_columns = [
        "image_id",
        "case_id",
        "image_relative_path",
        "mask_relative_path",
        "metadata_device",
        "device_family",
        "lesion_area_fraction",
        "case_median_lesion_area_fraction",
        "lesion_area_quartile",
        "selection_stratum",
        "selection_seed_uint32",
        "selection_reason",
        "image_file_sha256",
        "mask_file_sha256",
    ]
    _write_csv(sample[sample_output_columns], sample_path)
    recipe_path = perturbation_dir / "perturbation_recipe_registry_v1.csv"
    _write_csv(recipe_registry, recipe_path)

    manifest, metrics, runtime_seconds = execute_label_blinded_qc(
        root=root,
        sample=sample,
        catalog=catalog,
    )
    manifest_path = perturbation_dir / "perturbation_manifest_v1.parquet"
    manifest.to_parquet(manifest_path, index=False, compression="zstd")
    metrics_path = qa_dir / "perturbation_qc_metrics_v1.parquet"
    metrics.to_parquet(metrics_path, index=False, compression="zstd")
    summary = summarize_qc(metrics)
    summary_path = qa_dir / "perturbation_qc_summary_v1.csv"
    _write_csv(summary, summary_path)
    decisions = build_severity_decision_log(summary)
    decision_path = qa_dir / "severity_decision_log_v1.csv"
    _write_csv(decisions, decision_path)
    contact_sheets = create_contact_sheets(
        root=root,
        sample=sample,
        catalog=catalog,
        output_dir=contacts_dir,
    )
    preliminary_report_path = qa_dir / "phase3_qc_preliminary_report_v1.md"
    _preliminary_report(
        path=preliminary_report_path,
        sample=sample,
        recipe_registry=recipe_registry,
        manifest=manifest,
        summary=summary,
        decisions=decisions,
        contact_sheets=contact_sheets,
        runtime_seconds=runtime_seconds,
        root=root,
    )
    raw_paths = [
        sample_path,
        recipe_path,
        manifest_path,
        metrics_path,
        summary_path,
        decision_path,
        *contact_sheets,
        preliminary_report_path,
    ]
    data_ready = {
        "schema_version": SCHEMA_VERSION,
        "artifact_version": ARTIFACT_VERSION,
        "status": "awaiting_blinded_visual_review_and_notebook",
        "phase2_binding": phase2_binding,
        "pre_diagnostic_verification": {
            "diagnostic_artifacts": forbidden,
            "external_dataset_directories_opened": external_opened,
            "pathology_used_for_sampling_or_qc": False,
            "model_outputs_used_for_sampling_or_qc": False,
        },
        "qc_image_count": int(sample["image_id"].nunique()),
        "recipe_registry_row_count": int(len(recipe_registry)),
        "renderable_recipe_row_count": int(recipe_registry["render_in_phase3"].sum()),
        "perturbation_manifest_row_count": int(len(manifest)),
        "valid_manifest_row_count": int(manifest["valid"].sum()),
        "invalid_manifest_row_count": int((~manifest["valid"]).sum()),
        "runtime_seconds": runtime_seconds,
        "raw_artifact_hashes": [_file_record(path, root) for path in raw_paths],
    }
    data_ready_path = qa_dir / "phase3_qc_data_ready_v1.json"
    _write_json(data_ready, data_ready_path)
    return {
        "status": "awaiting_blinded_visual_review_and_notebook",
        "phase3_gate_passed": False,
        "qc_image_count": data_ready["qc_image_count"],
        "renderable_recipe_row_count": data_ready["renderable_recipe_row_count"],
        "perturbation_manifest_row_count": data_ready["perturbation_manifest_row_count"],
        "invalid_manifest_row_count": data_ready["invalid_manifest_row_count"],
        "runtime_seconds": runtime_seconds,
        "contact_sheets": [_relative_posix(path, root) for path in contact_sheets],
        "data_ready_artifact": _relative_posix(data_ready_path, root),
        "next_action": "complete blinded visual review and execute the Phase 3 notebook",
    }


def _verify_data_ready(root: Path) -> dict[str, Any]:
    path = root / "artifacts" / "qa" / "phase3" / "phase3_qc_data_ready_v1.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    for record in payload["raw_artifact_hashes"]:
        _verify_file(
            root / record["path"],
            int(record["bytes"]),
            str(record["sha256"]),
        )
    return payload


def _load_visual_review(root: Path) -> dict[str, Any]:
    path = root / "configs" / "phase3_visual_review.yaml"
    if not path.is_file():
        raise FileNotFoundError("configs/phase3_visual_review.yaml is required for finalization.")
    review = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = {
        "reviewed_without_pathology_labels",
        "reviewed_without_model_outputs",
        "overall_decision",
        "contact_sheets",
    }
    if not required.issubset(review["visual_review"]):
        raise ValueError("Visual review record is incomplete.")
    if not review["visual_review"]["reviewed_without_pathology_labels"]:
        raise ValueError("Visual review must remain pathology-blinded.")
    if not review["visual_review"]["reviewed_without_model_outputs"]:
        raise ValueError("Visual review must remain model-output-blinded.")
    return review


def _verify_notebook_execution(root: Path) -> tuple[dict[str, Any], list[Path]]:
    marker_path = root / "artifacts" / "qa" / "phase3" / "notebook" / "notebook_execution_v1.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker["status"] != "pass":
        raise RuntimeError("Phase 3 notebook execution marker is not passing.")
    figure_paths = [root / value for value in marker["saved_figures"]]
    for path in figure_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Notebook figure missing: {path}")
    return marker, figure_paths


def _final_report(
    *,
    path: Path,
    data_ready: dict[str, Any],
    summary: pd.DataFrame,
    decisions: pd.DataFrame,
    review: dict[str, Any],
    notebook: dict[str, Any],
    phase3_gate_passed: bool,
) -> None:
    failures = decisions.loc[
        ~(
            decisions["coverage_gate_passed"]
            & decisions["technical_gate_passed"]
            & decisions["severity_order_gate_passed"]
        )
    ]
    review_payload = review["visual_review"]
    lines = [
        "# Paper 1 Phase 3 perturbation and label-blinded QC report v1",
        "",
        f"Phase 3 gate: **{'PASSED' if phase3_gate_passed else 'BLOCKED'}**  ",
        (
            "Phase 4 representation/compute pilot is authorized on the frozen "
            "approximately 200-image audit scope."
            if phase3_gate_passed
            else "Phase 4 is not authorized."
        ),
        "",
        "## Execution boundary",
        "",
        f"- QC images: `{data_ready['qc_image_count']}`.",
        f"- Canonical recipe rows: `{data_ready['recipe_registry_row_count']}`.",
        f"- Renderable recipe rows: `{data_ready['renderable_recipe_row_count']}`.",
        f"- Evaluated image-recipe rows: " f"`{data_ready['perturbation_manifest_row_count']}`.",
        f"- Invalid evaluated rows: `{data_ready['invalid_manifest_row_count']}`.",
        f"- Runtime: `{data_ready['runtime_seconds']:.2f}` seconds.",
        "- Pathology labels used: `false`.",
        "- Model outputs used: `false`.",
        "- Diagnostic features extracted: `false`.",
        "- External datasets opened: `false`.",
        "",
        "## Automated gates",
        "",
        f"- Conditions summarized: `{len(summary)}`.",
        f"- Conditions failing coverage/technical/order gates: `{len(failures)}`.",
        "| Condition | Valid fraction | Coverage | Technical | Severity order |",
        "|---|---:|---|---|---|",
        *[
            (
                f"| `{row.condition_id}` | {row.observed_valid_fraction:.3f} | "
                f"{'PASS' if row.coverage_gate_passed else 'FAIL'} | "
                f"{'PASS' if row.technical_gate_passed else 'FAIL'} | "
                f"{'PASS' if row.severity_order_gate_passed else 'FAIL'} |"
            )
            for row in decisions.itertuples(index=False)
        ],
        "",
        "## Blinded visual review",
        "",
        f"- Overall decision: `{review_payload['overall_decision']}`.",
        *[
            f"- `{name}`: `{details['decision']}` - {details['note']}"
            for name, details in review_payload["contact_sheets"].items()
        ],
        "",
        "## Notebook",
        "",
        f"- Notebook: `{notebook['notebook_path']}`.",
        f"- Executed at UTC: `{notebook['executed_at_utc']}`.",
        *[f"- Saved figure: `{figure}`." for figure in notebook["saved_figures"]],
        "",
        "## Decision",
        "",
        (
            "All frozen renderable settings are retained. Primary H1 and H2 "
            "conditions passed their technical coverage gates, masks remained "
            "binary or were explicitly invalidated, aggregate severity order "
            "was demonstrated, and visual review found no anatomical or "
            "alignment reason for a label-blinded amendment."
            if phase3_gate_passed
            else "One or more frozen gates failed; stop before Phase 4."
        ),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_phase3_artifact_index(
    *,
    root: Path,
    generated_paths: Iterable[Path],
) -> tuple[Path, Path]:
    phase2_bound = [
        root / "protocol" / "phase2_artifact_hashes_v1.csv",
        root / "protocol" / "phase2_artifact_hashes_v1.sha256",
        root / "protocol" / "phase2_freeze_audit_v1.json",
        root / "protocol" / "statistical_analysis_plan_v1.yaml",
        root / "splits" / "paper1_outer_inner_v2.parquet",
    ]
    current_sources = [
        root / "src" / "bus_feature_reliability" / "perturbations.py",
        root / "src" / "bus_feature_reliability" / "phase3.py",
        root / "scripts" / "run_phase3.py",
        root / "tests" / "test_phase3_integrity.py",
        root / "tests" / "test_phase2_integrity.py",
        root / "configs" / "perturbations.yaml",
        root / "configs" / "phase3_visual_review.yaml",
        root / "paper-1.md",
        root / "phase-3-task.md",
        root / "README.md",
        root / "notebooks" / "Do Stable Features Travel Study.ipynb",
    ]
    phase2_snapshot = sorted(
        path
        for path in (root / "protocol" / "phase2_source_snapshot_v1").rglob("*")
        if path.is_file()
    )
    records: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for category, paths in (
        ("generated_phase3_artifact", generated_paths),
        ("bound_phase2_artifact", phase2_bound),
        ("phase3_code_protocol_test_notebook", current_sources),
        ("preserved_phase2_source_snapshot", phase2_snapshot),
    ):
        for path in sorted(set(paths)):
            if path in seen or not path.exists():
                continue
            seen.add(path)
            records.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "index_version": ARTIFACT_VERSION,
                    "category": category,
                    **_file_record(path, root),
                }
            )
    provenance = root / "artifacts" / "provenance"
    provenance.mkdir(parents=True, exist_ok=True)
    index_path = provenance / "phase3_artifact_hashes_v1.csv"
    _write_csv(pd.DataFrame.from_records(records), index_path)
    sidecar_path = provenance / "phase3_artifact_hashes_v1.sha256"
    sidecar_path.write_text(
        f"{sha256_file(index_path)}  {index_path.name}\n",
        encoding="ascii",
        newline="\n",
    )
    return index_path, sidecar_path


def finalize_phase3(root: Path) -> dict[str, Any]:
    phase2_binding = verify_phase2_binding(root)
    forbidden = find_forbidden_diagnostic_artifacts(root)
    if forbidden:
        raise RuntimeError(f"Diagnostic artifacts exist before Phase 3 finalization: {forbidden}")
    external_opened = verify_external_seal(root)
    data_ready = _verify_data_ready(root)
    review = _load_visual_review(root)
    notebook, notebook_figures = _verify_notebook_execution(root)
    qa_dir = root / "artifacts" / "qa" / "phase3"
    summary = pd.read_csv(qa_dir / "perturbation_qc_summary_v1.csv")
    decisions = pd.read_csv(qa_dir / "severity_decision_log_v1.csv")
    automated_passed = bool(
        (
            decisions["coverage_gate_passed"]
            & decisions["technical_gate_passed"]
            & decisions["severity_order_gate_passed"]
        ).all()
    )
    visual_passed = review["visual_review"]["overall_decision"] == "pass"
    phase3_gate_passed = automated_passed and visual_passed

    report_path = qa_dir / "phase3_qc_report_v1.md"
    _final_report(
        path=report_path,
        data_ready=data_ready,
        summary=summary,
        decisions=decisions,
        review=review,
        notebook=notebook,
        phase3_gate_passed=phase3_gate_passed,
    )
    audit = {
        "schema_version": SCHEMA_VERSION,
        "audit_version": ARTIFACT_VERSION,
        "phase": "Phase 3",
        "status": "pass" if phase3_gate_passed else "blocked",
        "phase3_gate_passed": phase3_gate_passed,
        "phase4_pilot_authorized": phase3_gate_passed,
        "phase4_scope": (
            "representation and compute pilot on approximately 200 audit-approved images"
            if phase3_gate_passed
            else "not_authorized"
        ),
        "full_feature_extraction_authorized": False,
        "phase2_binding": phase2_binding,
        "pre_diagnostic_verification": {
            "diagnostic_artifacts": forbidden,
            "external_dataset_directories_opened": external_opened,
            "pathology_used_for_sampling_or_qc": False,
            "model_outputs_used_for_sampling_or_qc": False,
        },
        "qc_execution": data_ready,
        "automated_gate_passed": automated_passed,
        "blinded_visual_review": review["visual_review"],
        "notebook_execution": notebook,
        "condition_count": int(len(summary)),
        "condition_failure_count": int(
            (
                ~(
                    decisions["coverage_gate_passed"]
                    & decisions["technical_gate_passed"]
                    & decisions["severity_order_gate_passed"]
                )
            ).sum()
        ),
        "primary_condition_decisions": decisions.loc[
            decisions["primary_h1_or_h2_condition"]
        ].to_dict(orient="records"),
        "unresolved_issues": (
            []
            if phase3_gate_passed
            else [
                {
                    "issue": "phase3_qc_gate_failure",
                    "blocking_phase4": True,
                }
            ]
        ),
    }
    audit_path = qa_dir / "phase3_audit_v1.json"
    _write_json(audit, audit_path)
    generated_paths = [
        *[root / record["path"] for record in data_ready["raw_artifact_hashes"]],
        qa_dir / "phase3_qc_data_ready_v1.json",
        root / "configs" / "phase3_visual_review.yaml",
        root / "notebooks" / "Do Stable Features Travel Study.ipynb",
        root / "artifacts" / "qa" / "phase3" / "notebook" / "notebook_execution_v1.json",
        *notebook_figures,
        report_path,
        audit_path,
    ]
    index_path, sidecar_path = write_phase3_artifact_index(
        root=root,
        generated_paths=generated_paths,
    )
    return {
        "status": audit["status"],
        "phase3_gate_passed": phase3_gate_passed,
        "phase4_pilot_authorized": audit["phase4_pilot_authorized"],
        "full_feature_extraction_authorized": False,
        "qc_image_count": data_ready["qc_image_count"],
        "evaluated_recipe_rows": data_ready["perturbation_manifest_row_count"],
        "invalid_recipe_rows": data_ready["invalid_manifest_row_count"],
        "condition_count": audit["condition_count"],
        "condition_failure_count": audit["condition_failure_count"],
        "artifact_index_sha256": sha256_file(index_path),
        "artifact_index_sidecar": _relative_posix(sidecar_path, root),
        "unresolved_issues": audit["unresolved_issues"],
    }


def verify_existing_phase3(root: Path) -> dict[str, Any]:
    index_path = root / "artifacts" / "provenance" / "phase3_artifact_hashes_v1.csv"
    sidecar_path = root / "artifacts" / "provenance" / "phase3_artifact_hashes_v1.sha256"
    audit_path = root / "artifacts" / "qa" / "phase3" / "phase3_audit_v1.json"
    expected = sidecar_path.read_text(encoding="ascii").split()[0]
    observed = sha256_file(index_path)
    if expected != observed:
        raise RuntimeError("Phase 3 index sidecar does not match.")
    index = pd.read_csv(index_path)
    source_snapshot = root / "artifacts" / "provenance" / "phase3_source_snapshot_v1"
    for row in index.itertuples(index=False):
        historical_source = (
            str(row.category) == "phase3_code_protocol_test_notebook"
            or str(row.path) == "notebooks/phase3_perturbation_qc.ipynb"
        )
        path = source_snapshot / str(row.path) if historical_source else root / str(row.path)
        _verify_file(path, int(row.bytes), str(row.sha256))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    return {
        "status": "verified_existing_phase3",
        "phase3_gate_passed": bool(audit["phase3_gate_passed"]),
        "phase4_pilot_authorized": bool(audit["phase4_pilot_authorized"]),
        "full_feature_extraction_authorized": bool(audit["full_feature_extraction_authorized"]),
        "artifact_index_sha256": observed,
        "verified_artifact_count": int(len(index)),
        "unresolved_issues": audit["unresolved_issues"],
    }


def run_phase3(
    project_root: Path,
    *,
    finalize_only: bool = False,
    rebuild: bool = False,
) -> dict[str, Any]:
    root = project_root.resolve()
    index_path = root / "artifacts" / "provenance" / "phase3_artifact_hashes_v1.csv"
    if index_path.exists() and not rebuild:
        return verify_existing_phase3(root)
    if finalize_only:
        return finalize_phase3(root)
    return generate_phase3_qc_data(root)
