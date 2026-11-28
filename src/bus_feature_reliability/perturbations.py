"""Deterministic, label-blind image and mask perturbations for Paper 1.

Every operation is a pure function of the image, mask, frozen parameters, and
canonical seed. Diagnostic labels and model outputs are neither accepted nor
available to this module.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage

from bus_feature_reliability.phase2 import canonical_uint32_seed


@dataclass(frozen=True)
class PerturbationResult:
    image: np.ndarray
    mask: np.ndarray
    valid: bool
    invalid_reason: str
    metadata: dict[str, Any]


def _as_gray_uint8(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError("Perturbations require a two-dimensional grayscale image.")
    if array.dtype != np.uint8:
        raise ValueError("Perturbations require uint8 image input.")
    return np.ascontiguousarray(array)


def _as_mask_bool(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError("Perturbations require a two-dimensional mask.")
    unique = set(np.unique(array).tolist())
    if not unique.issubset({0, 1, 255}):
        raise ValueError(f"Mask must be binary; observed values: {sorted(unique)}")
    result = array > 0
    if not bool(result.any()):
        raise ValueError("Input mask must be nonempty.")
    return np.ascontiguousarray(result)


def mask_uint8(mask: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(mask, dtype=bool), 255, 0).astype(np.uint8)


def equivalent_radius(mask: np.ndarray) -> float:
    binary = _as_mask_bool(mask)
    return math.sqrt(float(binary.sum()) / math.pi)


def decoded_array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    prefix = (f"{contiguous.shape[0]}|{contiguous.shape[1]}|{contiguous.dtype.str}|").encode(
        "ascii"
    )
    return hashlib.sha256(prefix + contiguous.tobytes()).hexdigest()


def canonical_recipe_sha256(recipe: dict[str, Any]) -> str:
    payload = json.dumps(
        recipe,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def binary_dice(left: np.ndarray, right: np.ndarray) -> float:
    left_binary = _as_mask_bool(left)
    right_binary = _as_mask_bool(right)
    denominator = int(left_binary.sum()) + int(right_binary.sum())
    if denominator == 0:
        return 1.0
    return 2.0 * float(np.logical_and(left_binary, right_binary).sum()) / denominator


def _valid_result(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    metadata: dict[str, Any] | None = None,
) -> PerturbationResult:
    image_uint8 = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    mask_binary = np.asarray(mask, dtype=bool)
    valid = bool(mask_binary.any())
    return PerturbationResult(
        image=np.ascontiguousarray(image_uint8),
        mask=mask_uint8(mask_binary),
        valid=valid,
        invalid_reason="" if valid else "empty_output_mask",
        metadata=metadata or {},
    )


def _invalid_result(
    image: np.ndarray,
    mask: np.ndarray,
    reason: str,
    *,
    metadata: dict[str, Any] | None = None,
) -> PerturbationResult:
    return PerturbationResult(
        image=np.ascontiguousarray(np.asarray(image, dtype=np.uint8)),
        mask=mask_uint8(np.asarray(mask, dtype=bool)),
        valid=False,
        invalid_reason=reason,
        metadata=metadata or {},
    )


def _relative_erosion(mask: np.ndarray, fraction: float) -> np.ndarray:
    binary = _as_mask_bool(mask)
    distance = float(fraction) * equivalent_radius(binary)
    return ndimage.distance_transform_edt(binary) > distance


def _relative_dilation(mask: np.ndarray, fraction: float) -> np.ndarray:
    binary = _as_mask_bool(mask)
    distance = float(fraction) * equivalent_radius(binary)
    return binary | (ndimage.distance_transform_edt(~binary) <= distance)


def _signed_distance_jitter(
    mask: np.ndarray,
    *,
    amplitude_fraction: float,
    smoothing_fraction: float,
    seed: int,
) -> np.ndarray:
    binary = _as_mask_bool(mask)
    radius = equivalent_radius(binary)
    signed_distance = ndimage.distance_transform_edt(binary) - ndimage.distance_transform_edt(
        ~binary
    )
    rng = np.random.default_rng(seed)
    field = rng.standard_normal(binary.shape)
    smoothed = ndimage.gaussian_filter(
        field,
        sigma=max(float(smoothing_fraction) * radius, 0.5),
        mode="reflect",
    )
    standard_deviation = float(smoothed.std())
    if standard_deviation == 0.0:
        raise RuntimeError("Smoothed jitter field unexpectedly has zero variance.")
    normalized = (smoothed - float(smoothed.mean())) / standard_deviation
    return signed_distance + float(amplitude_fraction) * radius * normalized >= 0.0


def _translated_mask(mask: np.ndarray, fraction: float) -> tuple[np.ndarray, int]:
    binary = _as_mask_bool(mask)
    shift_pixels = int(math.floor(float(fraction) * equivalent_radius(binary) + 0.5))
    translated = np.zeros_like(binary)
    if shift_pixels < binary.shape[1]:
        translated[:, shift_pixels:] = binary[:, : binary.shape[1] - shift_pixels]
    return translated, shift_pixels


def _gamma(image: np.ndarray, value: float) -> np.ndarray:
    normalized = _as_gray_uint8(image).astype(np.float64) / 255.0
    return np.rint(255.0 * np.power(normalized, float(value)))


def _contrast_about_median(image: np.ndarray, value: float) -> np.ndarray:
    array = _as_gray_uint8(image).astype(np.float64)
    median = float(np.median(array))
    return np.rint((array - median) * float(value) + median)


def _multiplicative_speckle(
    image: np.ndarray,
    *,
    sigma: float,
    seed: int,
) -> np.ndarray:
    array = _as_gray_uint8(image).astype(np.float64)
    rng = np.random.default_rng(seed)
    epsilon = rng.normal(0.0, float(sigma), size=array.shape)
    return np.rint(array * (1.0 + epsilon))


def _jpeg_roundtrip(image: np.ndarray, quality: int) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(_as_gray_uint8(image), mode="L").save(
        buffer,
        format="JPEG",
        quality=int(quality),
        optimize=False,
        progressive=False,
        subsampling=0,
    )
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return np.asarray(decoded.convert("L"), dtype=np.uint8)


def _letterbox(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    interpolation: str,
    target_size: int = 224,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    image_array = _as_gray_uint8(image)
    mask_binary = _as_mask_bool(mask)
    height, width = image_array.shape
    scale = min(target_size / width, target_size / height)
    resized_width = max(1, min(target_size, round(width * scale)))
    resized_height = max(1, min(target_size, round(height * scale)))
    resampling = {
        "bicubic": Image.Resampling.BICUBIC,
        "bilinear": Image.Resampling.BILINEAR,
    }[interpolation]
    resized_image = Image.fromarray(image_array, mode="L").resize(
        (resized_width, resized_height),
        resampling,
    )
    resized_mask = Image.fromarray(mask_uint8(mask_binary), mode="L").resize(
        (resized_width, resized_height),
        Image.Resampling.NEAREST,
    )
    pad_left = (target_size - resized_width) // 2
    pad_top = (target_size - resized_height) // 2
    image_canvas = Image.new("L", (target_size, target_size), color=0)
    mask_canvas = Image.new("L", (target_size, target_size), color=0)
    image_canvas.paste(resized_image, (pad_left, pad_top))
    mask_canvas.paste(resized_mask, (pad_left, pad_top))
    metadata = {
        "source_width": width,
        "source_height": height,
        "target_size": target_size,
        "resized_width": resized_width,
        "resized_height": resized_height,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "scale": scale,
        "interpolation": interpolation,
    }
    return (
        np.asarray(image_canvas, dtype=np.uint8),
        np.asarray(mask_canvas, dtype=np.uint8) > 0,
        metadata,
    )


def _lesion_centered_crop(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    margin_fraction: float,
    target_size: int = 224,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    image_array = _as_gray_uint8(image)
    mask_binary = _as_mask_bool(mask)
    y_values, x_values = np.where(mask_binary)
    x0, x1 = int(x_values.min()), int(x_values.max())
    y0, y1 = int(y_values.min()), int(y_values.max())
    bbox_width = x1 - x0 + 1
    bbox_height = y1 - y0 + 1
    radius = equivalent_radius(mask_binary)
    side = max(
        1,
        int(math.ceil(max(bbox_width, bbox_height) + 2.0 * margin_fraction * radius)),
    )
    center_x = (x0 + x1) / 2.0
    center_y = (y0 + y1) / 2.0
    left = int(math.floor(center_x - (side - 1) / 2.0))
    top = int(math.floor(center_y - (side - 1) / 2.0))
    crop_image = np.zeros((side, side), dtype=np.uint8)
    crop_mask = np.zeros((side, side), dtype=bool)

    source_x0 = max(0, left)
    source_y0 = max(0, top)
    source_x1 = min(image_array.shape[1], left + side)
    source_y1 = min(image_array.shape[0], top + side)
    target_x0 = source_x0 - left
    target_y0 = source_y0 - top
    target_x1 = target_x0 + (source_x1 - source_x0)
    target_y1 = target_y0 + (source_y1 - source_y0)
    crop_image[target_y0:target_y1, target_x0:target_x1] = image_array[
        source_y0:source_y1, source_x0:source_x1
    ]
    crop_mask[target_y0:target_y1, target_x0:target_x1] = mask_binary[
        source_y0:source_y1, source_x0:source_x1
    ]
    resized_image = np.asarray(
        Image.fromarray(crop_image, mode="L").resize(
            (target_size, target_size),
            Image.Resampling.BICUBIC,
        ),
        dtype=np.uint8,
    )
    resized_mask = (
        np.asarray(
            Image.fromarray(mask_uint8(crop_mask), mode="L").resize(
                (target_size, target_size),
                Image.Resampling.NEAREST,
            ),
            dtype=np.uint8,
        )
        > 0
    )
    metadata = {
        "margin_equivalent_radius_fraction": float(margin_fraction),
        "source_bbox": [x0, y0, bbox_width, bbox_height],
        "crop_left": left,
        "crop_top": top,
        "crop_side": side,
        "target_size": target_size,
        "boundary_rule": "zero_pad_then_resize",
    }
    return resized_image, resized_mask, metadata


def _corner_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    ring_fraction: float,
    size: int,
    cell_size: int,
) -> tuple[np.ndarray, str | None]:
    image_array = _as_gray_uint8(image)
    mask_binary = _as_mask_bool(mask)
    exclusion = _relative_dilation(mask_binary, ring_fraction)
    height, width = image_array.shape
    candidates = [
        ("top_left", 0, 0),
        ("top_right", width - size, 0),
        ("bottom_right", width - size, height - size),
        ("bottom_left", 0, height - size),
    ]
    yy, xx = np.indices((size, size))
    checker = (((yy // cell_size) + (xx // cell_size)) % 2 * 255).astype(np.uint8)
    for name, x0, y0 in candidates:
        if x0 < 0 or y0 < 0:
            continue
        if bool(exclusion[y0 : y0 + size, x0 : x0 + size].any()):
            continue
        output = image_array.copy()
        output[y0 : y0 + size, x0 : x0 + size] = checker
        return output, name
    return image_array.copy(), None


def condition_catalog(perturbation_config: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand the frozen perturbation YAML into canonical condition records."""

    records: list[dict[str, Any]] = []

    def add(
        family: str,
        operation: str,
        condition_id: str,
        level: str,
        parameters: dict[str, Any],
        *,
        replicates: int = 1,
        render_in_phase3: bool = True,
        negative_control: bool = False,
    ) -> None:
        for replicate in range(1, replicates + 1):
            records.append(
                {
                    "family": family,
                    "operation": operation,
                    "condition_id": condition_id,
                    "level": level,
                    "replicate": replicate,
                    "parameters": parameters,
                    "render_in_phase3": render_in_phase3,
                    "negative_control": negative_control,
                }
            )

    mask_config = perturbation_config["mask"]
    for fraction in mask_config["relative_erosion"]["equivalent_radius_fraction"]:
        add(
            "contour",
            "relative_erosion",
            f"relative_erosion_{float(fraction):.2f}_req",
            f"{float(fraction):.2f}_req",
            {"equivalent_radius_fraction": float(fraction)},
        )
    for fraction in mask_config["relative_dilation"]["equivalent_radius_fraction"]:
        add(
            "contour",
            "relative_dilation",
            f"relative_dilation_{float(fraction):.2f}_req",
            f"{float(fraction):.2f}_req",
            {"equivalent_radius_fraction": float(fraction)},
        )
    jitter = mask_config["signed_distance_boundary_jitter"]
    for fraction in jitter["amplitude_fraction"]:
        add(
            "contour",
            "signed_distance_boundary_jitter",
            f"signed_distance_boundary_jitter_{float(fraction):.2f}_req",
            f"{float(fraction):.2f}_req",
            {
                "amplitude_equivalent_radius_fraction": float(fraction),
                "gaussian_smoothing_sigma_equivalent_radius_fraction": float(
                    jitter["gaussian_smoothing_sigma_equivalent_radius_fraction"]
                ),
            },
            replicates=int(jitter["replicates_per_level"]),
        )
    translated = mask_config["translated_mask_negative_control"]
    for fraction in translated["equivalent_radius_fraction"]:
        add(
            "contour_control",
            "translated_mask",
            f"translated_mask_{float(fraction):.2f}_req_control",
            f"{float(fraction):.2f}_req",
            {"equivalent_radius_fraction": float(fraction), "direction": "positive_x"},
            negative_control=True,
        )

    appearance = perturbation_config["appearance"]
    for value in appearance["gamma"]["values"]:
        add(
            "appearance",
            "gamma",
            f"gamma_{float(value):.2f}",
            f"{float(value):.2f}",
            {"gamma": float(value)},
        )
    for value in appearance["contrast_about_median"]["values"]:
        add(
            "appearance",
            "contrast_about_median",
            f"contrast_about_median_{float(value):.2f}",
            f"{float(value):.2f}",
            {"factor": float(value)},
        )
    speckle = appearance["multiplicative_speckle"]
    for sigma in speckle["sigma"]:
        add(
            "appearance",
            "multiplicative_speckle",
            f"multiplicative_speckle_sigma_{float(sigma):.2f}",
            f"sigma_{float(sigma):.2f}",
            {"sigma": float(sigma)},
            replicates=int(speckle["replicates_per_level"]),
        )
    for sigma in appearance["gaussian_blur"]["sigma_pixels"]:
        add(
            "appearance",
            "gaussian_blur",
            f"gaussian_blur_sigma_{float(sigma):.1f}px",
            f"sigma_{float(sigma):.1f}px",
            {"sigma_pixels": float(sigma)},
        )
    for quality in appearance["jpeg"]["quality"]:
        add(
            "compression",
            "jpeg",
            f"jpeg_quality_{int(quality)}",
            f"quality_{int(quality)}",
            {"quality": int(quality)},
        )

    preprocessing = perturbation_config["preprocessing"]
    for interpolation in preprocessing["resize_interpolation"]["alternatives"]:
        add(
            "preprocessing",
            "resize_interpolation",
            f"resize_interpolation_{interpolation}",
            str(interpolation),
            {"interpolation": str(interpolation), "target_size": 224},
        )
    ring = float(preprocessing["background"]["relative_ring_equivalent_radius_fraction"])
    add(
        "context",
        "zero_outside_relative_ring",
        f"zero_outside_lesion_plus_{ring:.2f}_req_ring",
        f"{ring:.2f}_req_ring",
        {"ring_equivalent_radius_fraction": ring},
    )
    crop = preprocessing["lesion_centered_crop"]
    crop_margins = [
        *crop["sensitivity_margin_equivalent_radius_per_side"],
        crop["primary_margin_equivalent_radius_per_side"],
    ]
    for margin in sorted(set(float(value) for value in crop_margins)):
        add(
            "context",
            "lesion_centered_crop",
            f"lesion_centered_crop_margin_{margin:.1f}_req",
            f"margin_{margin:.1f}_req",
            {"margin_equivalent_radius_per_side": margin, "target_size": 224},
        )
    overlay = preprocessing["synthetic_corner_overlay_negative_control"]
    add(
        "context_control",
        "synthetic_corner_overlay",
        "synthetic_corner_overlay_16px_control",
        "16px_checkerboard",
        {
            "ring_equivalent_radius_fraction": ring,
            "size_pixels": int(overlay["size_pixels"]),
            "checker_cell_pixels": int(overlay["checker_cell_pixels"]),
        },
        negative_control=True,
    )

    radiomics = perturbation_config["radiomics_only"]
    for width in radiomics["discretization_bin_width"]["values"]:
        add(
            "radiomics_only",
            "discretization_bin_width",
            f"radiomics_bin_width_{int(width)}",
            f"bin_width_{int(width)}",
            {"bin_width": int(width)},
            render_in_phase3=False,
        )
    for normalization in radiomics["intensity_normalization"]["alternatives"]:
        add(
            "radiomics_only",
            "intensity_normalization",
            f"radiomics_normalization_{normalization}",
            str(normalization),
            {"normalization": str(normalization)},
            render_in_phase3=False,
        )
    return records


def load_condition_catalog(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return condition_catalog(yaml.safe_load(handle))


def apply_condition(
    image: np.ndarray,
    mask: np.ndarray,
    condition: dict[str, Any],
    *,
    image_id: str,
    base_seed: int = 1729,
) -> PerturbationResult:
    """Apply one expanded canonical condition to one image/mask pair."""

    image_array = _as_gray_uint8(image)
    mask_binary = _as_mask_bool(mask)
    operation = str(condition["operation"])
    parameters = dict(condition["parameters"])
    replicate = int(condition["replicate"])
    seed = canonical_uint32_seed(
        base_seed,
        image_id,
        operation,
        condition["level"],
        replicate,
    )

    if operation == "relative_erosion":
        output_mask = _relative_erosion(
            mask_binary,
            parameters["equivalent_radius_fraction"],
        )
        if not bool(output_mask.any()):
            return _invalid_result(
                image_array,
                output_mask,
                "erosion_emptied_mask",
                metadata={"seed_uint32": seed},
            )
        return _valid_result(image_array, output_mask, metadata={"seed_uint32": seed})
    if operation == "relative_dilation":
        output_mask = _relative_dilation(
            mask_binary,
            parameters["equivalent_radius_fraction"],
        )
        return _valid_result(image_array, output_mask, metadata={"seed_uint32": seed})
    if operation == "signed_distance_boundary_jitter":
        output_mask = _signed_distance_jitter(
            mask_binary,
            amplitude_fraction=parameters["amplitude_equivalent_radius_fraction"],
            smoothing_fraction=parameters["gaussian_smoothing_sigma_equivalent_radius_fraction"],
            seed=seed,
        )
        if not bool(output_mask.any()):
            return _invalid_result(
                image_array,
                output_mask,
                "jitter_emptied_mask",
                metadata={"seed_uint32": seed},
            )
        return _valid_result(image_array, output_mask, metadata={"seed_uint32": seed})
    if operation == "translated_mask":
        output_mask, shift_pixels = _translated_mask(
            mask_binary,
            parameters["equivalent_radius_fraction"],
        )
        if not bool(output_mask.any()):
            return _invalid_result(
                image_array,
                output_mask,
                "translation_moved_mask_outside_image",
                metadata={"seed_uint32": seed, "shift_pixels": shift_pixels},
            )
        return _valid_result(
            image_array,
            output_mask,
            metadata={"seed_uint32": seed, "shift_pixels": shift_pixels},
        )
    if operation == "gamma":
        return _valid_result(
            _gamma(image_array, parameters["gamma"]),
            mask_binary,
            metadata={"seed_uint32": seed},
        )
    if operation == "contrast_about_median":
        return _valid_result(
            _contrast_about_median(image_array, parameters["factor"]),
            mask_binary,
            metadata={"seed_uint32": seed},
        )
    if operation == "multiplicative_speckle":
        return _valid_result(
            _multiplicative_speckle(
                image_array,
                sigma=parameters["sigma"],
                seed=seed,
            ),
            mask_binary,
            metadata={"seed_uint32": seed},
        )
    if operation == "gaussian_blur":
        blurred = ndimage.gaussian_filter(
            image_array.astype(np.float64),
            sigma=parameters["sigma_pixels"],
            mode="reflect",
        )
        return _valid_result(
            blurred,
            mask_binary,
            metadata={"seed_uint32": seed},
        )
    if operation == "jpeg":
        return _valid_result(
            _jpeg_roundtrip(image_array, parameters["quality"]),
            mask_binary,
            metadata={"seed_uint32": seed},
        )
    if operation == "resize_interpolation":
        output_image, output_mask, metadata = _letterbox(
            image_array,
            mask_binary,
            interpolation=parameters["interpolation"],
            target_size=parameters["target_size"],
        )
        return _valid_result(
            output_image,
            output_mask,
            metadata={"seed_uint32": seed, **metadata},
        )
    if operation == "zero_outside_relative_ring":
        retained_region = _relative_dilation(
            mask_binary,
            parameters["ring_equivalent_radius_fraction"],
        )
        output_image = np.where(retained_region, image_array, 0)
        return _valid_result(
            output_image,
            mask_binary,
            metadata={"seed_uint32": seed},
        )
    if operation == "lesion_centered_crop":
        output_image, output_mask, metadata = _lesion_centered_crop(
            image_array,
            mask_binary,
            margin_fraction=parameters["margin_equivalent_radius_per_side"],
            target_size=parameters["target_size"],
        )
        return _valid_result(
            output_image,
            output_mask,
            metadata={"seed_uint32": seed, **metadata},
        )
    if operation == "synthetic_corner_overlay":
        output_image, corner = _corner_overlay(
            image_array,
            mask_binary,
            ring_fraction=parameters["ring_equivalent_radius_fraction"],
            size=parameters["size_pixels"],
            cell_size=parameters["checker_cell_pixels"],
        )
        if corner is None:
            return _invalid_result(
                output_image,
                mask_binary,
                "no_corner_outside_roi_plus_ring",
                metadata={"seed_uint32": seed},
            )
        return _valid_result(
            output_image,
            mask_binary,
            metadata={"seed_uint32": seed, "overlay_corner": corner},
        )
    raise ValueError(f"Unsupported renderable perturbation operation: {operation}")
