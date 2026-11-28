"""Extract the complete Phase 5 radiomics stores in the Python 3.9 sidecar."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import math
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor


def process_rss_bytes() -> int:
    if os.name != "nt":
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.WorkingSetSize)


def numeric_features(result: dict[str, object]) -> dict[str, float]:
    values: dict[str, float] = {}
    for key, value in result.items():
        if key.startswith("diagnostics_"):
            continue
        scalar = float(np.asarray(value).squeeze())
        if not math.isfinite(scalar):
            raise ValueError(f"Nonfinite radiomic feature: {key}")
        values[key] = scalar
    return values


def sitk_pair(image: np.ndarray, mask: np.ndarray) -> tuple[sitk.Image, sitk.Image]:
    image_sitk = sitk.GetImageFromArray(np.asarray(image, dtype=np.float32))
    mask_sitk = sitk.GetImageFromArray((np.asarray(mask) > 0).astype(np.uint8))
    image_sitk.SetSpacing((1.0, 1.0))
    mask_sitk.SetSpacing((1.0, 1.0))
    return image_sitk, mask_sitk


def primary_representation_id(condition: dict[str, Any], default: str) -> str:
    operation = str(condition["operation"])
    if operation == "discretization_bin_width":
        return f"radiomics_original_intratumoral_bin{int(condition['parameters']['bin_width'])}"
    if operation == "intensity_normalization":
        return "radiomics_original_intratumoral_bin8_normalized"
    return default


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    sys.path.insert(0, str(root / "src"))

    from bus_feature_reliability.phase5_common import (
        chunk_groups,
        load_condition_instances,
        load_label_blind_manifest,
        load_phase5_config,
        load_source_pair,
        merge_parquet_chunks,
        recipe_and_render_hashes,
        relative,
        render_condition,
        status_row,
        utc_now,
        validate_status_frame,
        write_json,
        write_parquet_chunk,
    )

    logging.getLogger("radiomics").setLevel(logging.ERROR)
    config = load_phase5_config(root)
    manifest = load_label_blind_manifest(root, config)
    conditions = load_condition_instances(root, include_radiomics_only=True)
    runtime = config["runtime"]
    radiomics_config = config["radiomics"]
    seed = int(runtime["deterministic_seed"])

    absolute_shape_names = [
        "MajorAxisLength",
        "MaximumDiameter",
        "MeshSurface",
        "MinorAxisLength",
        "Perimeter",
        "PerimeterSurfaceRatio",
        "PixelSurface",
    ]
    combined_extractor = featureextractor.RadiomicsFeatureExtractor(
        str(root / radiomics_config["primary_config"])
    )
    combined_extractor.enableFeaturesByName(
        shape2D=["Elongation", "Sphericity", *absolute_shape_names]
    )
    bin_extractors = {}
    for width in (4, 8, 16):
        extractor = featureextractor.RadiomicsFeatureExtractor(
            str(root / radiomics_config["primary_config"])
        )
        extractor.settings["binWidth"] = width
        bin_extractors[width] = extractor
    normalization_extractor = featureextractor.RadiomicsFeatureExtractor(
        str(root / radiomics_config["normalization_sensitivity_config"])
    )

    absolute_shape_keys = {f"original_shape2D_{name}" for name in absolute_shape_names}
    primary_feature_names: list[str] | None = None
    shape_feature_names: list[str] | None = None
    primary_chunk_paths: list[Path] = []
    shape_chunk_paths: list[Path] = []
    status_chunk_paths: list[Path] = []
    primary_chunk_records = []
    shape_chunk_records = []
    status_chunk_records = []
    output_root = root / "artifacts" / "features" / "phase5"
    chunk_root = output_root / "chunks" / "radiomics"
    peak_rss = process_rss_bytes()
    successes = invalid = errors = 0
    started = time.perf_counter()

    for chunk_index, chunk in enumerate(
        chunk_groups(manifest, int(runtime["artifact_chunk_images"]))
    ):
        sources = list(chunk.itertuples(index=False))
        pairs = {str(source.image_id): load_source_pair(root, source) for source in sources}
        primary_rows: list[dict[str, Any]] = []
        shape_rows: list[dict[str, Any]] = []
        extraction_rows: list[dict[str, Any]] = []
        for source in sources:
            image, mask = pairs[str(source.image_id)]
            for condition in conditions:
                is_radiomics_only = not bool(condition["render_in_phase3"])
                result = (
                    render_condition(
                        image,
                        mask,
                        {
                            **condition,
                            "operation": "clean_reference",
                            "render_in_phase3": True,
                        },
                        image_id=str(source.image_id),
                        base_seed=seed,
                    )
                    if is_radiomics_only
                    else render_condition(
                        image,
                        mask,
                        condition,
                        image_id=str(source.image_id),
                        base_seed=seed,
                    )
                )
                hashes = recipe_and_render_hashes(
                    source=source,
                    condition=condition,
                    result=result,
                )
                primary_id = primary_representation_id(
                    condition,
                    str(radiomics_config["primary_representation_id"]),
                )
                representation_ids = [primary_id]
                if not is_radiomics_only:
                    representation_ids.append(str(radiomics_config["shape_representation_id"]))
                if not result.valid:
                    for representation_id in representation_ids:
                        extraction_rows.append(
                            status_row(
                                source=source,
                                representation_id=representation_id,
                                condition=condition,
                                hashes=hashes,
                                status="invalid",
                                reason=result.invalid_reason,
                            )
                        )
                        invalid += 1
                    continue
                image_sitk, mask_sitk = sitk_pair(result.image, result.mask)
                try:
                    if is_radiomics_only:
                        operation = str(condition["operation"])
                        if operation == "discretization_bin_width":
                            extractor = bin_extractors[int(condition["parameters"]["bin_width"])]
                        elif operation == "intensity_normalization":
                            extractor = normalization_extractor
                        else:
                            raise ValueError(f"Unknown radiomics-only operation: {operation}")
                        primary_values = numeric_features(extractor.execute(image_sitk, mask_sitk))
                        shape_values = None
                    else:
                        combined = numeric_features(
                            combined_extractor.execute(image_sitk, mask_sitk)
                        )
                        shape_values = {
                            key: value
                            for key, value in combined.items()
                            if key in absolute_shape_keys
                        }
                        primary_values = {
                            key: value
                            for key, value in combined.items()
                            if key not in absolute_shape_keys
                        }
                    observed_primary = sorted(primary_values)
                    if primary_feature_names is None:
                        primary_feature_names = observed_primary
                    elif observed_primary != primary_feature_names:
                        raise RuntimeError("Primary radiomics schema changed during Phase 5.")
                    primary_row = {
                        "schema_version": 1,
                        "extraction_version": "v1",
                        "image_id": str(source.image_id),
                        "case_id": int(source.case_id),
                        "representation_id": primary_id,
                        "condition_id": str(condition["condition_id"]),
                        "condition_instance_id": str(condition["condition_instance_id"]),
                        "replicate": int(condition["replicate"]),
                        "input_image_sha256": str(source.image_file_sha256),
                        "input_mask_sha256": str(source.mask_file_sha256),
                        "rendered_image_sha256": hashes["rendered_image_sha256"],
                        "rendered_mask_sha256": hashes["rendered_mask_sha256"],
                        "recipe_sha256": hashes["recipe_sha256"],
                        **primary_values,
                    }
                    primary_rows.append(primary_row)
                    extraction_rows.append(
                        status_row(
                            source=source,
                            representation_id=primary_id,
                            condition=condition,
                            hashes=hashes,
                            status="success",
                            reason="",
                        )
                    )
                    successes += 1
                    if shape_values is not None:
                        observed_shape = sorted(shape_values)
                        if shape_feature_names is None:
                            shape_feature_names = observed_shape
                        elif observed_shape != shape_feature_names:
                            raise RuntimeError(
                                "Shape-sensitivity radiomics schema changed during Phase 5."
                            )
                        shape_id = str(radiomics_config["shape_representation_id"])
                        shape_rows.append(
                            {
                                "schema_version": 1,
                                "extraction_version": "v1",
                                "image_id": str(source.image_id),
                                "case_id": int(source.case_id),
                                "representation_id": shape_id,
                                "condition_id": str(condition["condition_id"]),
                                "condition_instance_id": str(condition["condition_instance_id"]),
                                "replicate": int(condition["replicate"]),
                                "input_image_sha256": str(source.image_file_sha256),
                                "input_mask_sha256": str(source.mask_file_sha256),
                                "rendered_image_sha256": hashes["rendered_image_sha256"],
                                "rendered_mask_sha256": hashes["rendered_mask_sha256"],
                                "recipe_sha256": hashes["recipe_sha256"],
                                **shape_values,
                            }
                        )
                        extraction_rows.append(
                            status_row(
                                source=source,
                                representation_id=shape_id,
                                condition=condition,
                                hashes=hashes,
                                status="success",
                                reason="",
                            )
                        )
                        successes += 1
                except Exception as exc:
                    reason = f"{type(exc).__name__}:{exc}"
                    for representation_id in representation_ids:
                        extraction_rows.append(
                            status_row(
                                source=source,
                                representation_id=representation_id,
                                condition=condition,
                                hashes=hashes,
                                status="error",
                                reason=reason,
                            )
                        )
                        errors += 1
                peak_rss = max(peak_rss, process_rss_bytes())

        primary_frame = pd.DataFrame.from_records(primary_rows)
        shape_frame = pd.DataFrame.from_records(shape_rows)
        status_frame = pd.DataFrame.from_records(extraction_rows)
        validate_status_frame(status_frame)
        keys = ["image_id", "representation_id", "condition_instance_id"]
        primary_path = chunk_root / "primary" / f"chunk_{chunk_index:04d}.parquet"
        shape_path = chunk_root / "shape" / f"chunk_{chunk_index:04d}.parquet"
        status_path = chunk_root / "status" / f"chunk_{chunk_index:04d}.parquet"
        primary_record = write_parquet_chunk(
            primary_frame,
            primary_path,
            key_columns=keys,
        )
        shape_record = write_parquet_chunk(
            shape_frame,
            shape_path,
            key_columns=keys,
        )
        status_record = write_parquet_chunk(
            status_frame,
            status_path,
            key_columns=keys,
        )
        for record, path in (
            (primary_record, primary_path),
            (shape_record, shape_path),
            (status_record, status_path),
        ):
            record["path"] = relative(path, root)
            record["sidecar"] = relative(
                path.with_suffix(path.suffix + ".sha256"),
                root,
            )
        primary_chunk_paths.append(primary_path)
        shape_chunk_paths.append(shape_path)
        status_chunk_paths.append(status_path)
        primary_chunk_records.append(primary_record)
        shape_chunk_records.append(shape_record)
        status_chunk_records.append(status_record)
        print(
            f"Radiomics Phase 5: {(chunk_index + 1) * len(chunk)}/{len(manifest)} images",
            flush=True,
        )

    if primary_feature_names is None or shape_feature_names is None:
        raise RuntimeError("Phase 5 radiomics produced no feature schema.")
    if len(primary_feature_names) != int(radiomics_config["expected_primary_feature_count"]):
        raise RuntimeError(f"Primary radiomics feature count is {len(primary_feature_names)}.")
    if len(shape_feature_names) != int(
        radiomics_config["expected_shape_sensitivity_feature_count"]
    ):
        raise RuntimeError(f"Shape-sensitivity feature count is {len(shape_feature_names)}.")

    primary_output = output_root / "radiomics_primary_v1.parquet"
    shape_output = output_root / "radiomics_shape_sensitivity_v1.parquet"
    status_output = output_root / "status" / "radiomics_v1.parquet"
    primary_artifact = merge_parquet_chunks(primary_chunk_paths, primary_output)
    shape_artifact = merge_parquet_chunks(shape_chunk_paths, shape_output)
    status_artifact = merge_parquet_chunks(status_chunk_paths, status_output)
    for record, path in (
        (primary_artifact, primary_output),
        (shape_artifact, shape_output),
        (status_artifact, status_output),
    ):
        record["path"] = relative(path, root)
        record["sidecar"] = relative(
            path.with_suffix(path.suffix + ".sha256"),
            root,
        )

    runtime_seconds = time.perf_counter() - started
    report = {
        "schema_version": 1,
        "extraction_version": "v1",
        "generated_at_utc": utc_now(),
        "status": "pass" if errors == 0 else "fail",
        "python": sys.version,
        "images": int(len(manifest)),
        "primary_conditions_per_image": int(radiomics_config["primary_conditions_per_image"]),
        "shape_conditions_per_image": int(radiomics_config["shape_conditions_per_image"]),
        "primary_feature_count": len(primary_feature_names),
        "shape_feature_count": len(shape_feature_names),
        "primary_feature_names": primary_feature_names,
        "shape_feature_names": shape_feature_names,
        "successful_extractions": successes,
        "invalid_extractions": invalid,
        "error_extractions": errors,
        "runtime_seconds": runtime_seconds,
        "peak_process_rss_bytes": peak_rss,
        "combined_extraction_note": (
            "Primary and separately registered absolute shape features were computed "
            "in one PyRadiomics call for renderable conditions, then stored separately."
        ),
        "primary_artifact": primary_artifact,
        "shape_artifact": shape_artifact,
        "status_artifact": status_artifact,
        "primary_chunks": primary_chunk_records,
        "shape_chunks": shape_chunk_records,
        "status_chunks": status_chunk_records,
    }
    report_path = output_root / "reports" / "radiomics_report_v1.json"
    write_json(report, report_path)
    print(
        json.dumps(
            {
                "status": report["status"],
                "images": report["images"],
                "primary_rows": primary_artifact["rows"],
                "shape_rows": shape_artifact["rows"],
                "invalid": invalid,
                "errors": errors,
                "runtime_seconds": runtime_seconds,
            },
            indent=2,
        )
    )
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
