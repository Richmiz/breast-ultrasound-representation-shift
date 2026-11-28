"""Run the Phase 4 label-blind radiomics pilot in the pinned sidecar."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml
from PIL import Image
from radiomics import featureextractor


def process_rss_bytes() -> int:
    """Return the current working set without adding a sidecar dependency."""

    if os.name != "nt":
        import resource

        maximum = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return maximum * 1024

    import ctypes
    from ctypes import wintypes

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
    succeeded = psapi.GetProcessMemoryInfo(
        handle,
        ctypes.byref(counters),
        counters.cb,
    )
    if not succeeded:
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.WorkingSetSize)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def numeric_features(result: dict[str, object]) -> dict[str, float]:
    values: dict[str, float] = {}
    for key, value in result.items():
        if key.startswith("diagnostics_"):
            continue
        try:
            scalar = float(np.asarray(value).squeeze())
        except (TypeError, ValueError):
            continue
        if math.isfinite(scalar):
            values[key] = scalar
    return values


def load_pair(root: Path, row: object) -> tuple[sitk.Image, sitk.Image]:
    image_path = root / str(row.image_relative_path)
    mask_path = root / str(row.mask_relative_path)
    with Image.open(image_path) as image_handle:
        image_array = np.asarray(image_handle.convert("L"), dtype=np.float32)
    with Image.open(mask_path) as mask_handle:
        mask_array = (np.asarray(mask_handle.convert("L")) > 0).astype(np.uint8)
    if image_array.shape != mask_array.shape:
        raise RuntimeError(f"Image-mask shape mismatch for {row.image_id}.")
    if not bool(mask_array.any()) or not set(np.unique(mask_array)).issubset({0, 1}):
        raise RuntimeError(f"Invalid binary mask for {row.image_id}.")
    image = sitk.GetImageFromArray(image_array)
    mask = sitk.GetImageFromArray(mask_array)
    image.SetSpacing((1.0, 1.0))
    mask.SetSpacing((1.0, 1.0))
    return image, mask


def verify_existing(report_path: Path, output_path: Path) -> dict[str, object]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["status"] != "pass":
        raise RuntimeError("Existing radiomics pilot report is not passing.")
    if sha256_file(output_path) != report["artifact"]["sha256"]:
        raise RuntimeError("Existing radiomics pilot artifact checksum changed.")
    return {
        "status": "verified_existing_radiomics_pilot",
        "artifact": report["artifact"],
        "feature_count": report["feature_count"],
        "image_count": report["image_count"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    root = args.project_root.resolve()
    config = yaml.safe_load((root / "configs" / "phase4_pilot.yaml").read_text(encoding="utf-8"))
    output_dir = root / "artifacts" / "pilot" / "phase4" / "radiomics"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "radiomics_pilot_v1.parquet"
    report_path = output_dir / "radiomics_pilot_report_v1.json"
    if output_path.exists() and report_path.exists() and not args.rebuild:
        print(json.dumps(verify_existing(report_path, output_path), indent=2))
        return 0

    sample_path = root / config["protocol"]["sample_manifest"]
    sample = pd.read_csv(sample_path)
    prohibited = {"metadata_pathology", "metadata_histology", "metadata_birads"}
    if prohibited.intersection(sample.columns):
        raise RuntimeError("Diagnostic labels entered the radiomics pilot sample.")
    expected_images = int(config["protocol"]["expected_sample_images"])
    if len(sample) != expected_images or not sample["image_id"].is_unique:
        raise RuntimeError("Radiomics pilot sample does not match the Phase 3 gate.")

    extractor_path = root / config["radiomics"]["extractor_config"]
    extractor = featureextractor.RadiomicsFeatureExtractor(str(extractor_path))
    repeat_count = int(config["radiomics"]["repeat_check_images"])
    repeat_ids = set(
        sample.sort_values(["device_family", "image_id"], kind="mergesort")
        .groupby("device_family", sort=True)
        .head(max(1, repeat_count // sample["device_family"].nunique()))["image_id"]
        .head(repeat_count)
    )
    initial_rss = process_rss_bytes()
    peak_rss = initial_rss
    rows: list[dict[str, object]] = []
    feature_names: list[str] | None = None
    repeat_differences: list[float] = []
    started = time.perf_counter()
    for index, source in enumerate(sample.itertuples(index=False), start=1):
        image, mask = load_pair(root, source)
        features = numeric_features(extractor.execute(image, mask))
        names = sorted(features)
        if feature_names is None:
            feature_names = names
        elif names != feature_names:
            raise RuntimeError(f"Radiomics schema changed at {source.image_id}.")
        if str(source.image_id) in repeat_ids:
            repeated = numeric_features(extractor.execute(image, mask))
            if sorted(repeated) != feature_names:
                raise RuntimeError(f"Repeated schema changed at {source.image_id}.")
            repeat_differences.append(
                max(abs(features[name] - repeated[name]) for name in feature_names)
            )
        row: dict[str, object] = {
            "schema_version": 1,
            "pilot_version": "v1",
            "image_id": str(source.image_id),
            "case_id": int(source.case_id),
            "condition_id": "clean_reference",
            "input_image_sha256": str(source.image_file_sha256),
            "input_mask_sha256": str(source.mask_file_sha256),
        }
        row.update(features)
        rows.append(row)
        peak_rss = max(peak_rss, process_rss_bytes())
        if index % 25 == 0:
            print(f"Radiomics pilot: {index}/{expected_images}", flush=True)
    runtime_seconds = time.perf_counter() - started

    if feature_names is None:
        raise RuntimeError("Radiomics pilot produced no features.")
    expected_features = int(config["radiomics"]["expected_feature_count"])
    if len(feature_names) != expected_features:
        raise RuntimeError(
            f"Expected {expected_features} radiomic features, observed {len(feature_names)}."
        )
    tolerance = float(config["radiomics"]["repeat_tolerance"])
    max_repeat_difference = max(repeat_differences, default=math.inf)
    if max_repeat_difference > tolerance:
        raise RuntimeError(f"Radiomics repeatability exceeded tolerance: {max_repeat_difference}.")

    frame = pd.DataFrame.from_records(rows)
    temporary = output_path.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, output_path)
    artifact_hash = sha256_file(output_path)
    projected_units = int(config["full_run_estimation"]["radiomics_extractions"])
    images_per_second = len(frame) / runtime_seconds
    projected_seconds = projected_units / images_per_second

    import radiomics

    report = {
        "schema_version": 1,
        "pilot_version": "v1",
        "status": "pass",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "pyradiomics": radiomics.__version__,
        "sample_manifest": config["protocol"]["sample_manifest"],
        "sample_manifest_sha256": sha256_file(sample_path),
        "extractor_config": config["radiomics"]["extractor_config"],
        "extractor_config_sha256": sha256_file(extractor_path),
        "image_count": int(len(frame)),
        "feature_count": int(len(feature_names)),
        "feature_names": feature_names,
        "repeat_check_image_ids": sorted(repeat_ids),
        "max_repeat_difference": max_repeat_difference,
        "repeat_tolerance": tolerance,
        "spacing_semantics": config["radiomics"]["spatial_semantics"],
        "grayscale_dtype": "float32_from_uint8_without_normalization",
        "mask_dtype": "uint8_binary_0_1",
        "runtime_seconds": runtime_seconds,
        "images_per_second": images_per_second,
        "initial_rss_bytes": initial_rss,
        "peak_rss_bytes": peak_rss,
        "projected_full_extractions": projected_units,
        "projected_full_runtime_seconds": projected_seconds,
        "artifact": {
            "path": output_path.relative_to(root).as_posix(),
            "bytes": int(output_path.stat().st_size),
            "sha256": artifact_hash,
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
        },
    }
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "pass",
                "artifact": report["artifact"],
                "feature_count": report["feature_count"],
                "max_repeat_difference": max_repeat_difference,
                "runtime_seconds": runtime_seconds,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
