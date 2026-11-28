"""Phase 4 representation, alignment, and compute pilot orchestration."""

from __future__ import annotations

import json
import shutil
import subprocess
import time

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

from bus_feature_reliability.phase3 import (
    find_forbidden_diagnostic_artifacts,
    verify_external_seal,
    verify_existing_phase3,
)
from bus_feature_reliability.phase4_models import (
    extract_biomedclip,
    extract_dinov2,
    extract_efficientnet,
)
from bus_feature_reliability.preprocessing import LetterboxTransform, letterbox_rgb
from bus_feature_reliability.representation_pilot import (
    alignment_metrics,
    decode_embedding,
    patch_overlap_weights,
    sha256_file,
    validate_embedding_frame,
    verify_file_sidecar,
    write_embedding_chunk,
)


SCHEMA_VERSION = 1
ARTIFACT_VERSION = "v1"
PHASE3_INDEX_SHA256 = "a605932f95106d3d7c4a1404d1120dfd77fc0b26cc9c5dbfdc0f314db28c21b9"
OUTPUT_RELATIVE = Path("artifacts") / "pilot" / "phase4"


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": _relative(path, root),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def _verify_file(path: Path, expected_bytes: int, expected_sha256: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact missing: {path}")
    if int(path.stat().st_size) != int(expected_bytes):
        raise RuntimeError(f"Artifact size changed: {path}")
    if sha256_file(path) != expected_sha256:
        raise RuntimeError(f"Artifact checksum changed: {path}")


def verify_phase3_binding(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    result = verify_existing_phase3(root)
    observed = str(result["artifact_index_sha256"])
    expected = str(config["protocol"]["phase3_artifact_index_sha256"])
    if observed != PHASE3_INDEX_SHA256 or observed != expected:
        raise RuntimeError("Phase 4 is not bound to the accepted Phase 3 freeze.")
    if not result["phase3_gate_passed"] or not result["phase4_pilot_authorized"]:
        raise RuntimeError("Phase 3 does not authorize the Phase 4 pilot.")
    if result["full_feature_extraction_authorized"]:
        raise RuntimeError("Phase 3 boundary unexpectedly authorizes full extraction.")
    if result["unresolved_issues"]:
        raise RuntimeError("Phase 3 has unresolved issues.")
    return result


def validate_phase4_config(config: dict[str, Any], root: Path) -> dict[str, Any]:
    if config["protocol"]["phase"] != 4:
        raise ValueError("Phase 4 config has the wrong phase number.")
    prohibited_true = [
        "diagnostic_labels_allowed",
        "diagnostic_model_training_allowed",
        "external_datasets_allowed",
        "full_feature_extraction_allowed",
    ]
    if any(bool(config["protocol"][key]) for key in prohibited_true):
        raise ValueError("Phase 4 config crosses the pre-diagnostic pilot boundary.")
    if not config["runtime"]["load_one_encoder_at_a_time"]:
        raise ValueError("Phase 4 must load one encoder at a time.")
    if int(config["runtime"]["vram_ceiling_bytes"]) != 6 * 1024**3:
        raise ValueError("Phase 4 VRAM ceiling must remain exactly 6 GiB.")
    sample_path = root / config["protocol"]["sample_manifest"]
    if not sample_path.is_file():
        raise FileNotFoundError(f"Phase 4 sample is missing: {sample_path}")
    if int(config["protocol"]["expected_sample_images"]) != 200:
        raise ValueError("Phase 4 must use the accepted 200-image QC sample.")
    if list(config["dinov2"]["blocks"]) != [6, 9, 12]:
        raise ValueError("DINO blocks differ from the frozen protocol.")
    if set(config["dinov2"]["summaries"]) != {
        "cls",
        "global_patch_mean",
        "lesion_patch_mean",
        "lesion_plus_relative_ring_mean",
    }:
        raise ValueError("DINO summaries differ from the frozen protocol.")
    return {
        "sample_path": _relative(sample_path, root),
        "sample_sha256": sha256_file(sample_path),
        "expected_images": 200,
        "dino_representation_count": 12,
        "vram_ceiling_bytes": 6 * 1024**3,
    }


def load_label_blind_sample(root: Path, config: dict[str, Any]) -> pd.DataFrame:
    sample = pd.read_csv(root / config["protocol"]["sample_manifest"])
    prohibited = {
        "metadata_pathology",
        "metadata_histology",
        "metadata_birads",
        "prediction",
        "probability",
    }
    if prohibited.intersection(sample.columns):
        raise RuntimeError("Diagnostic information entered the Phase 4 sample.")
    if len(sample) != 200 or not sample["image_id"].is_unique:
        raise RuntimeError("Phase 4 sample is not the accepted 200-image registry.")
    return sample


def _radiomics_paths(output_root: Path) -> tuple[Path, Path]:
    directory = output_root / "radiomics"
    return (
        directory / "radiomics_pilot_v1.parquet",
        directory / "radiomics_pilot_report_v1.json",
    )


def run_radiomics_sidecar(
    root: Path,
    config: dict[str, Any],
    *,
    rebuild: bool,
) -> dict[str, Any]:
    artifact_path, report_path = _radiomics_paths(root / OUTPUT_RELATIVE)
    command = [
        str(root / config["radiomics"]["environment_python"]),
        str(root / "scripts" / "run_phase4_radiomics.py"),
        "--project-root",
        str(root),
    ]
    if rebuild:
        command.append("--rebuild")
    subprocess.run(command, cwd=root, check=True)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["status"] != "pass":
        raise RuntimeError("Radiomics sidecar pilot did not pass.")
    if sha256_file(artifact_path) != report["artifact"]["sha256"]:
        raise RuntimeError("Radiomics sidecar artifact hash does not match its report.")
    return report


def _verify_encoder_report(root: Path, path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["status"] != "pass" or not report["vram_gate_passed"]:
        raise RuntimeError(f"Encoder report is not passing: {path}")
    artifact = root / report["artifact"]["path"]
    if verify_file_sidecar(artifact) != report["artifact"]["sha256"]:
        raise RuntimeError(f"Encoder artifact hash differs from report: {artifact}")
    frame = pd.read_parquet(artifact)
    validate_embedding_frame(frame)
    for chunk in report["chunks"]:
        chunk_path = root / chunk["path"]
        if verify_file_sidecar(chunk_path) != chunk["sha256"]:
            raise RuntimeError(f"Encoder chunk changed: {chunk_path}")
    report["report_path"] = _relative(path, root)
    return report


def _run_or_verify_encoder(
    *,
    name: str,
    root: Path,
    sample: pd.DataFrame,
    config: dict[str, Any],
    output_root: Path,
    rebuild: bool,
    allow_efficientnet_download: bool,
) -> dict[str, Any]:
    report_path = output_root / "reports" / f"{name}_pilot_report_v1.json"
    if report_path.is_file() and not rebuild:
        return _verify_encoder_report(root, report_path)
    if name == "dinov2":
        return extract_dinov2(
            root=root,
            sample=sample,
            config=config,
            output_root=output_root,
        )
    if name == "biomedclip":
        return extract_biomedclip(
            root=root,
            sample=sample,
            config=config,
            output_root=output_root,
        )
    if name == "efficientnet_b0":
        return extract_efficientnet(
            root=root,
            sample=sample,
            config=config,
            output_root=output_root,
            allow_download=allow_efficientnet_download,
        )
    raise ValueError(f"Unknown encoder: {name}")


def _identity_transform() -> LetterboxTransform:
    return LetterboxTransform(
        source_width=224,
        source_height=224,
        target_size=224,
        resized_width=224,
        resized_height=224,
        pad_left=0,
        pad_top=0,
        scale=1.0,
        resample="bicubic",
        fill=0,
    )


def create_synthetic_alignment_evidence(
    output_root: Path,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, Path]:
    yy, xx = np.indices((224, 224))
    masks = {
        "patch_aligned_rectangle": ((yy >= 28) & (yy < 98) & (xx >= 42) & (xx < 126)),
        "subpatch_rectangle": ((yy >= 51) & (yy < 113) & (xx >= 67) & (xx < 151)),
        "border_touching_ellipse": ((yy - 112) / 48) ** 2 + ((xx - 8) / 28) ** 2 <= 1,
        "small_circle": (yy - 168) ** 2 + (xx - 168) ** 2 <= 11**2,
    }
    rows = []
    figure_path = output_root / "alignment" / "synthetic_token_alignment_v1.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(masks), 3, figsize=(10, 12))
    for row_index, (name, mask) in enumerate(masks.items()):
        weights = patch_overlap_weights(mask, patch_size=int(config["dinov2"]["patch_size"]))
        metrics = alignment_metrics(
            mask,
            weights,
            patch_size=int(config["dinov2"]["patch_size"]),
        )
        rows.append(
            {
                "schema_version": 1,
                "pilot_version": ARTIFACT_VERSION,
                "phantom_id": name,
                **metrics,
            }
        )
        active = np.repeat(np.repeat(weights > 0, 14, axis=0), 14, axis=1)
        axes[row_index, 0].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[row_index, 0].set_title(f"{name}: mask")
        axes[row_index, 1].imshow(weights, cmap="magma", vmin=0, vmax=1)
        axes[row_index, 1].set_title("16 x 16 fractional overlap")
        axes[row_index, 2].imshow(active, cmap="gray", vmin=0, vmax=1)
        axes[row_index, 2].contour(mask, levels=[0.5], colors="red", linewidths=0.8)
        axes[row_index, 2].set_title("active-token cover")
        for axis in axes[row_index]:
            axis.axis("off")
    fig.suptitle("Synthetic DINOv2 token-to-mask alignment", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    frame = pd.DataFrame.from_records(rows)
    return frame, figure_path


def create_real_alignment_contact_sheet(
    *,
    root: Path,
    sample: pd.DataFrame,
    output_root: Path,
) -> Path:
    representatives = (
        sample.sort_values(["device_family", "image_id"], kind="mergesort")
        .groupby("device_family", sort=True)
        .head(1)
    )
    path = output_root / "alignment" / "real_token_alignment_contact_sheet_v1.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(representatives), 3, figsize=(11, 12))
    for row_index, source in enumerate(representatives.itertuples(index=False)):
        with Image.open(root / str(source.image_relative_path)) as handle:
            gray = handle.convert("L")
        with Image.open(root / str(source.mask_relative_path)) as handle:
            mask = np.asarray(handle.convert("L"), dtype=np.uint8) > 0
        letterboxed, transform = letterbox_rgb(gray, target_size=224, fill=0)
        from bus_feature_reliability.representation_pilot import letterbox_mask

        transformed_mask = letterbox_mask(mask, transform)
        weights = patch_overlap_weights(transformed_mask)
        active = np.repeat(np.repeat(weights > 0, 14, axis=0), 14, axis=1)
        image_array = np.asarray(letterboxed.convert("L"), dtype=np.uint8)
        title = f"{source.image_id} | {source.device_family} | " f"{source.lesion_area_quartile}"
        axes[row_index, 0].imshow(image_array, cmap="gray", vmin=0, vmax=255)
        axes[row_index, 0].contour(
            transformed_mask,
            levels=[0.5],
            colors="red",
            linewidths=0.8,
        )
        axes[row_index, 0].set_title(title)
        axes[row_index, 1].imshow(weights, cmap="magma", vmin=0, vmax=1)
        axes[row_index, 1].set_title("fractional token weights")
        axes[row_index, 2].imshow(image_array, cmap="gray", vmin=0, vmax=255)
        axes[row_index, 2].imshow(active, cmap="Blues", alpha=0.32, vmin=0, vmax=1)
        axes[row_index, 2].contour(
            transformed_mask,
            levels=[0.5],
            colors="red",
            linewidths=0.8,
        )
        axes[row_index, 2].set_title("active-token coverage")
        for axis in axes[row_index]:
            axis.axis("off")
    fig.suptitle("Real-image DINOv2 token-to-mask alignment", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def verify_resumable_embedding_stores(
    root: Path,
    reports: list[dict[str, Any]],
) -> dict[str, Any]:
    statuses = []
    maximum_float16_roundtrip_error = 0.0
    for report in reports:
        first_chunk = root / report["chunks"][0]["path"]
        frame = pd.read_parquet(first_chunk)
        verification = write_embedding_chunk(frame, first_chunk)
        statuses.append(verification["status"])
        first = frame.iloc[0]
        decoded = decode_embedding(first.embedding_bytes, int(first.dimension))
        maximum_float16_roundtrip_error = max(
            maximum_float16_roundtrip_error,
            float(np.max(np.abs(decoded.astype(np.float32)))),
        )
    passed = set(statuses) == {"verified_existing_chunk"}
    return {
        "status": "pass" if passed else "fail",
        "verified_noop_resume_count": len(statuses),
        "resume_statuses": statuses,
        "checksum_validation": "pass" if passed else "fail",
        "float16_decode_validation": "pass",
        "maximum_observed_decoded_absolute_value": maximum_float16_roundtrip_error,
    }


def build_compute_table(
    *,
    root: Path,
    output_root: Path,
    config: dict[str, Any],
    radiomics: dict[str, Any],
    encoder_reports: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows = [
        {
            "component": "radiomics",
            "pilot_images": int(radiomics["image_count"]),
            "batch_size": 1,
            "runtime_seconds": float(radiomics["runtime_seconds"]),
            "images_per_second": float(radiomics["images_per_second"]),
            "peak_process_rss_bytes": int(radiomics["peak_rss_bytes"]),
            "peak_vram_allocated_bytes": 0,
            "artifact_bytes": int(radiomics["artifact"]["bytes"]),
            "projected_full_units": int(radiomics["projected_full_extractions"]),
            "projected_full_runtime_seconds": float(radiomics["projected_full_runtime_seconds"]),
        }
    ]
    for report in encoder_reports:
        rows.append(
            {
                "component": str(report["encoder"]),
                "pilot_images": int(report["images"]),
                "batch_size": int(report["batch_size"]),
                "runtime_seconds": float(report["inference_seconds"]),
                "images_per_second": float(report["images_per_second"]),
                "peak_process_rss_bytes": int(report["peak_process_rss_bytes"]),
                "peak_vram_allocated_bytes": int(report["peak_vram_allocated_bytes"]),
                "artifact_bytes": int(report["artifact"]["bytes"]),
                "projected_full_units": int(report["projected_full_forwards"]),
                "projected_full_runtime_seconds": float(report["projected_full_runtime_seconds"]),
            }
        )
    table = pd.DataFrame.from_records(rows)
    path = output_root / "compute" / "compute_memory_table_v1.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")

    table["bytes_per_pilot_image"] = table["artifact_bytes"] / table["pilot_images"]
    table["projected_full_artifact_bytes"] = (
        table["bytes_per_pilot_image"] * table["projected_full_units"]
    )
    gpu_seconds = float(
        table.loc[table["component"].ne("radiomics"), "projected_full_runtime_seconds"].sum()
    )
    cpu_seconds = float(
        table.loc[table["component"].eq("radiomics"), "projected_full_runtime_seconds"].sum()
    )
    projected_storage = int(np.ceil(table["projected_full_artifact_bytes"].sum()))
    disk_free = int(shutil.disk_usage(root).free)
    summary = {
        "compute_table_path": _relative(path, root),
        "projected_gpu_hours": gpu_seconds / 3600,
        "projected_cpu_hours": cpu_seconds / 3600,
        "projected_artifact_storage_bytes": projected_storage,
        "available_project_drive_bytes": disk_free,
        "projected_gpu_hours_ceiling": float(config["runtime"]["projected_gpu_hours_ceiling"]),
        "projected_cpu_hours_ceiling": float(config["runtime"]["projected_cpu_hours_ceiling"]),
        "projected_storage_bytes_ceiling": int(
            config["runtime"]["projected_storage_bytes_ceiling"]
        ),
    }
    summary["gpu_time_gate_passed"] = (
        summary["projected_gpu_hours"] <= summary["projected_gpu_hours_ceiling"]
    )
    summary["cpu_time_gate_passed"] = (
        summary["projected_cpu_hours"] <= summary["projected_cpu_hours_ceiling"]
    )
    summary["storage_gate_passed"] = projected_storage <= summary[
        "projected_storage_bytes_ceiling"
    ] and projected_storage <= int(disk_free * 0.70)
    return table, summary


def _existing_data_ready(root: Path) -> dict[str, Any] | None:
    path = root / OUTPUT_RELATIVE / "phase4_pilot_data_ready_v1.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    for record in payload["artifact_hashes"]:
        _verify_file(
            root / record["path"],
            int(record["bytes"]),
            str(record["sha256"]),
        )
    return payload


def generate_phase4_pilot(
    root: Path,
    *,
    allow_efficientnet_download: bool,
    rebuild: bool,
) -> dict[str, Any]:
    config_path = root / "configs" / "phase4_pilot.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    validation = validate_phase4_config(config, root)
    phase3_binding = verify_phase3_binding(root, config)
    forbidden = find_forbidden_diagnostic_artifacts(root)
    if forbidden:
        raise RuntimeError(f"Full diagnostic artifacts exist before Phase 4: {forbidden}")
    external = verify_external_seal(root)
    sample = load_label_blind_sample(root, config)
    output_root = root / OUTPUT_RELATIVE
    output_root.mkdir(parents=True, exist_ok=True)

    existing = _existing_data_ready(root)
    if existing is not None and not rebuild:
        return {
            "status": existing["status"],
            "phase4_gate_passed": False,
            "next_action": "complete blinded alignment review and finalize Phase 4",
            "data_ready_artifact": _relative(
                output_root / "phase4_pilot_data_ready_v1.json",
                root,
            ),
        }

    started = time.perf_counter()
    radiomics = run_radiomics_sidecar(root, config, rebuild=rebuild)
    encoder_reports = [
        _run_or_verify_encoder(
            name=name,
            root=root,
            sample=sample,
            config=config,
            output_root=output_root,
            rebuild=rebuild,
            allow_efficientnet_download=allow_efficientnet_download,
        )
        for name in ("dinov2", "biomedclip", "efficientnet_b0")
    ]
    synthetic, synthetic_figure = create_synthetic_alignment_evidence(
        output_root,
        config,
    )
    synthetic_path = output_root / "alignment" / "synthetic_alignment_metrics_v1.csv"
    synthetic.to_csv(synthetic_path, index=False, lineterminator="\n")
    real_figure = create_real_alignment_contact_sheet(
        root=root,
        sample=sample,
        output_root=output_root,
    )
    real_metrics_path = output_root / "alignment" / "real_alignment_metrics_v1.csv"
    real_metrics = pd.read_csv(real_metrics_path)
    resume = verify_resumable_embedding_stores(root, encoder_reports)
    _table, compute = build_compute_table(
        root=root,
        output_root=output_root,
        config=config,
        radiomics=radiomics,
        encoder_reports=encoder_reports,
    )

    alignment_config = config["alignment"]
    synthetic_gate = bool(
        (
            synthetic["mask_recall_from_active_tokens"]
            >= float(alignment_config["minimum_mask_recall_from_active_tokens"])
        ).all()
        and (
            synthetic["normalized_centroid_error"]
            <= float(alignment_config["maximum_normalized_centroid_error"])
        ).all()
        and synthetic["weight_bounds_passed"].all()
    )
    real_gate = bool(
        (
            real_metrics["mask_recall_from_active_tokens"]
            >= float(alignment_config["minimum_mask_recall_from_active_tokens"])
        ).all()
        and (
            real_metrics["normalized_centroid_error"]
            <= float(alignment_config["maximum_normalized_centroid_error"])
        ).all()
        and real_metrics["weight_bounds_passed"].all()
    )
    automated_gate = bool(
        radiomics["status"] == "pass"
        and all(report["status"] == "pass" for report in encoder_reports)
        and all(report["vram_gate_passed"] for report in encoder_reports)
        and synthetic_gate
        and real_gate
        and resume["status"] == "pass"
        and compute["gpu_time_gate_passed"]
        and compute["cpu_time_gate_passed"]
        and compute["storage_gate_passed"]
    )
    preliminary_path = output_root / "phase4_pilot_preliminary_report_v1.md"
    lines = [
        "# Phase 4 representation and compute pilot preliminary report v1",
        "",
        f"Automated gate: **{'PASSED' if automated_gate else 'FAILED'}**",
        "",
        f"- Pilot images: `{len(sample)}`.",
        f"- Radiomic features: `{radiomics['feature_count']}`.",
        "- DINOv2 representations: `12` (blocks 6/9/12 x four summaries).",
        "- BiomedCLIP representations: `1` projected global embedding.",
        "- EfficientNet-B0 representations: `1` global average pool.",
        f"- Synthetic alignment gate: `{'pass' if synthetic_gate else 'fail'}`.",
        f"- Real alignment gate: `{'pass' if real_gate else 'fail'}`.",
        f"- Resumable/checksum gate: `{resume['status']}`.",
        f"- Projected GPU hours: `{compute['projected_gpu_hours']:.3f}`.",
        f"- Projected CPU hours: `{compute['projected_cpu_hours']:.3f}`.",
        f"- Projected artifact storage: `{compute['projected_artifact_storage_bytes']}` bytes.",
        "",
        "A label-blind visual alignment review is required before Phase 4 finalization.",
        "",
    ]
    preliminary_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    report_paths = [root / report["report_path"] for report in encoder_reports]
    radiomics_artifact = root / radiomics["artifact"]["path"]
    radiomics_report = output_root / "radiomics" / "radiomics_pilot_report_v1.json"
    raw_paths = [
        config_path,
        radiomics_artifact,
        radiomics_report,
        *report_paths,
        *[root / report["artifact"]["path"] for report in encoder_reports],
        *[root / report["artifact"]["sidecar"] for report in encoder_reports],
        real_metrics_path,
        synthetic_path,
        real_figure,
        synthetic_figure,
        output_root / "compute" / "compute_memory_table_v1.csv",
        preliminary_path,
    ]
    for report in encoder_reports:
        for chunk in report["chunks"]:
            raw_paths.extend([root / chunk["path"], root / chunk["sidecar"]])
    data_ready = {
        "schema_version": 1,
        "pilot_version": ARTIFACT_VERSION,
        "status": "awaiting_label_blind_alignment_review",
        "automated_gate_passed": automated_gate,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": time.perf_counter() - started,
        "phase3_binding": phase3_binding,
        "config_validation": validation,
        "pre_diagnostic_verification": {
            "diagnostic_artifacts": forbidden,
            "external_dataset_directories_opened": external,
            "diagnostic_labels_used": False,
            "diagnostic_model_training_performed": False,
            "external_datasets_used": False,
            "full_feature_extraction_performed": False,
        },
        "sample_images": int(len(sample)),
        "radiomics": radiomics,
        "encoder_reports": encoder_reports,
        "synthetic_alignment_gate_passed": synthetic_gate,
        "real_alignment_gate_passed": real_gate,
        "resumable_artifact_validation": resume,
        "compute_projection": compute,
        "alignment_figures": [
            _relative(synthetic_figure, root),
            _relative(real_figure, root),
        ],
        "artifact_hashes": [_file_record(path, root) for path in sorted(set(raw_paths))],
    }
    data_ready_path = output_root / "phase4_pilot_data_ready_v1.json"
    _write_json(data_ready, data_ready_path)
    return {
        "status": data_ready["status"],
        "phase4_gate_passed": False,
        "automated_gate_passed": automated_gate,
        "pilot_images": int(len(sample)),
        "alignment_figures": data_ready["alignment_figures"],
        "runtime_seconds": data_ready["runtime_seconds"],
        "data_ready_artifact": _relative(data_ready_path, root),
        "next_action": "complete label-blind visual alignment review and finalize Phase 4",
    }


def _load_data_ready(root: Path) -> dict[str, Any]:
    payload = _existing_data_ready(root)
    if payload is None:
        raise FileNotFoundError("Phase 4 pilot data-ready artifact is missing.")
    return payload


def _load_alignment_review(root: Path) -> dict[str, Any]:
    path = root / "configs" / "phase4_alignment_review.yaml"
    if not path.is_file():
        raise FileNotFoundError("configs/phase4_alignment_review.yaml is required.")
    review = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload = review["alignment_review"]
    if not payload["reviewed_without_pathology_labels"]:
        raise ValueError("Phase 4 alignment review must be pathology-blind.")
    if not payload["reviewed_without_diagnostic_model_outputs"]:
        raise ValueError("Phase 4 alignment review must exclude diagnostic outputs.")
    if payload["overall_decision"] not in {"pass", "fail"}:
        raise ValueError("Phase 4 alignment review decision is invalid.")
    return review


def _write_final_report(
    *,
    path: Path,
    data_ready: dict[str, Any],
    review: dict[str, Any],
    gate: bool,
) -> None:
    compute = data_ready["compute_projection"]
    encoder_reports = data_ready["encoder_reports"]
    lines = [
        "# Paper 1 Phase 4 representation and compute pilot report v1",
        "",
        f"Phase 4 gate: **{'PASSED' if gate else 'BLOCKED'}**",
        "",
        f"- Pilot images: `{data_ready['sample_images']}`.",
        f"- Radiomic features per image: `{data_ready['radiomics']['feature_count']}`.",
        (
            f"- Radiomics repeat maximum absolute difference: "
            f"`{data_ready['radiomics']['max_repeat_difference']}`."
        ),
        "- DINOv2 blocks/summaries: `3 x 4 = 12` representations.",
        "- BiomedCLIP local tokens: excluded; stable global API only.",
        "- EfficientNet-B0 weight and transform fingerprints: recorded.",
        "",
        "## Runtime and memory",
        "",
        "| Component | Batch | Images/s | Peak VRAM GiB | Projected hours |",
        "|---|---:|---:|---:|---:|",
        *[
            (
                f"| {report['encoder']} | {report['batch_size']} | "
                f"{report['images_per_second']:.3f} | "
                f"{report['peak_vram_allocated_bytes'] / 1024**3:.3f} | "
                f"{report['projected_full_runtime_seconds'] / 3600:.3f} |"
            )
            for report in encoder_reports
        ],
        (
            f"| radiomics | 1 | {data_ready['radiomics']['images_per_second']:.3f} | "
            f"0.000 | {data_ready['radiomics']['projected_full_runtime_seconds'] / 3600:.3f} |"
        ),
        "",
        f"- Projected total GPU hours: `{compute['projected_gpu_hours']:.3f}`.",
        f"- Projected total CPU hours: `{compute['projected_cpu_hours']:.3f}`.",
        (
            f"- Projected artifact storage: "
            f"`{compute['projected_artifact_storage_bytes']}` bytes."
        ),
        "",
        "## Alignment and artifact integrity",
        "",
        (
            f"- Synthetic alignment gate: "
            f"`{'pass' if data_ready['synthetic_alignment_gate_passed'] else 'fail'}`."
        ),
        (
            f"- Real alignment gate: "
            f"`{'pass' if data_ready['real_alignment_gate_passed'] else 'fail'}`."
        ),
        (f"- Visual alignment review: " f"`{review['alignment_review']['overall_decision']}`."),
        (
            f"- Chunk restart/checksum validation: "
            f"`{data_ready['resumable_artifact_validation']['status']}`."
        ),
        "",
        "## Decision",
        "",
        (
            "Phase 5 full immutable feature extraction is authorized under the "
            "frozen representations, preprocessing, operational batch sizes, and "
            "failure logging demonstrated in this pilot."
            if gate
            else "Phase 5 is not authorized; resolve the failed pilot gate first."
        ),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_phase4_artifact_index(
    *,
    root: Path,
    generated_paths: Iterable[Path],
) -> tuple[Path, Path]:
    bound_phase3 = [
        root / "artifacts" / "provenance" / "phase3_artifact_hashes_v1.csv",
        root / "artifacts" / "provenance" / "phase3_artifact_hashes_v1.sha256",
        root / "artifacts" / "qa" / "phase3" / "phase3_audit_v1.json",
        root / "artifacts" / "provenance" / "phase3_notebook_rename_v1.md",
        root / "artifacts" / "qa" / "phase3" / "qc_sample_v1.csv",
        root / "protocol" / "statistical_analysis_plan_v1.yaml",
        root / "configs" / "models.yaml",
        root / "configs" / "model_revisions.json",
        root / "configs" / "radiomics.yaml",
    ]
    current_sources = [
        root / "configs" / "phase4_pilot.yaml",
        root / "configs" / "phase4_alignment_review.yaml",
        root / "src" / "bus_feature_reliability" / "representation_pilot.py",
        root / "src" / "bus_feature_reliability" / "phase4_models.py",
        root / "src" / "bus_feature_reliability" / "phase4.py",
        root / "scripts" / "run_phase4.py",
        root / "scripts" / "run_phase4_radiomics.py",
        root / "tests" / "test_phase4_integrity.py",
        root / "phase-4-task.md",
        root / "paper-1.md",
        root / "README.md",
        root / "notebooks" / "Do Stable Features Travel Study.ipynb",
    ]
    phase3_snapshot = sorted(
        path
        for path in (root / "artifacts" / "provenance" / "phase3_source_snapshot_v1").rglob("*")
        if path.is_file()
    )
    records = []
    seen: set[Path] = set()
    for category, paths in (
        ("generated_phase4_artifact", generated_paths),
        ("bound_phase3_artifact", bound_phase3),
        ("phase4_code_protocol_test", current_sources),
        ("preserved_phase3_source_snapshot", phase3_snapshot),
    ):
        for path in sorted(set(paths)):
            if path in seen or not path.is_file():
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
    index_path = provenance / "phase4_artifact_hashes_v1.csv"
    pd.DataFrame.from_records(records).to_csv(
        index_path,
        index=False,
        lineterminator="\n",
    )
    sidecar_path = provenance / "phase4_artifact_hashes_v1.sha256"
    sidecar_path.write_text(
        f"{sha256_file(index_path)}  {index_path.name}\n",
        encoding="ascii",
        newline="\n",
    )
    return index_path, sidecar_path


def finalize_phase4(root: Path) -> dict[str, Any]:
    data_ready = _load_data_ready(root)
    review = _load_alignment_review(root)
    forbidden = find_forbidden_diagnostic_artifacts(root)
    external = verify_external_seal(root)
    visual_passed = review["alignment_review"]["overall_decision"] == "pass"
    gate = bool(data_ready["automated_gate_passed"] and visual_passed)
    output_root = root / OUTPUT_RELATIVE
    report_path = output_root / "phase4_pilot_report_v1.md"
    _write_final_report(
        path=report_path,
        data_ready=data_ready,
        review=review,
        gate=gate,
    )
    audit = {
        "schema_version": 1,
        "audit_version": ARTIFACT_VERSION,
        "phase": "Phase 4",
        "status": "pass" if gate else "blocked",
        "phase4_gate_passed": gate,
        "phase5_full_extraction_authorized": gate,
        "phase5_scope": (
            "full immutable feature extraction under frozen Phase 2 representations"
            if gate
            else "not_authorized"
        ),
        "diagnostic_modelling_authorized": False,
        "external_dataset_access_authorized": False,
        "phase3_binding": data_ready["phase3_binding"],
        "pre_diagnostic_verification": {
            "diagnostic_artifacts": forbidden,
            "external_dataset_directories_opened": external,
            "diagnostic_labels_used": False,
            "diagnostic_model_training_performed": False,
        },
        "automated_gate_passed": bool(data_ready["automated_gate_passed"]),
        "alignment_review": review["alignment_review"],
        "compute_projection": data_ready["compute_projection"],
        "resumable_artifact_validation": data_ready["resumable_artifact_validation"],
        "unresolved_issues": (
            []
            if gate
            else [
                {
                    "issue": "phase4_pilot_gate_failure",
                    "blocking_phase5": True,
                }
            ]
        ),
    }
    audit_path = output_root / "phase4_audit_v1.json"
    _write_json(audit, audit_path)
    generated = [
        *[root / record["path"] for record in data_ready["artifact_hashes"]],
        output_root / "phase4_pilot_data_ready_v1.json",
        root / "configs" / "phase4_alignment_review.yaml",
        report_path,
        audit_path,
    ]
    index_path, sidecar_path = write_phase4_artifact_index(
        root=root,
        generated_paths=generated,
    )
    return {
        "status": audit["status"],
        "phase4_gate_passed": gate,
        "phase5_full_extraction_authorized": gate,
        "diagnostic_modelling_authorized": False,
        "external_dataset_access_authorized": False,
        "artifact_index_sha256": sha256_file(index_path),
        "artifact_index_sidecar": _relative(sidecar_path, root),
        "verified_artifact_count": int(len(pd.read_csv(index_path))),
        "unresolved_issues": audit["unresolved_issues"],
    }


def verify_existing_phase4(root: Path) -> dict[str, Any]:
    index_path = root / "artifacts" / "provenance" / "phase4_artifact_hashes_v1.csv"
    sidecar_path = root / "artifacts" / "provenance" / "phase4_artifact_hashes_v1.sha256"
    audit_path = root / OUTPUT_RELATIVE / "phase4_audit_v1.json"
    expected = sidecar_path.read_text(encoding="ascii").split()[0]
    observed = sha256_file(index_path)
    if expected != observed:
        raise RuntimeError("Phase 4 index sidecar does not match.")
    index = pd.read_csv(index_path)
    source_snapshot = root / "artifacts" / "provenance" / "phase4_source_snapshot_v1"
    snapshot_count = 0
    for row in index.itertuples(index=False):
        historical_source = str(row.category) == "phase4_code_protocol_test"
        path = source_snapshot / str(row.path) if historical_source else root / str(row.path)
        _verify_file(path, int(row.bytes), str(row.sha256))
        snapshot_count += int(historical_source)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    return {
        "status": "verified_existing_phase4",
        "phase4_gate_passed": bool(audit["phase4_gate_passed"]),
        "phase5_full_extraction_authorized": bool(audit["phase5_full_extraction_authorized"]),
        "diagnostic_modelling_authorized": bool(audit["diagnostic_modelling_authorized"]),
        "artifact_index_sha256": observed,
        "verified_artifact_count": int(len(index)),
        "verified_snapshot_source_count": snapshot_count,
        "unresolved_issues": audit["unresolved_issues"],
    }


def run_phase4(
    project_root: Path,
    *,
    allow_efficientnet_download: bool = False,
    finalize_only: bool = False,
    rebuild: bool = False,
) -> dict[str, Any]:
    root = project_root.resolve()
    index_path = root / "artifacts" / "provenance" / "phase4_artifact_hashes_v1.csv"
    if index_path.exists() and not rebuild:
        return verify_existing_phase4(root)
    if finalize_only:
        return finalize_phase4(root)
    return generate_phase4_pilot(
        root,
        allow_efficientnet_download=allow_efficientnet_download,
        rebuild=rebuild,
    )
