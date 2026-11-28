"""Frozen-encoder extraction routines for the bounded Phase 4 pilot."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import psutil
import torch
import yaml
from PIL import Image

from bus_feature_reliability.perturbations import apply_condition, condition_catalog
from bus_feature_reliability.preprocessing import letterbox_rgb, normalize_rgb_tensor
from bus_feature_reliability.representation_pilot import (
    alignment_metrics,
    canonical_json_sha256,
    encode_embedding,
    lesion_and_context_weights,
    merge_embedding_chunks,
    sha256_file,
    write_embedding_chunk,
)


PILOT_VERSION = "v1"
CONDITION_ID = "clean_reference"


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _file_manifest(root: Path, project_root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        rows.append(
            {
                "path": _relative(path, project_root),
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        )
    return rows


def _load_pil(root: Path, relative_path: str) -> Image.Image:
    with Image.open(root / relative_path) as handle:
        return handle.convert("L").copy()


def _load_mask(root: Path, relative_path: str) -> np.ndarray:
    with Image.open(root / relative_path) as handle:
        return np.asarray(handle.convert("L"), dtype=np.uint8)


def _embedding_row(
    *,
    source: object,
    encoder: str,
    representation_id: str,
    vector: np.ndarray,
) -> dict[str, Any]:
    payload, payload_hash, finite = encode_embedding(vector)
    return {
        "schema_version": 1,
        "pilot_version": PILOT_VERSION,
        "image_id": str(source.image_id),
        "case_id": int(source.case_id),
        "encoder": encoder,
        "representation_id": representation_id,
        "condition_id": CONDITION_ID,
        "dimension": int(np.asarray(vector).size),
        "storage_dtype": "float16",
        "embedding_bytes": payload,
        "embedding_sha256": payload_hash,
        "finite": finite,
        "input_image_sha256": str(source.image_file_sha256),
        "input_mask_sha256": str(source.mask_file_sha256),
    }


def _memory_snapshot() -> int:
    return int(psutil.Process().memory_info().rss)


def _gpu_setup(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _gpu_metrics() -> dict[str, int | str]:
    return {
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def _write_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _chunk_groups(frame: pd.DataFrame, chunk_images: int) -> list[pd.DataFrame]:
    groups = []
    for start in range(0, len(frame), chunk_images):
        groups.append(frame.iloc[start : start + chunk_images].copy())
    return groups


def _batch_groups(frame: pd.DataFrame, batch_size: int) -> list[pd.DataFrame]:
    groups = []
    for start in range(0, len(frame), batch_size):
        groups.append(frame.iloc[start : start + batch_size].copy())
    return groups


def _run_and_compare(
    forward: Callable[[], Any],
    *,
    tensors: Callable[[Any], list[torch.Tensor]],
    atol: float,
    rtol: float,
) -> tuple[Any, float]:
    first = forward()
    second = forward()
    first_tensors = tensors(first)
    second_tensors = tensors(second)
    if len(first_tensors) != len(second_tensors):
        raise RuntimeError("Repeated inference returned a different tensor count.")
    maximum = 0.0
    for left, right in zip(first_tensors, second_tensors, strict=True):
        maximum = max(maximum, float((left.float() - right.float()).abs().max().item()))
        if not torch.allclose(left.float(), right.float(), atol=atol, rtol=rtol):
            raise RuntimeError(
                f"Repeated inference exceeded tolerance; maximum difference {maximum}."
            )
    return first, maximum


def extract_dinov2(
    *,
    root: Path,
    sample: pd.DataFrame,
    config: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    from transformers import AutoImageProcessor, AutoModel

    model_config = config["dinov2"]
    runtime = config["runtime"]
    seed = int(runtime["deterministic_seed"])
    _gpu_setup(seed)
    local_snapshot = root / model_config["local_snapshot"]
    if not local_snapshot.is_dir():
        raise FileNotFoundError(f"Pinned DINOv2 snapshot missing: {local_snapshot}")

    load_started = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(
        str(local_snapshot),
        local_files_only=True,
    )
    model = (
        AutoModel.from_pretrained(
            str(local_snapshot),
            local_files_only=True,
        )
        .eval()
        .cuda()
    )
    load_seconds = time.perf_counter() - load_started

    batch_size = int(model_config["batch_size"])
    chunk_images = int(runtime["artifact_chunk_images"])
    blocks = [int(value) for value in model_config["blocks"]]
    summaries = [str(value) for value in model_config["summaries"]]
    expected_representations = len(blocks) * len(summaries)
    chunk_dir = output_root / "chunks" / "dinov2"
    merged_path = output_root / "embeddings" / "dinov2_pilot_v1.parquet"
    alignment_rows: list[dict[str, Any]] = []
    chunk_records: list[dict[str, Any]] = []
    chunk_paths: list[Path] = []
    first_preprocessed_sha256 = ""
    maximum_repeat_difference = 0.0
    peak_rss = _memory_snapshot()
    inference_seconds = 0.0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    for chunk_index, chunk in enumerate(_chunk_groups(sample, chunk_images)):
        chunk_embedding_rows: list[dict[str, Any]] = []
        for batch_index, batch in enumerate(_batch_groups(chunk, batch_size)):
            tensors: list[torch.Tensor] = []
            lesion_weights: list[np.ndarray] = []
            context_weights: list[np.ndarray] = []
            batch_sources = list(batch.itertuples(index=False))
            for source in batch_sources:
                image = _load_pil(root, str(source.image_relative_path))
                mask = _load_mask(root, str(source.mask_relative_path))
                letterboxed, transform = letterbox_rgb(
                    image,
                    target_size=int(model_config["input_size"]),
                    fill=0,
                )
                tensor = normalize_rgb_tensor(
                    letterboxed,
                    mean=processor.image_mean,
                    std=processor.image_std,
                )
                tensors.append(tensor)
                (
                    transformed_lesion,
                    _transformed_context,
                    lesion_grid,
                    context_grid,
                ) = lesion_and_context_weights(
                    mask,
                    transform,
                    ring_fraction=float(model_config["relative_ring_equivalent_radius_fraction"]),
                    patch_size=int(model_config["patch_size"]),
                )
                lesion_weights.append(lesion_grid.reshape(-1))
                context_weights.append(context_grid.reshape(-1))
                metrics = alignment_metrics(
                    transformed_lesion,
                    lesion_grid,
                    patch_size=int(model_config["patch_size"]),
                )
                alignment_rows.append(
                    {
                        "schema_version": 1,
                        "pilot_version": PILOT_VERSION,
                        "image_id": str(source.image_id),
                        "case_id": int(source.case_id),
                        "device_family": str(source.device_family),
                        "lesion_area_quartile": str(source.lesion_area_quartile),
                        **metrics,
                    }
                )
            pixel_values = torch.stack(tensors).cuda(non_blocking=False)
            if not first_preprocessed_sha256:
                first_preprocessed_sha256 = _tensor_sha256(pixel_values[0])
            lesion_tensor = torch.from_numpy(np.stack(lesion_weights)).cuda().float()
            context_tensor = torch.from_numpy(np.stack(context_weights)).cuda().float()

            def forward(
                model: Any = model,
                pixel_values: torch.Tensor = pixel_values,
            ) -> Any:
                with (
                    torch.inference_mode(),
                    torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                    ),
                ):
                    return model(
                        pixel_values=pixel_values,
                        output_hidden_states=True,
                    )

            started = time.perf_counter()
            if chunk_index == 0 and batch_index == 0:
                outputs, maximum_repeat_difference = _run_and_compare(
                    forward,
                    tensors=lambda value: [value.hidden_states[block] for block in blocks],
                    atol=float(runtime["repeated_inference_atol"]),
                    rtol=float(runtime["repeated_inference_rtol"]),
                )
            else:
                outputs = forward()
            inference_seconds += time.perf_counter() - started
            hidden_states = outputs.hidden_states
            if hidden_states is None or len(hidden_states) != 13:
                raise RuntimeError("DINOv2 did not expose the expected 12 blocks.")

            for block in blocks:
                state = hidden_states[block].float()
                if tuple(state.shape[1:]) != (257, 384):
                    raise RuntimeError(f"Unexpected DINO block {block} shape {tuple(state.shape)}.")
                cls = state[:, 0, :]
                patches = state[:, 1:, :]
                global_mean = patches.mean(dim=1)
                lesion_mean = (patches * lesion_tensor[:, :, None]).sum(dim=1) / lesion_tensor.sum(
                    dim=1, keepdim=True
                )
                context_mean = (patches * context_tensor[:, :, None]).sum(
                    dim=1
                ) / context_tensor.sum(dim=1, keepdim=True)
                pooled = {
                    "cls": cls,
                    "global_patch_mean": global_mean,
                    "lesion_patch_mean": lesion_mean,
                    "lesion_plus_relative_ring_mean": context_mean,
                }
                if set(pooled) != set(summaries):
                    raise RuntimeError("DINO pooled summaries differ from the registry.")
                for summary_name, values in pooled.items():
                    cpu = values.detach().cpu().numpy()
                    for source, vector in zip(batch_sources, cpu, strict=True):
                        chunk_embedding_rows.append(
                            _embedding_row(
                                source=source,
                                encoder="dinov2_small",
                                representation_id=(
                                    f"dinov2_small_block{block}_{summary_name}_full_frame"
                                ),
                                vector=vector,
                            )
                        )
            peak_rss = max(peak_rss, _memory_snapshot())
            del outputs, hidden_states, pixel_values, lesion_tensor, context_tensor

        chunk_frame = pd.DataFrame.from_records(chunk_embedding_rows)
        expected_rows = len(chunk) * expected_representations
        if len(chunk_frame) != expected_rows:
            raise RuntimeError(f"DINO chunk row count {len(chunk_frame)} != {expected_rows}.")
        chunk_path = chunk_dir / f"chunk_{chunk_index:04d}.parquet"
        record = write_embedding_chunk(chunk_frame, chunk_path)
        record["path"] = _relative(chunk_path, root)
        record["sidecar"] = _relative(
            chunk_path.with_suffix(chunk_path.suffix + ".sha256"),
            root,
        )
        chunk_records.append(record)
        chunk_paths.append(chunk_path)

    # Validate both registered sensitivity geometries on one example per device.
    representatives = (
        sample.sort_values(["device_family", "image_id"], kind="mergesort")
        .groupby("device_family", sort=True)
        .head(1)
    )
    official_images = [
        _load_pil(root, str(row.image_relative_path)).convert("RGB")
        for row in representatives.itertuples(index=False)
    ]
    official_tensor = processor(images=official_images, return_tensors="pt")["pixel_values"].cuda()
    perturbation_config = yaml.safe_load(
        (root / "configs" / "perturbations.yaml").read_text(encoding="utf-8")
    )
    crop_condition = [
        row
        for row in condition_catalog(perturbation_config)
        if row["condition_id"] == "lesion_centered_crop_margin_1.0_req"
    ][0]
    crop_tensors = []
    for source in representatives.itertuples(index=False):
        image = np.asarray(
            _load_pil(root, str(source.image_relative_path)),
            dtype=np.uint8,
        )
        mask = _load_mask(root, str(source.mask_relative_path))
        result = apply_condition(
            image,
            mask,
            crop_condition,
            image_id=str(source.image_id),
        )
        if not result.valid or result.image.shape != (224, 224):
            raise RuntimeError(f"Registered DINO crop failed for {source.image_id}.")
        crop_tensors.append(
            normalize_rgb_tensor(
                Image.fromarray(result.image).convert("RGB"),
                mean=processor.image_mean,
                std=processor.image_std,
            )
        )
    crop_tensor = torch.stack(crop_tensors).cuda()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        official_output = model(pixel_values=official_tensor).last_hidden_state
        crop_output = model(pixel_values=crop_tensor).last_hidden_state
    sensitivity_shapes = {
        "official_shortest_edge_256_center_crop_224": list(official_output.shape),
        "lesion_centered_crop_margin_1.0_req": list(crop_output.shape),
    }
    if tuple(official_output.shape[1:]) != (257, 384):
        raise RuntimeError("Official DINO sensitivity geometry shape is incorrect.")
    if tuple(crop_output.shape[1:]) != (257, 384):
        raise RuntimeError("Lesion-centered DINO geometry shape is incorrect.")

    merged = merge_embedding_chunks(chunk_paths, merged_path)
    merged["path"] = _relative(merged_path, root)
    merged["sidecar"] = _relative(
        merged_path.with_suffix(merged_path.suffix + ".sha256"),
        root,
    )
    alignment = pd.DataFrame.from_records(alignment_rows)
    alignment_path = output_root / "alignment" / "real_alignment_metrics_v1.csv"
    alignment_path.parent.mkdir(parents=True, exist_ok=True)
    alignment.to_csv(alignment_path, index=False, lineterminator="\n")
    total_seconds = inference_seconds
    throughput = len(sample) / total_seconds
    projected_forwards = int(
        config["full_run_estimation"]["dino_primary_geometry_forwards"]
        + config["full_run_estimation"]["dino_clean_sensitivity_geometry_forwards"]
    )
    gpu = _gpu_metrics()
    vram_passed = int(gpu["peak_vram_allocated_bytes"]) <= int(runtime["vram_ceiling_bytes"])
    report = {
        "schema_version": 1,
        "pilot_version": PILOT_VERSION,
        "status": "pass" if vram_passed else "fail",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "encoder": "dinov2_small",
        "model_id": model_config["model_id"],
        "revision": model_config["revision"],
        "model_files": _file_manifest(local_snapshot, root),
        "model_load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "images": int(len(sample)),
        "batch_size": batch_size,
        "images_per_second": throughput,
        "maximum_repeat_difference": maximum_repeat_difference,
        "repeat_atol": float(runtime["repeated_inference_atol"]),
        "repeat_rtol": float(runtime["repeated_inference_rtol"]),
        "preprocessed_first_image_sha256": first_preprocessed_sha256,
        "processor_mean": list(processor.image_mean),
        "processor_std": list(processor.image_std),
        "blocks": blocks,
        "summaries": summaries,
        "representation_count": expected_representations,
        "embedding_dimension": 384,
        "sensitivity_geometry_output_shapes": sensitivity_shapes,
        "alignment_metrics_path": _relative(alignment_path, root),
        "minimum_alignment_recall": float(alignment["mask_recall_from_active_tokens"].min()),
        "maximum_alignment_centroid_error": float(alignment["normalized_centroid_error"].max()),
        "peak_process_rss_bytes": peak_rss,
        **gpu,
        "vram_ceiling_bytes": int(runtime["vram_ceiling_bytes"]),
        "vram_gate_passed": vram_passed,
        "chunks": chunk_records,
        "artifact": merged,
        "projected_full_forwards": projected_forwards,
        "projected_full_runtime_seconds": projected_forwards / throughput,
    }
    report_path = output_root / "reports" / "dinov2_pilot_report_v1.json"
    _write_report(report, report_path)
    report["report_path"] = _relative(report_path, root)

    del (
        model,
        processor,
        official_tensor,
        crop_tensor,
        official_output,
        crop_output,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return report


def _load_biomedclip(
    root: Path,
    model_config: dict[str, Any],
) -> tuple[Any, Callable[[Image.Image], torch.Tensor], dict[str, Any], Path]:
    import open_clip
    from open_clip.factory import _MODEL_CONFIGS

    local_snapshot = root / model_config["local_snapshot"]
    checkpoint = local_snapshot / "open_clip_pytorch_model.bin"
    config_path = local_snapshot / "open_clip_config.json"
    if not checkpoint.is_file() or not config_path.is_file():
        raise FileNotFoundError("Pinned BiomedCLIP snapshot is incomplete.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_cfg = config["model_cfg"]
    preprocess_cfg = config["preprocess_cfg"]
    text_cfg = model_cfg.get("text_cfg", {})
    text_snapshot = (
        root
        / ".cache"
        / "models"
        / "biomedclip-text-config"
        / "d673b8835373c6fa116d6d8006b33d48734e305d"
    )
    if text_cfg.get("hf_model_name"):
        text_cfg["hf_model_name"] = str(text_snapshot)
        text_cfg["hf_model_pretrained"] = False
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    model_name = f"biomedclip_phase4_{str(model_config['revision'])[:12]}"
    _MODEL_CONFIGS[model_name] = model_cfg
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name=model_name,
        pretrained=str(checkpoint),
        **{f"image_{key}": value for key, value in preprocess_cfg.items()},
    )
    return model.eval().cuda(), preprocess, preprocess_cfg, local_snapshot


def extract_biomedclip(
    *,
    root: Path,
    sample: pd.DataFrame,
    config: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    model_config = config["biomedclip"]
    runtime = config["runtime"]
    _gpu_setup(int(runtime["deterministic_seed"]))
    load_started = time.perf_counter()
    model, preprocess, preprocess_cfg, local_snapshot = _load_biomedclip(
        root,
        model_config,
    )
    load_seconds = time.perf_counter() - load_started
    batch_size = int(model_config["batch_size"])
    chunk_images = int(runtime["artifact_chunk_images"])
    chunk_dir = output_root / "chunks" / "biomedclip"
    merged_path = output_root / "embeddings" / "biomedclip_pilot_v1.parquet"
    chunk_records = []
    chunk_paths = []
    maximum_repeat_difference = 0.0
    first_preprocessed_sha256 = ""
    peak_rss = _memory_snapshot()
    inference_seconds = 0.0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    for chunk_index, chunk in enumerate(_chunk_groups(sample, chunk_images)):
        rows: list[dict[str, Any]] = []
        for batch_index, batch in enumerate(_batch_groups(chunk, batch_size)):
            sources = list(batch.itertuples(index=False))
            tensor = torch.stack(
                [
                    preprocess(_load_pil(root, str(source.image_relative_path)).convert("RGB"))
                    for source in sources
                ]
            ).cuda()
            if not first_preprocessed_sha256:
                first_preprocessed_sha256 = _tensor_sha256(tensor[0])

            def forward(
                model: Any = model,
                tensor: torch.Tensor = tensor,
            ) -> torch.Tensor:
                with (
                    torch.inference_mode(),
                    torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                    ),
                ):
                    return model.encode_image(tensor).float()

            started = time.perf_counter()
            if chunk_index == 0 and batch_index == 0:
                output, maximum_repeat_difference = _run_and_compare(
                    forward,
                    tensors=lambda value: [value],
                    atol=float(runtime["repeated_inference_atol"]),
                    rtol=float(runtime["repeated_inference_rtol"]),
                )
            else:
                output = forward()
            inference_seconds += time.perf_counter() - started
            if tuple(output.shape[1:]) != (512,):
                raise RuntimeError(f"Unexpected BiomedCLIP shape {tuple(output.shape)}.")
            for source, vector in zip(
                sources,
                output.detach().cpu().numpy(),
                strict=True,
            ):
                rows.append(
                    _embedding_row(
                        source=source,
                        encoder="biomedclip",
                        representation_id="biomedclip_projected_global_embedding",
                        vector=vector,
                    )
                )
            peak_rss = max(peak_rss, _memory_snapshot())
            del tensor, output
        frame = pd.DataFrame.from_records(rows)
        chunk_path = chunk_dir / f"chunk_{chunk_index:04d}.parquet"
        record = write_embedding_chunk(frame, chunk_path)
        record["path"] = _relative(chunk_path, root)
        record["sidecar"] = _relative(
            chunk_path.with_suffix(chunk_path.suffix + ".sha256"),
            root,
        )
        chunk_records.append(record)
        chunk_paths.append(chunk_path)

    merged = merge_embedding_chunks(chunk_paths, merged_path)
    merged["path"] = _relative(merged_path, root)
    merged["sidecar"] = _relative(
        merged_path.with_suffix(merged_path.suffix + ".sha256"),
        root,
    )
    throughput = len(sample) / inference_seconds
    projected = int(config["full_run_estimation"]["biomedclip_forwards"])
    gpu = _gpu_metrics()
    vram_passed = int(gpu["peak_vram_allocated_bytes"]) <= int(runtime["vram_ceiling_bytes"])
    report = {
        "schema_version": 1,
        "pilot_version": PILOT_VERSION,
        "status": "pass" if vram_passed else "fail",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "encoder": "biomedclip",
        "model_id": model_config["model_id"],
        "revision": model_config["revision"],
        "model_files": _file_manifest(local_snapshot, root),
        "preprocess_config": preprocess_cfg,
        "preprocess_fingerprint_sha256": canonical_json_sha256(preprocess_cfg),
        "preprocessed_first_image_sha256": first_preprocessed_sha256,
        "model_load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "images": int(len(sample)),
        "batch_size": batch_size,
        "images_per_second": throughput,
        "embedding_dimension": 512,
        "maximum_repeat_difference": maximum_repeat_difference,
        "local_token_public_api_gate_passed": False,
        "local_token_decision": (
            "excluded_as_prespecified; only the stable projected global encode_image "
            "interface is used"
        ),
        "peak_process_rss_bytes": peak_rss,
        **gpu,
        "vram_ceiling_bytes": int(runtime["vram_ceiling_bytes"]),
        "vram_gate_passed": vram_passed,
        "chunks": chunk_records,
        "artifact": merged,
        "projected_full_forwards": projected,
        "projected_full_runtime_seconds": projected / throughput,
    }
    report_path = output_root / "reports" / "biomedclip_pilot_report_v1.json"
    _write_report(report, report_path)
    report["report_path"] = _relative(report_path, root)
    del model, preprocess
    gc.collect()
    torch.cuda.empty_cache()
    return report


def _efficientnet_transform_record(weights: Any) -> dict[str, Any]:
    transform = weights.transforms()
    keys = (
        "crop_size",
        "resize_size",
        "mean",
        "std",
        "interpolation",
        "antialias",
    )
    payload = {
        "weights_enum": "EfficientNet_B0_Weights.IMAGENET1K_V1",
        "transform_class": type(transform).__name__,
        "transform_repr": repr(transform),
    }
    for key in keys:
        value = getattr(transform, key, None)
        if hasattr(value, "value"):
            value = value.value
        if isinstance(value, tuple):
            value = list(value)
        payload[key] = value
    return payload


def extract_efficientnet(
    *,
    root: Path,
    sample: pd.DataFrame,
    config: dict[str, Any],
    output_root: Path,
    allow_download: bool,
) -> dict[str, Any]:
    import torchvision
    from torch.hub import load_state_dict_from_url
    from torchvision.models import (
        EfficientNet_B0_Weights,
        efficientnet_b0,
    )

    model_config = config["efficientnet_b0"]
    runtime = config["runtime"]
    _gpu_setup(int(runtime["deterministic_seed"]))
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    cache = root / model_config["project_cache"]
    cache.mkdir(parents=True, exist_ok=True)
    checkpoint = cache / model_config["checkpoint_filename"]
    if not checkpoint.is_file():
        if not allow_download:
            raise FileNotFoundError(
                "EfficientNet-B0 weights are not cached. Re-run with "
                "--allow-efficientnet-download."
            )
        load_state_dict_from_url(
            weights.url,
            model_dir=str(cache),
            file_name=checkpoint.name,
            progress=True,
            check_hash=True,
        )
    checkpoint_hash = sha256_file(checkpoint)
    if not checkpoint_hash.startswith("7f5810bc"):
        raise RuntimeError("EfficientNet checkpoint hash does not match its registered prefix.")

    load_started = time.perf_counter()
    model = efficientnet_b0(weights=None)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.eval().cuda()
    transform = weights.transforms()
    transform_record = _efficientnet_transform_record(weights)
    transform_fingerprint = canonical_json_sha256(transform_record)
    load_seconds = time.perf_counter() - load_started
    batch_size = int(model_config["batch_size"])
    chunk_images = int(runtime["artifact_chunk_images"])
    chunk_dir = output_root / "chunks" / "efficientnet_b0"
    merged_path = output_root / "embeddings" / "efficientnet_b0_pilot_v1.parquet"
    chunk_records = []
    chunk_paths = []
    maximum_repeat_difference = 0.0
    first_preprocessed_sha256 = ""
    peak_rss = _memory_snapshot()
    inference_seconds = 0.0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    for chunk_index, chunk in enumerate(_chunk_groups(sample, chunk_images)):
        rows: list[dict[str, Any]] = []
        for batch_index, batch in enumerate(_batch_groups(chunk, batch_size)):
            sources = list(batch.itertuples(index=False))
            tensor = torch.stack(
                [
                    transform(_load_pil(root, str(source.image_relative_path)).convert("RGB"))
                    for source in sources
                ]
            ).cuda()
            if not first_preprocessed_sha256:
                first_preprocessed_sha256 = _tensor_sha256(tensor[0])

            def forward(
                model: Any = model,
                tensor: torch.Tensor = tensor,
            ) -> torch.Tensor:
                with (
                    torch.inference_mode(),
                    torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                    ),
                ):
                    features = model.features(tensor)
                    return model.avgpool(features).flatten(1).float()

            started = time.perf_counter()
            if chunk_index == 0 and batch_index == 0:
                output, maximum_repeat_difference = _run_and_compare(
                    forward,
                    tensors=lambda value: [value],
                    atol=float(runtime["repeated_inference_atol"]),
                    rtol=float(runtime["repeated_inference_rtol"]),
                )
            else:
                output = forward()
            inference_seconds += time.perf_counter() - started
            if tuple(output.shape[1:]) != (1280,):
                raise RuntimeError(f"Unexpected EfficientNet shape {tuple(output.shape)}.")
            for source, vector in zip(
                sources,
                output.detach().cpu().numpy(),
                strict=True,
            ):
                rows.append(
                    _embedding_row(
                        source=source,
                        encoder="efficientnet_b0",
                        representation_id="efficientnet_b0_global_average_pool",
                        vector=vector,
                    )
                )
            peak_rss = max(peak_rss, _memory_snapshot())
            del tensor, output
        frame = pd.DataFrame.from_records(rows)
        chunk_path = chunk_dir / f"chunk_{chunk_index:04d}.parquet"
        record = write_embedding_chunk(frame, chunk_path)
        record["path"] = _relative(chunk_path, root)
        record["sidecar"] = _relative(
            chunk_path.with_suffix(chunk_path.suffix + ".sha256"),
            root,
        )
        chunk_records.append(record)
        chunk_paths.append(chunk_path)

    merged = merge_embedding_chunks(chunk_paths, merged_path)
    merged["path"] = _relative(merged_path, root)
    merged["sidecar"] = _relative(
        merged_path.with_suffix(merged_path.suffix + ".sha256"),
        root,
    )
    throughput = len(sample) / inference_seconds
    projected = int(config["full_run_estimation"]["efficientnet_forwards"])
    gpu = _gpu_metrics()
    vram_passed = int(gpu["peak_vram_allocated_bytes"]) <= int(runtime["vram_ceiling_bytes"])
    report = {
        "schema_version": 1,
        "pilot_version": PILOT_VERSION,
        "status": "pass" if vram_passed else "fail",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "encoder": "efficientnet_b0",
        "torchvision": torchvision.__version__,
        "weights": model_config["weights"],
        "weights_url": weights.url,
        "checkpoint": _relative(checkpoint, root),
        "checkpoint_bytes": int(checkpoint.stat().st_size),
        "checkpoint_sha256": checkpoint_hash,
        "transform": transform_record,
        "transform_fingerprint_sha256": transform_fingerprint,
        "preprocessed_first_image_sha256": first_preprocessed_sha256,
        "model_load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "images": int(len(sample)),
        "batch_size": batch_size,
        "images_per_second": throughput,
        "embedding_dimension": 1280,
        "maximum_repeat_difference": maximum_repeat_difference,
        "peak_process_rss_bytes": peak_rss,
        **gpu,
        "vram_ceiling_bytes": int(runtime["vram_ceiling_bytes"]),
        "vram_gate_passed": vram_passed,
        "chunks": chunk_records,
        "artifact": merged,
        "projected_full_forwards": projected,
        "projected_full_runtime_seconds": projected / throughput,
    }
    report_path = output_root / "reports" / "efficientnet_b0_pilot_report_v1.json"
    _write_report(report, report_path)
    report["report_path"] = _relative(report_path, root)
    del model, transform, state
    gc.collect()
    torch.cuda.empty_cache()
    return report
