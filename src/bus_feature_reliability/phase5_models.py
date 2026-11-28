"""Full frozen-encoder extraction for Phase 5."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import psutil
import torch
from PIL import Image

from bus_feature_reliability.phase5_common import (
    chunk_groups,
    embedding_row,
    file_record,
    load_condition_instances,
    load_source_pair,
    merge_parquet_chunks,
    recipe_and_render_hashes,
    relative,
    render_condition,
    sha256_file,
    status_row,
    utc_now,
    validate_embedding_frame,
    validate_status_frame,
    write_json,
    write_parquet_chunk,
)
from bus_feature_reliability.preprocessing import letterbox_rgb, normalize_rgb_tensor
from bus_feature_reliability.representation_pilot import lesion_and_context_weights


def _gpu_setup(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _rss() -> int:
    return int(psutil.Process().memory_info().rss)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _batch(items: list[Any], size: int) -> list[list[Any]]:
    return [items[start : start + size] for start in range(0, len(items), size)]


def _write_chunk_pair(
    *,
    root: Path,
    embedding_frame: pd.DataFrame,
    status_frame: pd.DataFrame,
    embedding_path: Path,
    status_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    validate_embedding_frame(embedding_frame)
    validate_status_frame(status_frame)
    keys = ["image_id", "representation_id", "condition_instance_id"]
    embedding = write_parquet_chunk(embedding_frame, embedding_path, key_columns=keys)
    status = write_parquet_chunk(status_frame, status_path, key_columns=keys)
    for record, path in ((embedding, embedding_path), (status, status_path)):
        record["path"] = relative(path, root)
        record["sidecar"] = relative(path.with_suffix(path.suffix + ".sha256"), root)
    return embedding, status


def _failure_rows(
    *,
    source: object,
    representation_ids: list[str],
    condition: dict[str, Any],
    hashes: dict[str, Any],
    status: str,
    reason: str,
) -> list[dict[str, Any]]:
    return [
        status_row(
            source=source,
            representation_id=representation_id,
            condition=condition,
            hashes=hashes,
            status=status,
            reason=reason,
        )
        for representation_id in representation_ids
    ]


def _finalize_encoder(
    *,
    root: Path,
    name: str,
    output_root: Path,
    embedding_chunks: list[Path],
    status_chunks: list[Path],
    report: dict[str, Any],
) -> dict[str, Any]:
    embedding_path = output_root / f"{name}_v1.parquet"
    status_path = root / "artifacts" / "features" / "phase5" / "status" / f"{name}_v1.parquet"
    embedding = merge_parquet_chunks(embedding_chunks, embedding_path)
    status = merge_parquet_chunks(status_chunks, status_path)
    embedding["path"] = relative(embedding_path, root)
    embedding["sidecar"] = relative(
        embedding_path.with_suffix(embedding_path.suffix + ".sha256"),
        root,
    )
    status["path"] = relative(status_path, root)
    status["sidecar"] = relative(
        status_path.with_suffix(status_path.suffix + ".sha256"),
        root,
    )
    report["artifact"] = embedding
    report["status_artifact"] = status
    report["status"] = (
        "pass" if report["vram_gate_passed"] and report["error_extractions"] == 0 else "fail"
    )
    report_path = root / "artifacts" / "features" / "phase5" / "reports" / f"{name}_report_v1.json"
    write_json(report, report_path)
    report["report_path"] = relative(report_path, root)
    return report


def extract_dinov2(
    *,
    root: Path,
    manifest: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    from transformers import AutoImageProcessor, AutoModel

    seed = int(config["runtime"]["deterministic_seed"])
    model_config = config["dinov2"]
    _gpu_setup(seed)
    snapshot = root / str(model_config["local_snapshot"])
    processor = AutoImageProcessor.from_pretrained(str(snapshot), local_files_only=True)
    model = AutoModel.from_pretrained(str(snapshot), local_files_only=True).eval().cuda()
    conditions = load_condition_instances(root, include_radiomics_only=False)
    blocks = [int(value) for value in model_config["blocks"]]
    summaries = [str(value) for value in model_config["summaries"]]
    representation_ids = [
        f"dinov2_small_block{block}_{summary}_full_frame"
        for block in blocks
        for summary in summaries
    ]
    output_root = root / "artifacts" / "embeddings" / "phase5"
    chunk_root = output_root / "chunks" / "dinov2"
    status_root = root / "artifacts" / "features" / "phase5" / "chunks" / "status" / "dinov2"
    embedding_chunks: list[Path] = []
    status_chunks: list[Path] = []
    chunk_records: list[dict[str, Any]] = []
    status_records: list[dict[str, Any]] = []
    successes = invalid = errors = 0
    peak_rss = _rss()
    first_preprocess_hash = ""
    started = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    for chunk_index, chunk in enumerate(
        chunk_groups(manifest, int(config["runtime"]["artifact_chunk_images"]))
    ):
        sources = list(chunk.itertuples(index=False))
        pairs = {str(source.image_id): load_source_pair(root, source) for source in sources}
        embedding_rows: list[dict[str, Any]] = []
        extraction_rows: list[dict[str, Any]] = []
        for condition in conditions:
            valid_items = []
            for source in sources:
                image, mask = pairs[str(source.image_id)]
                result = render_condition(
                    image,
                    mask,
                    condition,
                    image_id=str(source.image_id),
                    base_seed=seed,
                )
                hashes = recipe_and_render_hashes(
                    source=source,
                    condition=condition,
                    result=result,
                )
                if not result.valid:
                    extraction_rows.extend(
                        _failure_rows(
                            source=source,
                            representation_ids=representation_ids,
                            condition=condition,
                            hashes=hashes,
                            status="invalid",
                            reason=result.invalid_reason,
                        )
                    )
                    invalid += len(representation_ids)
                    continue
                valid_items.append((source, result, hashes))
            for batch_items in _batch(valid_items, int(model_config["batch_size"])):
                tensors = []
                lesion_weights = []
                context_weights = []
                for _source, result, _hashes in batch_items:
                    letterboxed, transform = letterbox_rgb(
                        Image.fromarray(result.image).convert("RGB"),
                        target_size=int(model_config["input_size"]),
                        fill=0,
                    )
                    tensors.append(
                        normalize_rgb_tensor(
                            letterboxed,
                            mean=processor.image_mean,
                            std=processor.image_std,
                        )
                    )
                    _, _, lesion_grid, context_grid = lesion_and_context_weights(
                        result.mask,
                        transform,
                        ring_fraction=float(
                            model_config["relative_ring_equivalent_radius_fraction"]
                        ),
                        patch_size=int(model_config["patch_size"]),
                    )
                    lesion_weights.append(lesion_grid.reshape(-1))
                    context_weights.append(context_grid.reshape(-1))
                pixel_values = torch.stack(tensors).cuda()
                if not first_preprocess_hash:
                    first_preprocess_hash = _tensor_sha256(pixel_values[0])
                lesion_tensor = torch.from_numpy(np.stack(lesion_weights)).cuda().float()
                context_tensor = torch.from_numpy(np.stack(context_weights)).cuda().float()
                try:
                    with (
                        torch.inference_mode(),
                        torch.autocast(
                            device_type="cuda",
                            dtype=torch.float16,
                        ),
                    ):
                        output = model(
                            pixel_values=pixel_values,
                            output_hidden_states=True,
                        )
                    hidden = output.hidden_states
                    if hidden is None or len(hidden) != 13:
                        raise RuntimeError("DINOv2 hidden-state contract changed.")
                    pooled_by_representation: dict[str, torch.Tensor] = {}
                    for block in blocks:
                        state = hidden[block].float()
                        patches = state[:, 1:, :]
                        pooled = {
                            "cls": state[:, 0, :],
                            "global_patch_mean": patches.mean(dim=1),
                            "lesion_patch_mean": (patches * lesion_tensor[:, :, None]).sum(dim=1)
                            / lesion_tensor.sum(dim=1, keepdim=True),
                            "lesion_plus_relative_ring_mean": (
                                patches * context_tensor[:, :, None]
                            ).sum(dim=1)
                            / context_tensor.sum(dim=1, keepdim=True),
                        }
                        for summary, values in pooled.items():
                            pooled_by_representation[
                                f"dinov2_small_block{block}_{summary}_full_frame"
                            ] = values
                    for item_index, (source, _result, hashes) in enumerate(batch_items):
                        for representation_id in representation_ids:
                            vector = (
                                pooled_by_representation[representation_id][item_index]
                                .detach()
                                .cpu()
                                .numpy()
                            )
                            embedding_rows.append(
                                embedding_row(
                                    source=source,
                                    encoder="dinov2_small",
                                    representation_id=representation_id,
                                    condition=condition,
                                    hashes=hashes,
                                    vector=vector,
                                )
                            )
                            extraction_rows.append(
                                status_row(
                                    source=source,
                                    representation_id=representation_id,
                                    condition=condition,
                                    hashes=hashes,
                                    status="success",
                                    reason="",
                                )
                            )
                            successes += 1
                except Exception as exc:
                    reason = f"{type(exc).__name__}:{exc}"
                    for source, _result, hashes in batch_items:
                        extraction_rows.extend(
                            _failure_rows(
                                source=source,
                                representation_ids=representation_ids,
                                condition=condition,
                                hashes=hashes,
                                status="error",
                                reason=reason,
                            )
                        )
                        errors += len(representation_ids)
                    torch.cuda.empty_cache()
                peak_rss = max(peak_rss, _rss())
        embedding_frame = pd.DataFrame.from_records(embedding_rows)
        status_frame = pd.DataFrame.from_records(extraction_rows)
        embedding_path = chunk_root / f"chunk_{chunk_index:04d}.parquet"
        status_path = status_root / f"chunk_{chunk_index:04d}.parquet"
        embedding_record, status_record = _write_chunk_pair(
            root=root,
            embedding_frame=embedding_frame,
            status_frame=status_frame,
            embedding_path=embedding_path,
            status_path=status_path,
        )
        embedding_chunks.append(embedding_path)
        status_chunks.append(status_path)
        chunk_records.append(embedding_record)
        status_records.append(status_record)
        print(
            f"DINOv2 Phase 5: {min((chunk_index + 1) * len(chunk), len(manifest))}/"
            f"{len(manifest)} images",
            flush=True,
        )

    runtime = time.perf_counter() - started
    peak_vram = int(torch.cuda.max_memory_allocated())
    report = {
        "schema_version": 1,
        "extraction_version": "v1",
        "generated_at_utc": utc_now(),
        "encoder": "dinov2_small",
        "model_id": model_config["model_id"],
        "revision": model_config["revision"],
        "model_snapshot": relative(snapshot, root),
        "model_snapshot_files": [
            file_record(path, root)
            for path in sorted(item for item in snapshot.rglob("*") if item.is_file())
        ],
        "images": int(len(manifest)),
        "conditions_per_image": len(conditions),
        "representations": representation_ids,
        "embedding_dimension": 384,
        "batch_size": int(model_config["batch_size"]),
        "runtime_seconds": runtime,
        "successful_extractions": successes,
        "invalid_extractions": invalid,
        "error_extractions": errors,
        "peak_process_rss_bytes": peak_rss,
        "peak_vram_allocated_bytes": peak_vram,
        "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "vram_ceiling_bytes": int(config["runtime"]["vram_ceiling_bytes"]),
        "vram_gate_passed": peak_vram <= int(config["runtime"]["vram_ceiling_bytes"]),
        "first_preprocessed_tensor_sha256": first_preprocess_hash,
        "chunks": chunk_records,
        "status_chunks": status_records,
    }
    result = _finalize_encoder(
        root=root,
        name="dinov2",
        output_root=output_root,
        embedding_chunks=embedding_chunks,
        status_chunks=status_chunks,
        report=report,
    )
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _load_biomedclip(
    root: Path,
    model_config: dict[str, Any],
) -> tuple[Any, Callable[[Image.Image], torch.Tensor], dict[str, Any], Path]:
    import open_clip
    from open_clip.factory import _MODEL_CONFIGS

    snapshot = root / str(model_config["local_snapshot"])
    model_definition = json.loads((snapshot / "open_clip_config.json").read_text(encoding="utf-8"))
    model_cfg = model_definition["model_cfg"]
    preprocess_cfg = model_definition["preprocess_cfg"]
    text_snapshot = (
        root
        / ".cache"
        / "models"
        / "biomedclip-text-config"
        / "d673b8835373c6fa116d6d8006b33d48734e305d"
    )
    if model_cfg.get("text_cfg", {}).get("hf_model_name"):
        model_cfg["text_cfg"]["hf_model_name"] = str(text_snapshot)
        model_cfg["text_cfg"]["hf_model_pretrained"] = False
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    model_name = f"biomedclip_phase5_{str(model_config['revision'])[:12]}"
    _MODEL_CONFIGS[model_name] = model_cfg
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name=model_name,
        pretrained=str(snapshot / "open_clip_pytorch_model.bin"),
        **{f"image_{key}": value for key, value in preprocess_cfg.items()},
    )
    return model.eval().cuda(), preprocess, preprocess_cfg, snapshot


def _extract_single_embedding_encoder(
    *,
    root: Path,
    manifest: pd.DataFrame,
    config: dict[str, Any],
    name: str,
    encoder_name: str,
    representation_id: str,
    dimension: int,
    batch_size: int,
    model: Any,
    preprocess: Callable[[Image.Image], torch.Tensor],
    forward: Callable[[torch.Tensor], torch.Tensor],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    seed = int(config["runtime"]["deterministic_seed"])
    conditions = load_condition_instances(root, include_radiomics_only=False)
    output_root = root / "artifacts" / "embeddings" / "phase5"
    chunk_root = output_root / "chunks" / name
    status_root = root / "artifacts" / "features" / "phase5" / "chunks" / "status" / name
    embedding_chunks: list[Path] = []
    status_chunks: list[Path] = []
    chunk_records = []
    status_records = []
    successes = invalid = errors = 0
    peak_rss = _rss()
    first_preprocess_hash = ""
    started = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for chunk_index, chunk in enumerate(
        chunk_groups(manifest, int(config["runtime"]["artifact_chunk_images"]))
    ):
        sources = list(chunk.itertuples(index=False))
        pairs = {str(source.image_id): load_source_pair(root, source) for source in sources}
        embedding_rows: list[dict[str, Any]] = []
        extraction_rows: list[dict[str, Any]] = []
        for condition in conditions:
            valid_items = []
            for source in sources:
                image, mask = pairs[str(source.image_id)]
                result = render_condition(
                    image,
                    mask,
                    condition,
                    image_id=str(source.image_id),
                    base_seed=seed,
                )
                hashes = recipe_and_render_hashes(
                    source=source,
                    condition=condition,
                    result=result,
                )
                if not result.valid:
                    extraction_rows.extend(
                        _failure_rows(
                            source=source,
                            representation_ids=[representation_id],
                            condition=condition,
                            hashes=hashes,
                            status="invalid",
                            reason=result.invalid_reason,
                        )
                    )
                    invalid += 1
                    continue
                valid_items.append((source, result, hashes))
            for batch_items in _batch(valid_items, batch_size):
                tensor = torch.stack(
                    [
                        preprocess(Image.fromarray(result.image).convert("RGB"))
                        for _source, result, _hashes in batch_items
                    ]
                ).cuda()
                if not first_preprocess_hash:
                    first_preprocess_hash = _tensor_sha256(tensor[0])
                try:
                    with (
                        torch.inference_mode(),
                        torch.autocast(
                            device_type="cuda",
                            dtype=torch.float16,
                        ),
                    ):
                        output = forward(tensor).float()
                    if tuple(output.shape[1:]) != (dimension,):
                        raise RuntimeError(
                            f"{encoder_name} returned unexpected shape {tuple(output.shape)}."
                        )
                    for (source, _result, hashes), vector in zip(
                        batch_items,
                        output.detach().cpu().numpy(),
                        strict=True,
                    ):
                        embedding_rows.append(
                            embedding_row(
                                source=source,
                                encoder=encoder_name,
                                representation_id=representation_id,
                                condition=condition,
                                hashes=hashes,
                                vector=vector,
                            )
                        )
                        extraction_rows.append(
                            status_row(
                                source=source,
                                representation_id=representation_id,
                                condition=condition,
                                hashes=hashes,
                                status="success",
                                reason="",
                            )
                        )
                        successes += 1
                except Exception as exc:
                    reason = f"{type(exc).__name__}:{exc}"
                    for source, _result, hashes in batch_items:
                        extraction_rows.extend(
                            _failure_rows(
                                source=source,
                                representation_ids=[representation_id],
                                condition=condition,
                                hashes=hashes,
                                status="error",
                                reason=reason,
                            )
                        )
                        errors += 1
                    torch.cuda.empty_cache()
                peak_rss = max(peak_rss, _rss())
        embedding_frame = pd.DataFrame.from_records(embedding_rows)
        status_frame = pd.DataFrame.from_records(extraction_rows)
        embedding_path = chunk_root / f"chunk_{chunk_index:04d}.parquet"
        status_path = status_root / f"chunk_{chunk_index:04d}.parquet"
        embedding_record, status_record = _write_chunk_pair(
            root=root,
            embedding_frame=embedding_frame,
            status_frame=status_frame,
            embedding_path=embedding_path,
            status_path=status_path,
        )
        embedding_chunks.append(embedding_path)
        status_chunks.append(status_path)
        chunk_records.append(embedding_record)
        status_records.append(status_record)
        print(
            f"{encoder_name} Phase 5: "
            f"{min((chunk_index + 1) * len(chunk), len(manifest))}/{len(manifest)} images",
            flush=True,
        )
    runtime = time.perf_counter() - started
    peak_vram = int(torch.cuda.max_memory_allocated())
    report = {
        "schema_version": 1,
        "extraction_version": "v1",
        "generated_at_utc": utc_now(),
        "encoder": encoder_name,
        "representation_id": representation_id,
        "embedding_dimension": dimension,
        "images": int(len(manifest)),
        "conditions_per_image": len(conditions),
        "batch_size": batch_size,
        "runtime_seconds": runtime,
        "successful_extractions": successes,
        "invalid_extractions": invalid,
        "error_extractions": errors,
        "peak_process_rss_bytes": peak_rss,
        "peak_vram_allocated_bytes": peak_vram,
        "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "vram_ceiling_bytes": int(config["runtime"]["vram_ceiling_bytes"]),
        "vram_gate_passed": peak_vram <= int(config["runtime"]["vram_ceiling_bytes"]),
        "first_preprocessed_tensor_sha256": first_preprocess_hash,
        "chunks": chunk_records,
        "status_chunks": status_records,
        **provenance,
    }
    result = _finalize_encoder(
        root=root,
        name=name,
        output_root=output_root,
        embedding_chunks=embedding_chunks,
        status_chunks=status_chunks,
        report=report,
    )
    del model, preprocess
    gc.collect()
    torch.cuda.empty_cache()
    return result


def extract_biomedclip(
    *,
    root: Path,
    manifest: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    _gpu_setup(int(config["runtime"]["deterministic_seed"]))
    model_config = config["biomedclip"]
    model, preprocess, preprocess_config, snapshot = _load_biomedclip(root, model_config)
    return _extract_single_embedding_encoder(
        root=root,
        manifest=manifest,
        config=config,
        name="biomedclip",
        encoder_name="biomedclip",
        representation_id=str(model_config["representation_id"]),
        dimension=512,
        batch_size=int(model_config["batch_size"]),
        model=model,
        preprocess=preprocess,
        forward=lambda tensor: model.encode_image(tensor),
        provenance={
            "model_id": model_config["model_id"],
            "revision": model_config["revision"],
            "model_snapshot": relative(snapshot, root),
            "preprocess_config": preprocess_config,
            "local_tokens": "excluded_by_phase4_gate",
        },
    )


def extract_efficientnet(
    *,
    root: Path,
    manifest: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    _gpu_setup(int(config["runtime"]["deterministic_seed"]))
    model_config = config["efficientnet_b0"]
    checkpoint = root / str(model_config["checkpoint"])
    observed_hash = sha256_file(checkpoint)
    if observed_hash != str(model_config["checkpoint_sha256"]):
        raise RuntimeError("EfficientNet Phase 5 checkpoint hash changed.")
    model = efficientnet_b0(weights=None)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = model.eval().cuda()
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    preprocess = weights.transforms()

    def forward(tensor: torch.Tensor) -> torch.Tensor:
        return model.avgpool(model.features(tensor)).flatten(1)

    return _extract_single_embedding_encoder(
        root=root,
        manifest=manifest,
        config=config,
        name="efficientnet_b0",
        encoder_name="efficientnet_b0",
        representation_id=str(model_config["representation_id"]),
        dimension=1280,
        batch_size=int(model_config["batch_size"]),
        model=model,
        preprocess=preprocess,
        forward=forward,
        provenance={
            "weights": model_config["weights"],
            "checkpoint": relative(checkpoint, root),
            "checkpoint_sha256": observed_hash,
            "transform_repr": repr(preprocess),
        },
    )
