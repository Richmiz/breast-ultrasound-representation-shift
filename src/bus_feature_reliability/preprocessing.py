"""Deterministic image preprocessing shared by extraction and smoke tests."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import torch
from PIL import Image


@dataclass(frozen=True)
class LetterboxTransform:
    source_width: int
    source_height: int
    target_size: int
    resized_width: int
    resized_height: int
    pad_left: int
    pad_top: int
    scale: float
    resample: str = "bicubic"
    fill: int = 0

    def as_dict(self) -> dict[str, int | float | str]:
        return asdict(self)


def letterbox_rgb(
    image: Image.Image,
    *,
    target_size: int = 224,
    fill: int = 0,
) -> tuple[Image.Image, LetterboxTransform]:
    """Resize without distortion and symmetrically pad to a square."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    scale = min(target_size / width, target_size / height)
    resized_width = max(1, min(target_size, round(width * scale)))
    resized_height = max(1, min(target_size, round(height * scale)))
    resized = rgb.resize((resized_width, resized_height), Image.Resampling.BICUBIC)
    pad_left = (target_size - resized_width) // 2
    pad_top = (target_size - resized_height) // 2
    canvas = Image.new("RGB", (target_size, target_size), color=(fill, fill, fill))
    canvas.paste(resized, (pad_left, pad_top))
    transform = LetterboxTransform(
        source_width=width,
        source_height=height,
        target_size=target_size,
        resized_width=resized_width,
        resized_height=resized_height,
        pad_left=pad_left,
        pad_top=pad_top,
        scale=scale,
        fill=fill,
    )
    return canvas, transform


def normalize_rgb_tensor(
    image: Image.Image,
    *,
    mean: Sequence[float],
    std: Sequence[float],
) -> torch.Tensor:
    """Convert an RGB PIL image to a normalized CHW float32 tensor."""
    if len(mean) != 3 or len(std) != 3:
        raise ValueError("RGB normalization requires three means and standard deviations.")
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    mean_tensor = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    if bool((std_tensor <= 0).any()):
        raise ValueError("Normalization standard deviations must be positive.")
    return (tensor - mean_tensor) / std_tensor

