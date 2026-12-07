"""Mask-file loader for semantic-segmentation evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vision_trust.core.types import SegmentationInput

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_segmentation_folder(
    images_dir: str | Path,
    masks_dir: str | Path,
    *,
    mask_suffix: str = ".png",
    limit: int | None = None,
    ignore_index: int = 255,
    lazy: bool = False,
) -> list[SegmentationInput]:
    """Load paired images and single-channel mask files.

    Images are matched to masks by stem: `images_dir/<stem>.png` pairs with
    `masks_dir/<stem><mask_suffix>`.
    """
    images_path = Path(images_dir)
    masks_path = Path(masks_dir)
    if not images_path.exists():
        raise FileNotFoundError(f"Images directory not found: {images_path}")
    if not masks_path.exists():
        raise FileNotFoundError(f"Masks directory not found: {masks_path}")

    samples: list[SegmentationInput] = []
    for image_file in sorted(images_path.iterdir()):
        if image_file.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        mask_file = masks_path / f"{image_file.stem}{mask_suffix}"
        if not mask_file.exists():
            continue
        with Image.open(image_file) as opened:
            image_size = opened.size
            image: Any = None if lazy else opened.convert("RGB")
        with Image.open(mask_file) as mask_opened:
            mask = np.asarray(mask_opened, dtype=np.int64)
        if mask.ndim == 3:
            mask = mask[..., 0]
        samples.append(
            SegmentationInput(
                sample_id=image_file.name,
                image=image,
                mask=mask,
                ignore_index=ignore_index,
                metadata={
                    "image_path": str(image_file),
                    "mask_path": str(mask_file),
                    "image_size": image_size,
                },
            )
        )
        if limit is not None and len(samples) >= limit:
            break

    if not samples:
        raise ValueError(
            f"No image/mask pairs found under {images_path} and {masks_path}"
        )
    return samples
