"""Simple image-folder dataset helpers for classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from vision_trust.core.types import ClassificationInput

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_image_folder(
    root: str | Path,
    *,
    transform: Any | None = None,
    limit: int | None = None,
    lazy: bool = False,
) -> list[ClassificationInput]:
    """Load an image-folder dataset as ClassificationInput records.

    Expected layout: root/class_name/image.ext
    When `lazy=True` and `transform is None`, image pixels are not decoded into
    RAM upfront; `metadata["path"]` is recorded so adapters/runners decode each
    batch on demand.
    """
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root_path}")

    class_dirs = sorted([p for p in root_path.iterdir() if p.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in {root_path}")

    class_to_idx = {p.name: i for i, p in enumerate(class_dirs)}
    samples: list[ClassificationInput] = []
    for class_dir in class_dirs:
        label = class_to_idx[class_dir.name]
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            image: Any
            if lazy and transform is None:
                image = None
            else:
                with Image.open(path) as opened:
                    image = opened.convert("RGB")
                if transform is not None:
                    image = transform(image)
            samples.append(
                ClassificationInput(
                    sample_id=str(path.relative_to(root_path)),
                    image=image,
                    target=label,
                    metadata={"path": str(path), "class_name": class_dir.name},
                )
            )
            if limit is not None and len(samples) >= limit:
                return samples
    if not samples:
        raise ValueError(f"No images found in {root_path}")
    return samples
