"""Image loading helpers supporting both eager and lazy sample records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def open_sample_image(sample: Any) -> Image.Image:
    """Return a PIL RGB image for a sample, opening from metadata path if lazy."""
    if sample.image is not None:
        return sample.image  # type: ignore[no-any-return]
    path = sample.metadata.get("path") or sample.metadata.get("image_path")
    if not path:
        raise ValueError(
            f"Lazy sample {getattr(sample, 'sample_id', '?')} has no image or path"
        )
    with Image.open(path) as img:
        return img.convert("RGB")


def list_image_paths(root: str | Path, *, limit: int | None = None) -> list[Path]:
    """List image files in `root` (flat directory or nested class subdirectories)."""
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Image directory not found: {root_path}")
    paths = sorted(
        p
        for p in root_path.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"No images found under {root_path}")
    return paths[:limit] if limit is not None else paths
