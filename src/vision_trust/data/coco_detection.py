"""COCO-format loader for detection evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from vision_trust.core.types import DetectionInput


def _decode_coco_segmentation(segmentation: Any, height: int, width: int) -> np.ndarray:
    """Decode COCO polygon list or RLE dict into a `[H, W]` bool mask."""
    if isinstance(segmentation, list):
        canvas = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(canvas)
        for poly in segmentation:
            if not isinstance(poly, list) or len(poly) < 6:
                continue
            pts = [
                (float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly) - 1, 2)
            ]
            draw.polygon(pts, outline=1, fill=1)
        return np.asarray(canvas, dtype=bool)

    if isinstance(segmentation, dict) and "counts" in segmentation:
        counts = segmentation["counts"]
        rle_h, rle_w = segmentation.get("size", [height, width])
        rle_h, rle_w = int(rle_h), int(rle_w)
        if isinstance(counts, list):
            flat = np.zeros(rle_h * rle_w, dtype=bool)
            pos = 0
            val = False
            for run in counts:
                run_len = int(run)
                if val and run_len > 0:
                    flat[pos : pos + run_len] = True
                pos += run_len
                val = not val
            # COCO uncompressed RLE is stored in Fortran (column-major) order.
            mask = flat.reshape((rle_h, rle_w), order="F")
            if (rle_h, rle_w) != (height, width):
                mask = (
                    np.asarray(
                        Image.fromarray(mask.astype(np.uint8) * 255).resize(
                            (width, height), resample=Image.Resampling.NEAREST
                        )
                    )
                    > 127
                )
            return mask
        import importlib

        try:
            coco_mask = importlib.import_module("pycocotools.mask")
        except ImportError as exc:
            raise ImportError(
                "Compressed COCO RLE masks require pycocotools; install pycocotools or "
                "use polygon / uncompressed-RLE annotations."
            ) from exc
        decoded = coco_mask.decode(segmentation)
        mask = np.asarray(decoded, dtype=bool)
        if mask.shape[:2] != (height, width):
            mask = (
                np.asarray(
                    Image.fromarray(mask.astype(np.uint8) * 255).resize(
                        (width, height), resample=Image.Resampling.NEAREST
                    )
                )
                > 127
            )
        return mask

    raise TypeError(f"Unsupported COCO segmentation format: {type(segmentation)!r}")


def load_coco_detection(
    annotations_path: str | Path,
    images_dir: str | Path,
    *,
    limit: int | None = None,
    categories: list[str] | None = None,
    lazy: bool = False,
    load_masks: bool = True,
) -> tuple[list[DetectionInput], dict[int, str]]:
    """Load a COCO-format detection dataset.

    Args:
        annotations_path: path to a COCO `instances_*.json` file.
        images_dir: directory containing the referenced image files.
        limit: optional cap on the number of images.
        categories: if given, only keep annotations in these category names.

    Returns:
        `(samples, category_id_to_name)`.
    """
    annotations_path = Path(annotations_path)
    images_dir = Path(images_dir)
    if not annotations_path.exists():
        raise FileNotFoundError(f"Annotations file not found: {annotations_path}")

    data: dict[str, Any] = json.loads(annotations_path.read_text(encoding="utf-8"))
    category_names = {
        int(category["id"]): str(category["name"])
        for category in data.get("categories", [])
    }
    allowed_ids: set[int] | None = None
    if categories is not None:
        name_to_id = {name: cid for cid, name in category_names.items()}
        missing = [name for name in categories if name not in name_to_id]
        if missing:
            raise ValueError(f"Unknown categories requested: {missing}")
        allowed_ids = {name_to_id[name] for name in categories}

    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    for annotation in data.get("annotations", []):
        image_id = int(annotation["image_id"])
        if (
            allowed_ids is not None
            and int(annotation["category_id"]) not in allowed_ids
        ):
            continue
        annotations_by_image.setdefault(image_id, []).append(annotation)

    samples: list[DetectionInput] = []
    for image_info in data.get("images", []):
        image_id = int(image_info["id"])
        image_path = images_dir / str(image_info["file_name"])
        if not image_path.exists():
            continue
        with Image.open(image_path) as opened:
            image_size = opened.size
            image: Any = None if lazy else opened.convert("RGB")
        annotations = annotations_by_image.get(image_id, [])
        boxes: list[list[float]] = []
        labels: list[int] = []
        masks_list: list[np.ndarray] = []
        has_seg = load_masks and any(
            ann.get("segmentation") is not None for ann in annotations
        )
        width_px, height_px = int(image_size[0]), int(image_size[1])
        for annotation in annotations:
            x, y, width, height = (float(v) for v in annotation["bbox"])
            boxes.append([x, y, x + width, y + height])
            labels.append(int(annotation["category_id"]))
            if has_seg:
                seg = annotation.get("segmentation")
                if seg is not None:
                    masks_list.append(
                        _decode_coco_segmentation(seg, height_px, width_px)
                    )
                else:
                    # Synthesize box mask fallback only for partial-seg mix in same img.
                    fallback = np.zeros((height_px, width_px), dtype=bool)
                    x1 = max(0, int(round(x)))
                    y1 = max(0, int(round(y)))
                    x2 = min(width_px, int(round(x + width)))
                    y2 = min(height_px, int(round(y + height)))
                    if x2 > x1 and y2 > y1:
                        fallback[y1:y2, x1:x2] = True
                    masks_list.append(fallback)

        samples.append(
            DetectionInput(
                sample_id=str(image_info["file_name"]),
                image=image,
                boxes=np.asarray(boxes, dtype=float).reshape(-1, 4),
                labels=np.asarray(labels, dtype=int),
                masks=(
                    np.stack(masks_list, axis=0)
                    if has_seg and masks_list
                    else (
                        np.zeros((0, height_px, width_px), dtype=bool)
                        if has_seg
                        else None
                    )
                ),
                metadata={
                    "image_id": image_id,
                    "path": str(image_path),
                    "image_size": image_size,
                },
            )
        )
        if limit is not None and len(samples) >= limit:
            break

    if not samples:
        raise ValueError(f"No detection samples loaded from {annotations_path}")
    return samples, category_names
