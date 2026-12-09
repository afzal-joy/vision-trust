"""Geometric perturbation family.

Deliberately separate from `corruptions`: corruptions model sensor/digital damage
(noise, blur, compression), while these model viewpoint and framing changes
(rotation, scale, translation, crop). They answer a different question — "does the
model survive a slightly different view?" rather than "does it survive a bad
camera?".
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from PIL import Image

GEOMETRIC_PERTURBATIONS: dict[str, Callable[[Image.Image], Image.Image]] = {}


def rotation(
    image: Image.Image,
    degrees: float,
) -> Image.Image:
    """Rotate without expanding the canvas; empty corners are filled black."""
    return image.convert("RGB").rotate(
        degrees, resample=Image.Resampling.BILINEAR, expand=False
    )


def scale(
    image: Image.Image,
    factor: float,
) -> Image.Image:
    """Zoom in or out and keep the original size."""
    if factor <= 0:
        raise ValueError("factor must be > 0")
    width, height = image.size
    resized = image.convert("RGB").resize(
        (max(1, int(width * factor)), max(1, int(height * factor))),
        resample=Image.Resampling.BILINEAR,
    )
    if factor >= 1.0:
        left = (resized.width - width) // 2
        top = (resized.height - height) // 2
        return resized.crop((left, top, left + width, top + height))
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(
        resized,
        ((width - resized.width) // 2, (height - resized.height) // 2),
    )
    return canvas


def translate(
    image: Image.Image,
    pixels: tuple[int, int],
) -> Image.Image:
    """Shift the image; vacated area is black."""
    dx, dy = pixels
    return image.convert("RGB").transform(
        image.size,
        Image.Transform.AFFINE,
        (1, 0, -dx, 0, 1, -dy),
        fillcolor=(0, 0, 0),
    )


def center_crop(
    image: Image.Image,
    fraction: float = 0.9,
) -> Image.Image:
    """Crop a centred region and resize back to the original size."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    width, height = image.size
    box_width = max(1, int(width * fraction))
    box_height = max(1, int(height * fraction))
    left = (width - box_width) // 2
    top = (height - box_height) // 2
    cropped = image.convert("RGB").crop((left, top, left + box_width, top + box_height))
    return cropped.resize((width, height), resample=Image.Resampling.BILINEAR)


def horizontal_flip(image: Image.Image) -> Image.Image:
    """Mirror horizontally. Not a corruption — it is a valid alternate view."""
    return image.convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT)


# Severity 1-5 sweeps, mirroring the corruption convention so reports read alike.
def apply_geometric(
    image: Image.Image,
    name: str,
    severity: int,
) -> Image.Image:
    """Apply a named geometric perturbation at a severity in 1..5."""
    if severity < 1 or severity > 5:
        raise ValueError("severity must be between 1 and 5")
    if name == "rotation":
        return rotation(image, degrees=[3, 6, 10, 15, 20][severity - 1])
    if name == "scale":
        return scale(image, factor=[0.97, 0.94, 0.90, 0.85, 0.80][severity - 1])
    if name == "translate":
        shift = [1, 2, 3, 5, 7][severity - 1]
        return translate(image, (shift, shift))
    if name == "crop":
        return center_crop(image, fraction=[0.97, 0.94, 0.90, 0.85, 0.80][severity - 1])
    if name == "flip":
        return horizontal_flip(image)
    raise KeyError(f"Unknown geometric perturbation: {name}")


GEOMETRIC_NAMES: tuple[str, ...] = ("rotation", "scale", "translate", "crop", "flip")


def _validate_geometric(name: str, severity: int) -> None:
    if severity < 1 or severity > 5:
        raise ValueError("severity must be between 1 and 5")
    if name not in GEOMETRIC_NAMES:
        raise KeyError(f"Unknown geometric perturbation: {name}")


def _transform_single_mask(
    mask_2d: np.ndarray,
    name: str,
    severity: int,
    fill_value: int,
) -> np.ndarray:
    """Apply a geometric perturbation to a 2D [H, W] mask using NEAREST resampling."""
    orig_dtype = mask_2d.dtype
    pil_m = Image.fromarray(np.asarray(mask_2d, dtype=np.int32), mode="I")
    width, height = pil_m.size
    if name == "rotation":
        degrees = [3, 6, 10, 15, 20][severity - 1]
        out_m = pil_m.rotate(
            degrees,
            resample=Image.Resampling.NEAREST,
            expand=False,
            fillcolor=fill_value,
        )
    elif name == "scale":
        factor = [0.97, 0.94, 0.90, 0.85, 0.80][severity - 1]
        resized = pil_m.resize(
            (max(1, int(width * factor)), max(1, int(height * factor))),
            resample=Image.Resampling.NEAREST,
        )
        if factor >= 1.0:
            left = (resized.width - width) // 2
            top = (resized.height - height) // 2
            out_m = resized.crop((left, top, left + width, top + height))
        else:
            out_m = Image.new("I", (width, height), int(fill_value))
            out_m.paste(
                resized,
                ((width - resized.width) // 2, (height - resized.height) // 2),
            )
    elif name == "translate":
        shift = [1, 2, 3, 5, 7][severity - 1]
        out_m = pil_m.transform(
            (width, height),
            Image.Transform.AFFINE,
            (1, 0, -shift, 0, 1, -shift),
            resample=Image.Resampling.NEAREST,
            fillcolor=int(fill_value),
        )
    elif name == "crop":
        fraction = [0.97, 0.94, 0.90, 0.85, 0.80][severity - 1]
        box_w = max(1, int(width * fraction))
        box_h = max(1, int(height * fraction))
        left = (width - box_w) // 2
        top = (height - box_h) // 2
        cropped = pil_m.crop((left, top, left + box_w, top + box_h))
        out_m = cropped.resize((width, height), resample=Image.Resampling.NEAREST)
    elif name == "flip":
        out_m = pil_m.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    else:
        raise KeyError(f"Unknown geometric perturbation: {name}")

    arr = np.asarray(out_m)
    if orig_dtype == np.bool_:
        return (arr > 0).astype(np.bool_)
    return arr.astype(orig_dtype)


def apply_geometric_mask(
    mask: np.ndarray,
    name: str,
    severity: int,
    *,
    fill_value: int = 0,
) -> np.ndarray:
    """Apply a named geometric perturbation to a `[H, W]` or `[N, H, W]` mask."""
    _validate_geometric(name, severity)
    arr = np.asarray(mask)
    if arr.ndim == 2:
        return _transform_single_mask(arr, name, severity, fill_value=fill_value)
    if arr.ndim == 3:
        if arr.shape[0] == 0:
            return arr.copy()
        return np.stack(
            [
                _transform_single_mask(m, name, severity, fill_value=fill_value)
                for m in arr
            ],
            axis=0,
        )
    raise ValueError(f"Expected 2D [H, W] or 3D [N, H, W] mask, got {arr.shape}")


def _apply_geometric_boxes_with_mask(
    boxes: np.ndarray,
    width: int,
    height: int,
    name: str,
    severity: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform `[N, 4]` xyxy boxes and return `(transformed_boxes, keep_mask)`."""
    _validate_geometric(name, severity)
    arr = np.asarray(boxes, dtype=float)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=float), np.zeros(0, dtype=bool)
    arr = arr.reshape(-1, 4)
    n = len(arr)

    x1, y1, x2, y2 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    # 4 corners per box: shape (N, 4, 2)
    corners_x = np.stack([x1, x2, x2, x1], axis=1)
    corners_y = np.stack([y1, y1, y2, y2], axis=1)

    if name == "flip":
        tx = float(width) - corners_x
        ty = corners_y
    elif name == "translate":
        shift = float([1, 2, 3, 5, 7][severity - 1])
        tx = corners_x + shift
        ty = corners_y + shift
    elif name == "scale":
        factor = [0.97, 0.94, 0.90, 0.85, 0.80][severity - 1]
        new_w = max(1, int(width * factor))
        new_h = max(1, int(height * factor))
        sx = new_w / max(width, 1)
        sy = new_h / max(height, 1)
        if factor >= 1.0:
            ox = -((new_w - width) // 2)
            oy = -((new_h - height) // 2)
        else:
            ox = (width - new_w) // 2
            oy = (height - new_h) // 2
        tx = corners_x * sx + ox
        ty = corners_y * sy + oy
    elif name == "crop":
        fraction = [0.97, 0.94, 0.90, 0.85, 0.80][severity - 1]
        box_w = max(1, int(width * fraction))
        box_h = max(1, int(height * fraction))
        left = (width - box_w) // 2
        top = (height - box_h) // 2
        tx = (corners_x - left) * (width / box_w)
        ty = (corners_y - top) * (height / box_h)
    elif name == "rotation":
        degrees = [3, 6, 10, 15, 20][severity - 1]
        theta = math.radians(degrees)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        cx, cy = width / 2.0, height / 2.0
        dx = corners_x - cx
        dy = corners_y - cy
        tx = cx + dx * cos_t + dy * sin_t
        ty = cy - dx * sin_t + dy * cos_t
    else:
        raise KeyError(f"Unknown geometric perturbation: {name}")

    nx1 = np.clip(tx.min(axis=1), 0.0, float(width))
    ny1 = np.clip(ty.min(axis=1), 0.0, float(height))
    nx2 = np.clip(tx.max(axis=1), 0.0, float(width))
    ny2 = np.clip(ty.max(axis=1), 0.0, float(height))

    out = np.stack([nx1, ny1, nx2, ny2], axis=1)
    keep = (out[:, 2] > out[:, 0]) & (out[:, 3] > out[:, 1])
    if len(keep) != n:
        keep = np.asarray(keep, dtype=bool)
    return out[keep], keep


def apply_geometric_boxes(
    boxes: np.ndarray,
    width: int,
    height: int,
    name: str,
    severity: int,
) -> np.ndarray:
    """Apply a named geometric perturbation to `[N, 4]` xyxy bounding boxes."""
    out, _ = _apply_geometric_boxes_with_mask(boxes, width, height, name, severity)
    return out
