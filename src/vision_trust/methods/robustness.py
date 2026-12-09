"""Deterministic image corruption transforms for robustness evaluation."""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def _to_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB")).astype(np.float32) / 255.0


def _to_image(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def gaussian_noise(
    image: Image.Image, severity: int, rng: np.random.Generator
) -> Image.Image:
    c = [0.04, 0.06, 0.08, 0.10, 0.12][severity - 1]
    arr = _to_array(image)
    noisy = arr + rng.normal(0, c, size=arr.shape).astype(np.float32)
    return _to_image(noisy)


def shot_noise(
    image: Image.Image, severity: int, rng: np.random.Generator
) -> Image.Image:
    c = [60, 40, 30, 20, 15][severity - 1]
    arr = _to_array(image)
    noisy = rng.poisson(np.clip(arr, 0, 1) * c) / float(c)
    return _to_image(noisy.astype(np.float32))


def impulse_noise(
    image: Image.Image, severity: int, rng: np.random.Generator
) -> Image.Image:
    c = [0.01, 0.02, 0.03, 0.05, 0.07][severity - 1]
    arr = _to_array(image)
    mask = rng.random(arr.shape[:2])
    arr = arr.copy()
    arr[mask < c / 2] = 0.0
    arr[(mask >= c / 2) & (mask < c)] = 1.0
    return _to_image(arr)


def defocus_blur(
    image: Image.Image, severity: int, _rng: np.random.Generator
) -> Image.Image:
    radius = [1, 2, 3, 4, 5][severity - 1]
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def motion_blur(
    image: Image.Image, severity: int, _rng: np.random.Generator
) -> Image.Image:
    # Simple approximation using box blur + slight directional resize jitter.
    k = [3, 5, 7, 9, 11][severity - 1]
    return image.filter(ImageFilter.BoxBlur(radius=k / 3))


def brightness(
    image: Image.Image, severity: int, _rng: np.random.Generator
) -> Image.Image:
    factor = [1.1, 1.2, 1.3, 1.4, 1.5][severity - 1]
    return ImageEnhance.Brightness(image).enhance(factor)


def contrast(
    image: Image.Image, severity: int, _rng: np.random.Generator
) -> Image.Image:
    factor = [0.8, 0.7, 0.6, 0.5, 0.4][severity - 1]
    return ImageEnhance.Contrast(image).enhance(factor)


def jpeg_compression(
    image: Image.Image, severity: int, _rng: np.random.Generator
) -> Image.Image:
    quality = [80, 65, 50, 35, 20][severity - 1]
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


CORRUPTIONS: dict[
    str, Callable[[Image.Image, int, np.random.Generator], Image.Image]
] = {
    "gaussian_noise": gaussian_noise,
    "shot_noise": shot_noise,
    "impulse_noise": impulse_noise,
    "defocus_blur": defocus_blur,
    "motion_blur": motion_blur,
    "brightness": brightness,
    "contrast": contrast,
    "jpeg_compression": jpeg_compression,
}


def apply_corruption(
    image: Image.Image,
    name: str,
    severity: int,
    seed: int,
) -> Image.Image:
    if name not in CORRUPTIONS:
        raise KeyError(f"Unknown corruption: {name}")
    if severity < 1 or severity > 5:
        raise ValueError("severity must be between 1 and 5")
    rng = np.random.default_rng(seed)
    return CORRUPTIONS[name](image.convert("RGB"), severity, rng)


def translation_jitter(
    image: Image.Image,
    max_shift: int = 2,
    seed: int = 0,
) -> Image.Image:
    """Small deterministic translation jitter."""
    rng = np.random.default_rng(seed)
    dx, dy = rng.integers(-max_shift, max_shift + 1, size=2)
    return image.convert("RGB").transform(
        image.size,
        Image.Transform.AFFINE,
        (1, 0, -int(dx), 0, 1, -int(dy)),
        fillcolor=(0, 0, 0),
    )


def resize_jitter(
    image: Image.Image,
    scale: float = 1.05,
) -> Image.Image:
    """Small deterministic resize jitter."""
    if scale <= 0:
        raise ValueError("scale must be > 0")
    width, height = image.size
    resized = image.convert("RGB").resize(
        (max(1, int(width * scale)), max(1, int(height * scale))),
        resample=Image.Resampling.BILINEAR,
    )
    return resized.resize((width, height), resample=Image.Resampling.BILINEAR)


def brightness_jitter(
    image: Image.Image,
    factor: float = 1.05,
) -> Image.Image:
    """Small deterministic brightness jitter."""
    if factor <= 0:
        raise ValueError("factor must be > 0")
    return ImageEnhance.Brightness(image.convert("RGB")).enhance(factor)


PERTURBATIONS: dict[str, Callable[[Image.Image], Image.Image]] = {
    "translation": translation_jitter,
    "resize": resize_jitter,
    "brightness": brightness_jitter,
}
