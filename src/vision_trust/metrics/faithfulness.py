"""Quantitative faithfulness metrics for pixel and region attributions.

References:
- Petsiuk et al., "RISE: Randomized Input Sampling for Explanation of Black-box
  Models" (BMVC 2018) for Deletion AUC and Insertion AUC.
- Zhang et al., "Top-down Neural Attention by Excitation Backprop" (IJCV 2018)
  for Pointing Game localization accuracy.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FaithfulnessResult:
    """Faithfulness metrics aggregated over explained samples."""

    method: str
    deletion_auc: float | None = None
    insertion_auc: float | None = None
    pointing_game_accuracy: float | None = None
    energy_in_region: float | None = None
    n_samples: int = 0
    steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "deletion_auc": self.deletion_auc,
            "insertion_auc": self.insertion_auc,
            "pointing_game_accuracy": self.pointing_game_accuracy,
            "energy_in_region": self.energy_in_region,
            "n_samples": self.n_samples,
            "steps": self.steps,
        }


def _resize_attribution(attribution: np.ndarray, height: int, width: int) -> np.ndarray:
    arr = np.asarray(attribution, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"attribution must be 2D [H, W], got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("attribution must contain only finite values")
    if arr.shape == (height, width):
        return arr
    from PIL import Image

    img = Image.fromarray(arr, mode="F")
    resized = img.resize((width, height), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def deletion_insertion_auc(
    score_fn: Callable[[Any], np.ndarray],
    inputs: Any,
    attributions: Sequence[np.ndarray],
    *,
    steps: int = 8,
    baseline: float = 0.0,
) -> tuple[float, float]:
    """Compute mean Deletion AUC (lower = better) and Insertion AUC (higher = better).

    Args:
        score_fn: maps a batch tensor `[B, C, H, W]` to target class scores `[B]`.
        inputs: tensor `[B, C, H, W]`.
        attributions: sequence of `[h, w]` attribution arrays aligned with `inputs`.
        steps: number of perturbation steps along `[0, 1]` fraction of pixels.
        baseline: scalar fill value used for deleted / unrevealed pixels.
    """
    import torch

    if steps <= 0:
        raise ValueError("steps must be > 0")
    if len(inputs) == 0 or len(attributions) == 0:
        raise ValueError("inputs and attributions must not be empty")
    if len(inputs) != len(attributions):
        raise ValueError("inputs and attributions must have equal length")

    b, _, height, width = inputs.shape
    n_pixels = height * width
    ranked_orders = []
    for attr in attributions:
        resized = _resize_attribution(attr, height, width).reshape(-1)
        ranked_orders.append(np.argsort(-resized, kind="stable"))

    fractions = np.linspace(0.0, 1.0, steps + 1)
    del_curves = np.zeros((b, steps + 1), dtype=float)
    ins_curves = np.zeros((b, steps + 1), dtype=float)
    base_tensor = torch.full_like(inputs, float(baseline))

    for step_idx, frac in enumerate(fractions):
        k = int(round(frac * n_pixels))
        del_batch = inputs.clone()
        ins_batch = base_tensor.clone()
        if k > 0:
            for i in range(b):
                top_idx = ranked_orders[i][:k]
                ys = torch.from_numpy(top_idx // width).to(inputs.device)
                xs = torch.from_numpy(top_idx % width).to(inputs.device)
                del_batch[i, :, ys, xs] = float(baseline)
                ins_batch[i, :, ys, xs] = inputs[i, :, ys, xs]
        del_scores = np.asarray(score_fn(del_batch), dtype=float).reshape(-1)
        ins_scores = np.asarray(score_fn(ins_batch), dtype=float).reshape(-1)
        del_curves[:, step_idx] = del_scores
        ins_curves[:, step_idx] = ins_scores

    # Normalize each sample by its clean-vs-baseline score range when positive,
    # clipped to [0, 1] so curves stay comparable across classes and images.
    del_aucs: list[float] = []
    ins_aucs: list[float] = []
    for i in range(b):
        clean_s = float(del_curves[i, 0])
        base_s = float(ins_curves[i, 0])
        denom = max(clean_s - base_s, 1e-6)
        d_norm = np.clip((del_curves[i] - base_s) / denom, 0.0, 1.0)
        i_norm = np.clip((ins_curves[i] - base_s) / denom, 0.0, 1.0)
        del_aucs.append(float(np.trapezoid(d_norm, fractions)))
        ins_aucs.append(float(np.trapezoid(i_norm, fractions)))

    return float(np.mean(del_aucs)), float(np.mean(ins_aucs))


def _region_boolean_mask(
    shape: tuple[int, int],
    *,
    mask: np.ndarray | None = None,
    box: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    height, width = shape
    if mask is not None:
        m = np.asarray(mask) > 0
        if m.shape != (height, width):
            raise ValueError(
                f"mask shape {m.shape} != attribution shape {(height, width)}"
            )
        return m
    if box is not None:
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        ix1 = max(0, min(width, int(np.floor(x1))))
        iy1 = max(0, min(height, int(np.floor(y1))))
        ix2 = max(0, min(width, int(np.ceil(x2))))
        iy2 = max(0, min(height, int(np.ceil(y2))))
        region = np.zeros((height, width), dtype=bool)
        if ix2 > ix1 and iy2 > iy1:
            region[iy1:iy2, ix1:ix2] = True
        return region
    raise ValueError("Either mask or box must be provided")


def energy_in_region(
    attribution: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    box: np.ndarray | Sequence[float] | None = None,
) -> float:
    """Fraction of positive attribution energy inside a region mask or xyxy box."""
    raw = np.asarray(attribution, dtype=float)
    if raw.ndim != 2:
        raise ValueError(f"attribution must be 2D [H, W], got {raw.shape}")
    if not np.all(np.isfinite(raw)):
        raise ValueError("attribution must contain only finite values")
    att = np.maximum(raw, 0.0)
    region = _region_boolean_mask((att.shape[0], att.shape[1]), mask=mask, box=box)
    total = float(att.sum())
    if total <= 0.0:
        return 0.0
    return float(att[region].sum() / total)


def pointing_game(
    attribution: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    box: np.ndarray | Sequence[float] | None = None,
) -> bool:
    """Return True if the maximum-attribution pixel lies inside the region."""
    att = np.asarray(attribution, dtype=float)
    if att.ndim != 2:
        raise ValueError(f"attribution must be 2D [H, W], got {att.shape}")
    if not np.all(np.isfinite(att)):
        raise ValueError("attribution must contain only finite values")
    if float(att.max()) <= 0.0 and float(att.min()) == float(att.max()):
        return False
    region = _region_boolean_mask((att.shape[0], att.shape[1]), mask=mask, box=box)
    peak_y, peak_x = np.unravel_index(int(np.argmax(att)), att.shape)
    return bool(region[int(peak_y), int(peak_x)])
