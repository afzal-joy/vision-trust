"""Segmentation metrics for vision-trust.

mIoU and Dice are computed over the union of classes present in either the
prediction or the ground truth. Pixels equal to `ignore_index` are excluded from
all counts, matching the common VOC/Cityscapes convention.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class SegmentationMetrics:
    """Aggregate semantic-segmentation metrics."""

    miou: float
    dice: float
    pixel_accuracy: float
    per_class_iou: dict[int, float] = field(default_factory=dict)
    per_class_dice: dict[int, float] = field(default_factory=dict)
    n_pixels: int = 0
    n_images: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "miou": self.miou,
            "dice": self.dice,
            "pixel_accuracy": self.pixel_accuracy,
            "per_class_iou": {str(k): v for k, v in self.per_class_iou.items()},
            "per_class_dice": {str(k): v for k, v in self.per_class_dice.items()},
            "n_pixels": self.n_pixels,
            "n_images": self.n_images,
        }


def _validate_pair(
    prediction: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(prediction)
    gt = np.asarray(target)
    if pred.ndim != 2 or gt.ndim != 2:
        raise ValueError(
            "segmentation masks must have shape [H, W], got "
            f"{pred.shape} and {gt.shape}"
        )
    if pred.shape != gt.shape:
        raise ValueError(
            "prediction and target mask shapes must match, got "
            f"{pred.shape} and {gt.shape}"
        )
    return pred, gt


def compute_segmentation_metrics(
    predictions: list[np.ndarray],
    targets: list[np.ndarray],
    ignore_index: int = 255,
) -> SegmentationMetrics:
    """Compute mIoU, Dice, and pixel accuracy over a set of masks."""
    if len(predictions) != len(targets):
        raise ValueError(
            "predictions and targets must have the same length, "
            f"got {len(predictions)} and {len(targets)}"
        )
    if not predictions:
        return SegmentationMetrics(miou=0.0, dice=0.0, pixel_accuracy=0.0)

    intersection: dict[int, int] = {}
    union: dict[int, int] = {}
    pred_area: dict[int, int] = {}
    target_area: dict[int, int] = {}
    correct = 0
    total = 0

    for prediction, target in zip(predictions, targets, strict=True):
        pred, gt = _validate_pair(prediction, target)
        valid = gt != ignore_index
        if not valid.any():
            continue
        pred = pred[valid]
        gt = gt[valid]
        total += int(valid.sum())
        correct += int((pred == gt).sum())

        for cls in np.unique(np.concatenate([pred, gt])):
            cls_id = int(cls)
            pred_mask = pred == cls_id
            gt_mask = gt == cls_id
            inter = int((pred_mask & gt_mask).sum())
            p_area = int(pred_mask.sum())
            g_area = int(gt_mask.sum())
            intersection[cls_id] = intersection.get(cls_id, 0) + inter
            pred_area[cls_id] = pred_area.get(cls_id, 0) + p_area
            target_area[cls_id] = target_area.get(cls_id, 0) + g_area
            union[cls_id] = union.get(cls_id, 0) + (p_area + g_area - inter)

    if total == 0:
        return SegmentationMetrics(
            miou=0.0,
            dice=0.0,
            pixel_accuracy=0.0,
            n_images=len(predictions),
        )

    per_class_iou: dict[int, float] = {}
    per_class_dice: dict[int, float] = {}
    for cls in sorted(union):
        denom = union[cls]
        # A class absent from both prediction and ground truth is skipped.
        if denom == 0:
            continue
        per_class_iou[cls] = intersection[cls] / denom
        dice_denom = pred_area[cls] + target_area[cls]
        per_class_dice[cls] = (
            2.0 * intersection[cls] / dice_denom if dice_denom else 0.0
        )

    miou = float(np.mean(list(per_class_iou.values()))) if per_class_iou else 0.0
    dice = float(np.mean(list(per_class_dice.values()))) if per_class_dice else 0.0
    return SegmentationMetrics(
        miou=miou,
        dice=dice,
        pixel_accuracy=correct / total,
        per_class_iou=per_class_iou,
        per_class_dice=per_class_dice,
        n_pixels=total,
        n_images=len(predictions),
    )
