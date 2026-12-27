"""COCO-style instance segmentation metrics, mask calibration, and boundary checks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vision_trust.core.types import DetectionInput, DetectionPrediction
from vision_trust.metrics.detection import COCO_IOU_THRESHOLDS, _average_precision
from vision_trust.metrics.detection_trust import DetectionCalibrationMetrics


@dataclass(frozen=True)
class InstanceSegmentationMetrics:
    """Aggregate COCO-style Mask AP metrics across IoU thresholds."""

    mask_map: float
    mask_map50: float
    mask_map75: float
    per_class_mask_ap: dict[int, float] = field(default_factory=dict)
    per_class_mask_ap50: dict[int, float] = field(default_factory=dict)
    n_ground_truth: int = 0
    n_predictions: int = 0
    n_images: int = 0
    iou_thresholds: tuple[float, ...] = COCO_IOU_THRESHOLDS

    def to_dict(self) -> dict[str, object]:
        return {
            "mask_map": self.mask_map,
            "mask_map50": self.mask_map50,
            "mask_map75": self.mask_map75,
            "per_class_mask_ap": {str(k): v for k, v in self.per_class_mask_ap.items()},
            "per_class_mask_ap50": {
                str(k): v for k, v in self.per_class_mask_ap50.items()
            },
            "n_ground_truth": self.n_ground_truth,
            "n_predictions": self.n_predictions,
            "n_images": self.n_images,
            "iou_thresholds": list(self.iou_thresholds),
        }


def _as_bool_masks(masks: np.ndarray | None) -> np.ndarray:
    if masks is None:
        return np.zeros((0, 0, 0), dtype=bool)
    arr = np.asarray(masks)
    if arr.size == 0:
        return (
            arr.astype(bool).reshape(0, *arr.shape[1:])
            if arr.ndim == 3
            else np.zeros((0, 0, 0), dtype=bool)
        )
    if arr.ndim != 3:
        raise ValueError(f"masks must have shape [N, H, W], got {tuple(arr.shape)}")
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("masks must contain only finite values")
        return arr >= 0.5
    return arr.astype(bool)


def mask_iou(mask: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Compute IoU between one binary `[H, W]` mask and `[N, H, W]` masks."""
    cand = _as_bool_masks(masks)
    if cand.shape[0] == 0:
        return np.zeros(0, dtype=float)
    m = np.asarray(mask, dtype=bool)
    if m.shape != cand.shape[1:]:
        raise ValueError(f"Mask spatial shape mismatch: {m.shape} vs {cand.shape[1:]}")
    inter = np.logical_and(cand, m[None, :, :]).sum(axis=(1, 2), dtype=float)
    union = np.logical_or(cand, m[None, :, :]).sum(axis=(1, 2), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou.astype(float)


def compute_instance_segmentation_metrics(
    predictions: Sequence[DetectionPrediction],
    ground_truths: Sequence[DetectionInput],
    iou_thresholds: tuple[float, ...] = COCO_IOU_THRESHOLDS,
) -> InstanceSegmentationMetrics:
    """Compute COCO 101-pt Mask AP over instance predictions and ground truth."""
    if len(predictions) != len(ground_truths):
        raise ValueError(
            "predictions and ground_truths must have equal length, "
            f"got {len(predictions)} and {len(ground_truths)}"
        )

    classes: set[int] = set()
    total_gt = 0
    total_pred = 0
    for pred, gt in zip(predictions, ground_truths, strict=True):
        if gt.labels is not None:
            for lbl in gt.labels:
                classes.add(int(lbl))
            total_gt += int(len(gt.labels))
        total_pred += int(len(pred.scores))

    per_class_ap: dict[int, float] = {}
    per_class_ap50: dict[int, float] = {}
    ap75_vals: list[float] = []

    for cls in sorted(classes):
        cls_preds: list[tuple[float, int, np.ndarray]] = []
        cls_gt_masks: list[np.ndarray] = []
        cls_gt_total = 0

        for img_idx, (pred, gt) in enumerate(
            zip(predictions, ground_truths, strict=True)
        ):
            g_labels = (
                np.asarray(gt.labels, dtype=int)
                if gt.labels is not None
                else np.zeros(0, dtype=int)
            )
            g_masks = _as_bool_masks(gt.masks)
            if len(g_labels) > 0 and g_masks.shape[0] != len(g_labels):
                raise ValueError(
                    f"GT sample {gt.sample_id!r} missing masks aligned with labels"
                )
            keep_gt = g_labels == cls
            cls_gt_m = (
                g_masks[keep_gt] if np.any(keep_gt) else np.zeros((0, 0, 0), dtype=bool)
            )
            cls_gt_masks.append(cls_gt_m)
            cls_gt_total += int(cls_gt_m.shape[0])

            p_masks = _as_bool_masks(pred.masks)
            p_labels = np.asarray(pred.labels, dtype=int)
            p_scores = np.asarray(pred.scores, dtype=float)
            if not np.all(np.isfinite(p_scores)):
                raise ValueError("prediction scores must contain only finite values")
            if len(p_scores) > 0 and p_masks.shape[0] != len(p_scores):
                raise ValueError(
                    f"Prediction {pred.sample_id!r} missing masks aligned with scores"
                )
            for j in np.where(p_labels == cls)[0]:
                cls_preds.append((float(p_scores[j]), img_idx, p_masks[j]))

        if cls_gt_total == 0:
            continue
        cls_preds.sort(key=lambda item: -item[0])

        aps: list[float] = []
        ap50_val = 0.0
        for thr in iou_thresholds:
            used = [
                np.zeros(cls_gt_masks[i].shape[0], dtype=bool)
                for i in range(len(ground_truths))
            ]
            tps = np.zeros(len(cls_preds), dtype=float)
            fps = np.zeros(len(cls_preds), dtype=float)
            for idx, (_score, img_idx, p_mask) in enumerate(cls_preds):
                g_m = cls_gt_masks[img_idx]
                unmatched = np.where(~used[img_idx])[0]
                if unmatched.size == 0:
                    fps[idx] = 1.0
                    continue
                ious = mask_iou(p_mask, g_m[unmatched])
                best_local = int(np.argmax(ious))
                if float(ious[best_local]) >= thr:
                    used[img_idx][int(unmatched[best_local])] = True
                    tps[idx] = 1.0
                else:
                    fps[idx] = 1.0
            cum_tp = np.cumsum(tps)
            cum_fp = np.cumsum(fps)
            recall = cum_tp / cls_gt_total
            denom = np.maximum(cum_tp + cum_fp, 1e-12)
            precision = cum_tp / denom
            ap = _average_precision(recall, precision)
            aps.append(ap)
            if abs(thr - 0.50) < 1e-6:
                ap50_val = ap
            if abs(thr - 0.75) < 1e-6:
                ap75_vals.append(ap)

        per_class_ap[cls] = float(np.mean(aps)) if aps else 0.0
        per_class_ap50[cls] = float(ap50_val)

    macro_map = float(np.mean(list(per_class_ap.values()))) if per_class_ap else 0.0
    macro_map50 = (
        float(np.mean(list(per_class_ap50.values()))) if per_class_ap50 else 0.0
    )
    macro_map75 = float(np.mean(ap75_vals)) if ap75_vals else 0.0
    return InstanceSegmentationMetrics(
        mask_map=macro_map,
        mask_map50=macro_map50,
        mask_map75=macro_map75,
        per_class_mask_ap=per_class_ap,
        per_class_mask_ap50=per_class_ap50,
        n_ground_truth=total_gt,
        n_predictions=total_pred,
        n_images=len(predictions),
        iou_thresholds=iou_thresholds,
    )


def match_instance_predictions_to_gt(
    sample: DetectionInput,
    prediction: DetectionPrediction,
    *,
    iou_threshold: float = 0.5,
) -> np.ndarray:
    """Match predicted instances to same-class GT via mask IoU."""
    n_pred = len(prediction.scores)
    matched = np.zeros(n_pred, dtype=bool)
    if n_pred == 0:
        return matched
    g_masks = _as_bool_masks(sample.masks)
    p_masks = _as_bool_masks(prediction.masks)
    g_labels = (
        np.asarray(sample.labels, dtype=int)
        if sample.labels is not None
        else np.zeros(0, dtype=int)
    )
    if (
        len(g_labels) == 0
        or g_masks.shape[0] != len(g_labels)
        or p_masks.shape[0] != n_pred
    ):
        return matched

    used = np.zeros(len(g_labels), dtype=bool)
    p_scores = np.asarray(prediction.scores, dtype=float)
    if not np.all(np.isfinite(p_scores)):
        raise ValueError("prediction scores must contain only finite values")
    order = np.argsort(-p_scores, kind="stable")
    for idx in order:
        cls_id = int(prediction.labels[idx])
        cands = np.where((g_labels == cls_id) & (~used))[0]
        if len(cands) == 0:
            continue
        ious = mask_iou(p_masks[idx], g_masks[cands])
        best = int(np.argmax(ious))
        if float(ious[best]) >= iou_threshold:
            matched[idx] = True
            used[cands[best]] = True
    return matched


def compute_mask_calibration(
    predictions: Sequence[DetectionPrediction],
    ground_truths: Sequence[DetectionInput],
    *,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.0,
    n_bins: int = 10,
) -> DetectionCalibrationMetrics:
    """Compute confidence calibration (Mask D-ECE) over mask-IoU matched instances."""
    if n_bins <= 0:
        raise ValueError("n_bins must be > 0")
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have equal length")
    all_scores: list[float] = []
    all_tp: list[int] = []
    for pred, gt in zip(predictions, ground_truths, strict=True):
        scores = np.asarray(pred.scores, dtype=float)
        if not np.all(np.isfinite(scores)):
            raise ValueError("prediction scores must contain only finite values")
        if len(scores) > 0 and pred.masks is None:
            raise ValueError(
                f"Prediction {pred.sample_id!r} has scores but masks is None"
            )
        keep = scores >= score_threshold
        sub_pred = DetectionPrediction(
            sample_id=pred.sample_id,
            boxes=np.asarray(pred.boxes)[keep],
            scores=scores[keep],
            labels=np.asarray(pred.labels)[keep],
            masks=_as_bool_masks(pred.masks)[keep] if pred.masks is not None else None,
        )
        matched = match_instance_predictions_to_gt(
            gt, sub_pred, iou_threshold=iou_threshold
        )
        for s_val, m_val in zip(sub_pred.scores, matched, strict=True):
            all_scores.append(float(s_val))
            all_tp.append(int(bool(m_val)))

    if not all_scores:
        return DetectionCalibrationMetrics(
            d_ece=0.0,
            d_mce=0.0,
            brier=0.0,
            precision=0.0,
            avg_confidence=0.0,
            n_predictions=0,
            n_matched=0,
            iou_threshold=iou_threshold,
            bin_counts=[0] * n_bins,
            bin_confidences=[0.0] * n_bins,
            bin_accuracies=[0.0] * n_bins,
        )
    sc = np.clip(np.asarray(all_scores, dtype=float), 0.0, 1.0)
    tp = np.asarray(all_tp, dtype=float)
    boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    counts: list[int] = []
    confs: list[float] = []
    accs: list[float] = []
    n_total = len(sc)
    for b_idx in range(n_bins):
        lo, hi = boundaries[b_idx], boundaries[b_idx + 1]
        in_bin = (
            (sc >= lo) & (sc <= hi) if b_idx == n_bins - 1 else (sc >= lo) & (sc < hi)
        )
        cnt = int(np.sum(in_bin))
        counts.append(cnt)
        if cnt == 0:
            confs.append(0.0)
            accs.append(0.0)
            continue
        c_mean = float(np.mean(sc[in_bin]))
        a_mean = float(np.mean(tp[in_bin]))
        gap = abs(c_mean - a_mean)
        ece += (cnt / n_total) * gap
        mce = max(mce, gap)
        confs.append(c_mean)
        accs.append(a_mean)
    brier = float(np.mean((sc - tp) ** 2))
    return DetectionCalibrationMetrics(
        d_ece=float(ece),
        d_mce=float(mce),
        brier=brier,
        precision=float(np.mean(tp)),
        avg_confidence=float(np.mean(sc)),
        n_predictions=n_total,
        n_matched=int(np.sum(tp)),
        iou_threshold=iou_threshold,
        bin_counts=counts,
        bin_confidences=confs,
        bin_accuracies=accs,
    )


def _mask_boundary_band(mask: np.ndarray, width: int) -> np.ndarray:
    """4-neighbor morphological boundary pixels of a boolean mask without scipy."""
    if width <= 0 or not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    eroded = mask.copy()
    for _ in range(width):
        padded = np.pad(eroded, 1, mode="constant", constant_values=False)
        eroded = (
            padded[1:-1, 1:-1]
            & padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
    out: np.ndarray = np.logical_and(mask, ~eroded)
    return out


def compute_instance_mask_boundary_metrics(
    predictions: Sequence[DetectionPrediction],
    ground_truths: Sequence[DetectionInput],
    *,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.25,
    boundary_width: int | None = None,
) -> dict[str, Any]:
    """Compare boundary vs interior IoU across mask-IoU matched true positives.

    When `boundary_width` is None, follows Cheng et al. (CVPR 2021) Boundary IoU
    by using `max(2, round(0.02 * image_diagonal))` per image so thin object
    contours on high-res photos remain meaningful.
    """
    full_ious: list[float] = []
    boundary_ious: list[float] = []
    interior_ious: list[float] = []
    used_widths: list[int] = []

    for pred, gt in zip(predictions, ground_truths, strict=True):
        g_masks = _as_bool_masks(gt.masks)
        p_masks = _as_bool_masks(pred.masks)
        g_labels = (
            np.asarray(gt.labels, dtype=int)
            if gt.labels is not None
            else np.zeros(0, dtype=int)
        )
        if g_masks.shape[0] == 0 or p_masks.shape[0] == 0 or len(g_labels) == 0:
            continue
        img_h, img_w = g_masks.shape[1], g_masks.shape[2]
        bw = (
            int(boundary_width)
            if boundary_width is not None
            else max(2, int(round(0.02 * float(np.hypot(img_h, img_w)))))
        )
        p_scores = np.asarray(pred.scores, dtype=float)
        if not np.all(np.isfinite(p_scores)):
            raise ValueError("prediction scores must contain only finite values")
        p_labels = np.asarray(pred.labels, dtype=int)
        keep = p_scores >= score_threshold
        order = np.where(keep)[0][np.argsort(-p_scores[keep], kind="stable")]
        used = np.zeros(len(g_labels), dtype=bool)
        for idx in order:
            cands = np.where((g_labels == int(p_labels[idx])) & (~used))[0]
            if len(cands) == 0:
                continue
            ious = mask_iou(p_masks[idx], g_masks[cands])
            best = int(np.argmax(ious))
            if float(ious[best]) < iou_threshold:
                continue
            gt_idx = int(cands[best])
            used[gt_idx] = True
            used_widths.append(bw)
            pm = p_masks[idx]
            gm = g_masks[gt_idx]
            full_ious.append(float(ious[best]))

            gt_band = _mask_boundary_band(gm, bw)
            pred_band = _mask_boundary_band(pm, bw)
            b_union = np.logical_or(gt_band, pred_band).sum(dtype=float)
            if b_union > 0:
                b_inter = np.logical_and(gt_band, pred_band).sum(dtype=float)
                boundary_ious.append(float(b_inter / b_union))

            gt_int = np.logical_and(gm, ~gt_band)
            pred_int = np.logical_and(pm, ~pred_band)
            i_union = np.logical_or(gt_int, pred_int).sum(dtype=float)
            if i_union > 0:
                i_inter = np.logical_and(gt_int, pred_int).sum(dtype=float)
                interior_ious.append(float(i_inter / i_union))

    mean_full = float(np.mean(full_ious)) if full_ious else 0.0
    mean_b = float(np.mean(boundary_ious)) if boundary_ious else 0.0
    has_interior = bool(interior_ious)
    mean_i = float(np.mean(interior_ious)) if interior_ious else mean_b
    gap = (mean_i - mean_b) if (full_ious and has_interior and boundary_ious) else 0.0
    rep_bw = (
        int(boundary_width)
        if boundary_width is not None
        else (int(round(float(np.mean(used_widths)))) if used_widths else 0)
    )
    return {
        "n_matched_instances": len(full_ious),
        "boundary_width": rep_bw,
        "mean_mask_iou": mean_full,
        "mean_boundary_iou": mean_b,
        "mean_interior_iou": mean_i,
        "mean_boundary_interior_gap": gap,
        "has_interior": has_interior,
    }
