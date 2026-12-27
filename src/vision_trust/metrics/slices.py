"""Slice and failure analysis across classification, detection, and segmentation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from vision_trust.core.types import (
    DetectionInput,
    DetectionPrediction,
    SegmentationInput,
    SegmentationPrediction,
)
from vision_trust.metrics.calibration import compute_calibration_metrics
from vision_trust.metrics.detection import box_iou, compute_detection_metrics
from vision_trust.metrics.segmentation import compute_segmentation_metrics
from vision_trust.metrics.uncertainty import MIN_RELIABLE_SAMPLES, proportion_estimate

_COCO_SIZE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("small", 0.0, 1024.0),
    ("medium", 1024.0, 9216.0),
    ("large", 9216.0, float("inf")),
)

_TIDE_ERROR_KEYS: tuple[str, ...] = ("cls", "loc", "both", "dupe", "bkg", "miss")


def _resolve_class_name(
    class_id: int,
    class_names: dict[int, str] | Sequence[str] | None,
) -> str:
    if isinstance(class_names, dict):
        return str(class_names.get(class_id, class_id))
    if class_names is not None and 0 <= class_id < len(class_names):
        return str(class_names[class_id])
    return str(class_id)


def compute_classification_slices(
    probs: np.ndarray,
    targets: np.ndarray,
    sample_ids: Sequence[str],
    *,
    class_names: dict[int, str] | Sequence[str] | None = None,
    metadata: Sequence[dict[str, Any]] | None = None,
    slice_keys: Sequence[str] | None = None,
    top_k_failures: int = 8,
    n_bins: int = 10,
    ci_level: float = 0.95,
) -> dict[str, Any]:
    """Compute per-class, confusion-pair, metadata slice, and failure breakdown."""
    probs_arr = np.asarray(probs, dtype=float)
    targets_arr = np.asarray(targets, dtype=int).reshape(-1)
    n_total = len(targets_arr)
    if probs_arr.ndim != 2 or len(probs_arr) != n_total:
        raise ValueError(
            "probs must have shape [N, C] matching targets length, "
            f"got {probs_arr.shape} and {n_total}"
        )
    if len(sample_ids) != n_total:
        raise ValueError("sample_ids length must match targets length")

    valid_idx = np.where(targets_arr >= 0)[0]
    if len(valid_idx) == 0:
        return {
            "task": "classification",
            "per_class": {},
            "confusion_pairs": [],
            "worst_samples": [],
            "metadata_slices": {},
            "highlights": {
                "n_labeled": 0,
                "n_errors": 0,
                "high_confidence_error_count": 0,
                "high_confidence_error_rate": 0.0,
            },
        }

    pred_labels = np.argmax(probs_arr, axis=1)
    confidences = np.max(probs_arr, axis=1)

    valid_targets = targets_arr[valid_idx]
    valid_preds = pred_labels[valid_idx]
    valid_confs = confidences[valid_idx]
    valid_probs = probs_arr[valid_idx]

    classes = sorted({int(c) for c in np.unique(valid_targets)})
    per_class: dict[str, dict[str, Any]] = {}
    for cls_id in classes:
        name = _resolve_class_name(cls_id, class_names)
        cls_mask = valid_targets == cls_id
        pred_cls_mask = valid_preds == cls_id
        n_cls = int(cls_mask.sum())
        tp = int((cls_mask & pred_cls_mask).sum())
        n_pred_cls = int(pred_cls_mask.sum())
        acc_est = proportion_estimate(
            tp, n_cls, level=ci_level, label=f"class_{name}_accuracy"
        )
        cls_cal = compute_calibration_metrics(
            valid_probs[cls_mask], valid_targets[cls_mask], n_bins=n_bins
        )
        per_class[name] = {
            "class_id": cls_id,
            "n": n_cls,
            "correct": tp,
            "accuracy": tp / n_cls,
            "accuracy_estimate": acc_est.to_dict(),
            "precision": tp / n_pred_cls if n_pred_cls > 0 else 0.0,
            "recall": tp / n_cls,
            "avg_confidence": float(valid_confs[cls_mask].mean()),
            "ece": cls_cal.ece,
            "underpowered": acc_est.underpowered,
        }

    # Confusion pairs sorted descending by count.
    pair_counts: dict[tuple[int, int], int] = {}
    class_totals: dict[int, int] = {}
    for t_val, p_val in zip(valid_targets, valid_preds, strict=True):
        t_int, p_int = int(t_val), int(p_val)
        class_totals[t_int] = class_totals.get(t_int, 0) + 1
        if t_int != p_int:
            pair_counts[(t_int, p_int)] = pair_counts.get((t_int, p_int), 0) + 1

    confusion_pairs = [
        {
            "true_class": _resolve_class_name(t_cls, class_names),
            "pred_class": _resolve_class_name(p_cls, class_names),
            "count": cnt,
            "rate": cnt / max(class_totals.get(t_cls, 1), 1),
        }
        for (t_cls, p_cls), cnt in sorted(
            pair_counts.items(), key=lambda item: (-item[1], item[0])
        )[:10]
    ]

    # Top-K highest-confidence misclassifications.
    error_indices = [
        int(idx) for idx in valid_idx if int(pred_labels[idx]) != int(targets_arr[idx])
    ]
    error_indices.sort(key=lambda idx: (-float(confidences[idx]), str(sample_ids[idx])))
    worst_samples: list[dict[str, Any]] = []
    for idx in error_indices[: max(0, top_k_failures)]:
        t_lbl = int(targets_arr[idx])
        p_lbl = int(pred_labels[idx])
        true_prob = (
            float(probs_arr[idx, t_lbl]) if 0 <= t_lbl < probs_arr.shape[1] else 0.0
        )
        worst_samples.append(
            {
                "sample_id": str(sample_ids[idx]),
                "index": idx,
                "true_label": t_lbl,
                "true_name": _resolve_class_name(t_lbl, class_names),
                "pred_label": p_lbl,
                "pred_name": _resolve_class_name(p_lbl, class_names),
                "confidence": float(confidences[idx]),
                "true_prob": true_prob,
            }
        )

    # Custom metadata slices.
    metadata_slices: dict[str, dict[str, dict[str, Any]]] = {}
    if metadata is not None and slice_keys:
        if len(metadata) != n_total:
            raise ValueError("metadata length must match targets length")
        for key in slice_keys:
            groups: dict[str, list[int]] = {}
            for raw_idx in valid_idx:
                meta = metadata[int(raw_idx)]
                if isinstance(meta, dict) and key in meta and meta[key] is not None:
                    val = str(meta[key])
                    groups.setdefault(val, []).append(int(raw_idx))
            if not groups:
                continue
            key_slices: dict[str, dict[str, Any]] = {}
            for group_val, idxs in sorted(groups.items()):
                idx_arr = np.asarray(idxs, dtype=int)
                g_correct = int((pred_labels[idx_arr] == targets_arr[idx_arr]).sum())
                g_n = len(idx_arr)
                est = proportion_estimate(
                    g_correct, g_n, level=ci_level, label=f"slice_{key}_{group_val}"
                )
                g_cal = compute_calibration_metrics(
                    probs_arr[idx_arr], targets_arr[idx_arr], n_bins=n_bins
                )
                key_slices[group_val] = {
                    "n": g_n,
                    "correct": g_correct,
                    "accuracy": g_correct / g_n,
                    "accuracy_estimate": est.to_dict(),
                    "avg_confidence": float(confidences[idx_arr].mean()),
                    "ece": g_cal.ece,
                    "underpowered": est.underpowered,
                }
            metadata_slices[key] = key_slices

    n_labeled = len(valid_idx)
    n_errors = len(error_indices)
    high_conf_err = sum(1 for idx in error_indices if float(confidences[idx]) >= 0.8)
    highlights: dict[str, Any] = {
        "n_labeled": n_labeled,
        "n_errors": n_errors,
        "high_confidence_error_count": high_conf_err,
        "high_confidence_error_rate": high_conf_err / max(n_labeled, 1),
    }
    if per_class:
        worst_name, worst_info = min(
            per_class.items(), key=lambda item: float(item[1]["accuracy"])
        )
        best_name, best_info = max(
            per_class.items(), key=lambda item: float(item[1]["accuracy"])
        )
        highlights["worst_class"] = {
            "name": worst_name,
            "accuracy": worst_info["accuracy"],
            "n": worst_info["n"],
        }
        highlights["best_class"] = {
            "name": best_name,
            "accuracy": best_info["accuracy"],
            "n": best_info["n"],
        }

    return {
        "task": "classification",
        "per_class": per_class,
        "confusion_pairs": confusion_pairs,
        "worst_samples": worst_samples,
        "metadata_slices": metadata_slices,
        "highlights": highlights,
    }


def _box_areas(boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros(0, dtype=float)
    widths = np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None)
    heights = np.clip(boxes[:, 3] - boxes[:, 1], 0.0, None)
    return np.asarray(widths * heights, dtype=float)


def _extract_gt(target: DetectionInput) -> tuple[np.ndarray, np.ndarray]:
    gt_boxes = (
        np.asarray(target.boxes, dtype=float).reshape(-1, 4)
        if target.boxes is not None and len(target.boxes) > 0
        else np.zeros((0, 4), dtype=float)
    )
    gt_labels = (
        np.asarray(target.labels, dtype=int).reshape(-1)
        if target.labels is not None and len(target.labels) > 0
        else np.zeros(0, dtype=int)
    )
    return gt_boxes, gt_labels


def _match_image_greedy(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_labels: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    iou_threshold: float,
) -> tuple[int, int, int]:
    """Return (tp, fp, fn) for one image using highest-score greedy matching."""
    n_pred = len(pred_scores)
    n_gt = len(gt_labels)
    if n_pred == 0:
        return 0, 0, n_gt
    order = np.argsort(-pred_scores, kind="stable")
    used = np.zeros(n_gt, dtype=bool)
    tp = 0
    fp = 0
    for idx in order:
        cls_id = int(pred_labels[idx])
        cand = np.where((gt_labels == cls_id) & (~used))[0]
        if len(cand) > 0:
            ious = box_iou(pred_boxes[idx], gt_boxes[cand])
            best_local = int(np.argmax(ious))
            if float(ious[best_local]) >= iou_threshold:
                used[int(cand[best_local])] = True
                tp += 1
                continue
        fp += 1
    fn = int((~used).sum())
    return tp, fp, fn


def _filter_bucket_predictions(
    p_b: np.ndarray,
    p_s: np.ndarray,
    p_l: np.ndarray,
    gt_b: np.ndarray,
    gt_l: np.ndarray,
    lo: float,
    hi: float,
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter predictions for a COCO area bucket [lo, hi)."""
    if len(p_s) == 0:
        return p_b, p_s, p_l
    gt_areas = _box_areas(gt_b)
    gt_in = (gt_areas >= lo) & (gt_areas < hi)
    p_areas = _box_areas(p_b)
    p_in = (p_areas >= lo) & (p_areas < hi)

    order = np.argsort(-p_s, kind="stable")
    used_in = np.zeros(len(gt_b), dtype=bool)
    keep_mask = np.zeros(len(p_s), dtype=bool)

    for idx in order:
        cls_id = int(p_l[idx])
        in_cands = np.where((gt_l == cls_id) & gt_in & (~used_in))[0]
        if len(in_cands) > 0:
            ious = box_iou(p_b[idx], gt_b[in_cands])
            best_local = int(np.argmax(ious))
            if float(ious[best_local]) >= iou_threshold:
                used_in[int(in_cands[best_local])] = True
                keep_mask[idx] = True
                continue

        out_cands = np.where((gt_l == cls_id) & (~gt_in))[0]
        if len(out_cands) > 0:
            ious_out = box_iou(p_b[idx], gt_b[out_cands])
            if float(np.max(ious_out)) >= iou_threshold:
                # Matched an out-of-bucket GT: ignore for this bucket.
                continue

        if p_in[idx]:
            keep_mask[idx] = True

    return p_b[keep_mask], p_s[keep_mask], p_l[keep_mask]


def compute_detection_slices(
    predictions: Sequence[DetectionPrediction],
    targets: Sequence[DetectionInput],
    *,
    class_names: dict[int, str] | None = None,
    iou_threshold: float = 0.5,
    background_iou: float = 0.1,
    score_threshold: float = 0.25,
    slice_keys: Sequence[str] | None = None,
    top_k_failures: int = 8,
    ci_level: float = 0.95,
) -> dict[str, Any]:
    """Compute COCO size buckets, TIDE error taxonomy, worst images, and slices."""
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have equal length")

    # 1. COCO size buckets.
    size_buckets: dict[str, dict[str, Any]] = {}
    for bucket_name, lo, hi in _COCO_SIZE_BUCKETS:
        b_preds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        b_gts: list[tuple[np.ndarray, np.ndarray]] = []
        tp_sum = 0
        fp_sum = 0
        fn_sum = 0
        n_gt_total = 0
        n_pred_total = 0
        for pred, target in zip(predictions, targets, strict=True):
            gt_b, gt_l = _extract_gt(target)
            gt_areas = _box_areas(gt_b)
            gt_mask = (gt_areas >= lo) & (gt_areas < hi)
            sub_gt_b, sub_gt_l = gt_b[gt_mask], gt_l[gt_mask]

            p_b = np.asarray(pred.boxes, dtype=float).reshape(-1, 4)
            p_s = np.asarray(pred.scores, dtype=float).reshape(-1)
            p_l = np.asarray(pred.labels, dtype=int).reshape(-1)
            p_areas = _box_areas(p_b)
            p_mask = (p_areas >= lo) & (p_areas < hi)
            n_pred_total += int(p_mask.sum())
            n_gt_total += len(sub_gt_b)

            ap_p_b, ap_p_s, ap_p_l = _filter_bucket_predictions(
                p_b, p_s, p_l, gt_b, gt_l, lo, hi, 0.50
            )
            b_preds.append((ap_p_b, ap_p_s, ap_p_l))
            b_gts.append((sub_gt_b, sub_gt_l))

            # For bucket precision/recall use score_threshold-filtered predictions.
            keep = p_s >= score_threshold
            f_p_b, f_p_s, f_p_l = _filter_bucket_predictions(
                p_b[keep], p_s[keep], p_l[keep], gt_b, gt_l, lo, hi, iou_threshold
            )
            tp, fp, fn = _match_image_greedy(
                f_p_b,
                f_p_s,
                f_p_l,
                sub_gt_b,
                sub_gt_l,
                iou_threshold,
            )
            tp_sum += tp
            fp_sum += fp
            fn_sum += fn

        ap50 = (
            compute_detection_metrics(b_preds, b_gts, iou_thresholds=(0.50,)).map50
            if n_gt_total > 0
            else 0.0
        )
        prec_denom = tp_sum + fp_sum
        precision = tp_sum / prec_denom if prec_denom > 0 else 0.0
        recall = tp_sum / n_gt_total if n_gt_total > 0 else 0.0
        size_buckets[bucket_name] = {
            "n_gt": n_gt_total,
            "n_pred": n_pred_total,
            "tp": tp_sum,
            "fp": fp_sum,
            "fn": fn_sum,
            "precision": precision,
            "precision_estimate": (
                proportion_estimate(
                    tp_sum, prec_denom, level=ci_level, label=f"{bucket_name}_precision"
                ).to_dict()
                if prec_denom > 0
                else None
            ),
            "recall": recall,
            "recall_estimate": (
                proportion_estimate(
                    tp_sum, n_gt_total, level=ci_level, label=f"{bucket_name}_recall"
                ).to_dict()
                if n_gt_total > 0
                else None
            ),
            "ap50": ap50,
            "underpowered": n_gt_total < MIN_RELIABLE_SAMPLES,
        }

    # 2. TIDE error taxonomy + per-image worst samples.
    counts: dict[str, int] = {
        "correct": 0,
        "cls": 0,
        "loc": 0,
        "both": 0,
        "dupe": 0,
        "bkg": 0,
        "miss": 0,
    }
    per_image_rows: list[dict[str, Any]] = []
    empty_images = 0
    empty_images_with_fp = 0
    empty_total_fps = 0
    for img_idx, (pred, target) in enumerate(zip(predictions, targets, strict=True)):
        gt_b, gt_l = _extract_gt(target)
        p_b = np.asarray(pred.boxes, dtype=float).reshape(-1, 4)
        p_s = np.asarray(pred.scores, dtype=float).reshape(-1)
        p_l = np.asarray(pred.labels, dtype=int).reshape(-1)

        keep = p_s >= score_threshold
        p_b, p_s, p_l = p_b[keep], p_s[keep], p_l[keep]
        order = np.argsort(-p_s, kind="stable")

        used = np.zeros(len(gt_b), dtype=bool)
        blamed = np.zeros(len(gt_b), dtype=bool)
        img_tp = 0
        img_fp = 0
        for idx in order:
            p_cls = int(p_l[idx])
            if len(gt_b) == 0:
                counts["bkg"] += 1
                img_fp += 1
                continue

            ious = box_iou(p_b[idx], gt_b)
            same_unmatched = np.where((gt_l == p_cls) & (~used))[0]
            if len(same_unmatched) > 0:
                best_local = int(np.argmax(ious[same_unmatched]))
                best_gt = int(same_unmatched[best_local])
                if float(ious[best_gt]) >= iou_threshold:
                    used[best_gt] = True
                    counts["correct"] += 1
                    img_tp += 1
                    continue

            img_fp += 1
            same_cls = np.where(gt_l == p_cls)[0]
            if len(same_cls) > 0 and float(ious[same_cls].max()) >= iou_threshold:
                counts["dupe"] += 1
                continue

            best_gt = int(np.argmax(ious))
            max_iou = float(ious[best_gt])
            if max_iou >= iou_threshold:
                counts["cls"] += 1
                blamed[best_gt] = True
            elif len(same_cls) > 0 and float(ious[same_cls].max()) >= background_iou:
                best_same = int(same_cls[int(np.argmax(ious[same_cls]))])
                counts["loc"] += 1
                blamed[best_same] = True
            elif max_iou >= background_iou:
                counts["both"] += 1
                blamed[best_gt] = True
            else:
                counts["bkg"] += 1

        img_fn = int((~used).sum())
        counts["miss"] += int((~(used | blamed)).sum())
        if len(gt_b) == 0:
            empty_images += 1
            if img_fp > 0:
                empty_images_with_fp += 1
                empty_total_fps += img_fp
        f1 = (
            2.0 * img_tp / (2.0 * img_tp + img_fp + img_fn)
            if (2 * img_tp + img_fp + img_fn) > 0
            else 1.0
        )
        per_image_rows.append(
            {
                "sample_id": str(target.sample_id),
                "index": img_idx,
                "tp": img_tp,
                "fp": img_fp,
                "fn": img_fn,
                "f1": float(f1),
                "n_gt": len(gt_b),
                "n_pred": len(p_b),
            }
        )

    total_errors = sum(counts[k] for k in _TIDE_ERROR_KEYS)
    error_fractions = {k: counts[k] / max(total_errors, 1) for k in _TIDE_ERROR_KEYS}
    dominant_error = (
        max(_TIDE_ERROR_KEYS, key=lambda k: counts[k]) if total_errors > 0 else "none"
    )
    rows_by_index = {row["index"]: row for row in per_image_rows}
    per_image_rows.sort(
        key=lambda row: (row["f1"], -(row["fp"] + row["fn"]), row["sample_id"])
    )
    worst_samples = per_image_rows[: max(0, top_k_failures)]

    # 3. Custom metadata slices.
    metadata_slices: dict[str, dict[str, dict[str, Any]]] = {}
    if slice_keys:
        for key in slice_keys:
            groups: dict[str, list[int]] = {}
            for idx, target in enumerate(targets):
                meta = target.metadata
                if isinstance(meta, dict) and key in meta and meta[key] is not None:
                    groups.setdefault(str(meta[key]), []).append(idx)
            if not groups:
                continue
            key_slices: dict[str, dict[str, Any]] = {}
            for group_val, idxs in sorted(groups.items()):
                sub_preds = [
                    (
                        np.asarray(predictions[i].boxes, dtype=float).reshape(-1, 4),
                        np.asarray(predictions[i].scores, dtype=float).reshape(-1),
                        np.asarray(predictions[i].labels, dtype=int).reshape(-1),
                    )
                    for i in idxs
                ]
                sub_gts = [_extract_gt(targets[i]) for i in idxs]
                m = compute_detection_metrics(
                    sub_preds, sub_gts, iou_thresholds=(0.50,)
                )
                tp_g = sum(rows_by_index[i]["tp"] for i in idxs)
                fp_g = sum(rows_by_index[i]["fp"] for i in idxs)
                fn_g = sum(rows_by_index[i]["fn"] for i in idxs)
                key_slices[group_val] = {
                    "n_images": len(idxs),
                    "map50": m.map50,
                    "precision": tp_g / (tp_g + fp_g) if (tp_g + fp_g) > 0 else 0.0,
                    "recall": tp_g / (tp_g + fn_g) if (tp_g + fn_g) > 0 else 0.0,
                    "underpowered": len(idxs) < MIN_RELIABLE_SAMPLES,
                }
            metadata_slices[key] = key_slices

    return {
        "task": "detection",
        "size_buckets": size_buckets,
        "error_taxonomy": {
            "counts": counts,
            "total_errors": total_errors,
            "error_fractions": error_fractions,
            "dominant_error": dominant_error,
            "iou_threshold": iou_threshold,
            "background_iou": background_iou,
            "score_threshold": score_threshold,
        },
        "empty_targets": {
            "n_empty_images": empty_images,
            "n_nonempty_images": len(targets) - empty_images,
            "n_images_with_fp": empty_images_with_fp,
            "empty_fp_rate": (
                empty_images_with_fp / empty_images if empty_images > 0 else 0.0
            ),
            "total_empty_fps": empty_total_fps,
            "mean_fps_per_empty_image": (
                empty_total_fps / empty_images if empty_images > 0 else 0.0
            ),
            "score_threshold": score_threshold,
        },
        "worst_samples": worst_samples,
        "metadata_slices": metadata_slices,
        "class_names": (
            {str(k): v for k, v in class_names.items()} if class_names else {}
        ),
    }


def _compute_boundary_mask(gt: np.ndarray, ignore_index: int, width: int) -> np.ndarray:
    """Return boolean mask of valid pixels within `width` of a different valid class."""
    valid = gt != ignore_index
    boundary = np.zeros_like(valid, dtype=bool)
    if width <= 0 or not valid.any():
        return boundary
    h, w = gt.shape
    for dy in range(-width, width + 1):
        for dx in range(-width, width + 1):
            if dy == 0 and dx == 0:
                continue
            y0_a = max(0, -dy)
            y1_a = h - max(0, dy)
            x0_a = max(0, -dx)
            x1_a = w - max(0, dx)
            y0_b = max(0, dy)
            y1_b = h - max(0, -dy)
            x0_b = max(0, dx)
            x1_b = w - max(0, -dx)
            if y1_a <= y0_a or x1_a <= x0_a:
                continue
            diff = (
                valid[y0_a:y1_a, x0_a:x1_a]
                & valid[y0_b:y1_b, x0_b:x1_b]
                & (gt[y0_a:y1_a, x0_a:x1_a] != gt[y0_b:y1_b, x0_b:x1_b])
            )
            boundary[y0_a:y1_a, x0_a:x1_a] |= diff
    return boundary


def _region_iou_stats(
    preds: Sequence[np.ndarray],
    gts: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
) -> tuple[float, float, int]:
    """Compute (miou, pixel_accuracy, n_pixels) restricted to boolean `masks`."""
    inter: dict[int, int] = {}
    union: dict[int, int] = {}
    correct = 0
    total = 0
    for pred, gt, mask in zip(preds, gts, masks, strict=True):
        if not mask.any():
            continue
        p = pred[mask]
        g = gt[mask]
        total += int(mask.sum())
        correct += int((p == g).sum())
        for cls in np.unique(np.concatenate([p, g])):
            cid = int(cls)
            pm = p == cid
            gm = g == cid
            iv = int((pm & gm).sum())
            pa = int(pm.sum())
            ga = int(gm.sum())
            inter[cid] = inter.get(cid, 0) + iv
            union[cid] = union.get(cid, 0) + (pa + ga - iv)
    if total == 0:
        return 0.0, 0.0, 0
    ious = [inter[c] / u for c, u in union.items() if u > 0]
    miou = float(np.mean(ious)) if ious else 0.0
    return miou, correct / total, total


def compute_segmentation_slices(
    predictions: Sequence[SegmentationPrediction],
    targets: Sequence[SegmentationInput],
    *,
    class_names: dict[int, str] | None = None,
    ignore_index: int = 255,
    boundary_width: int = 2,
    slice_keys: Sequence[str] | None = None,
    top_k_failures: int = 8,
    ci_level: float = 0.95,
) -> dict[str, Any]:
    """Compute per-class IoU/Dice, boundary-vs-interior, worst images, and slices."""
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have equal length")

    del ci_level  # Reserved for API parity across slice helpers.

    inter: dict[int, int] = {}
    union: dict[int, int] = {}
    pred_area: dict[int, int] = {}
    gt_area: dict[int, int] = {}
    support_images: dict[int, int] = {}

    valid_preds: list[np.ndarray] = []
    valid_gts: list[np.ndarray] = []
    boundary_masks: list[np.ndarray] = []
    interior_masks: list[np.ndarray] = []
    per_image_rows: list[dict[str, Any]] = []
    empty_images = 0
    empty_images_with_fp = 0
    empty_fp_fractions: list[float] = []
    nonempty_images = 0

    for img_idx, (pred, target) in enumerate(zip(predictions, targets, strict=True)):
        if target.mask is None:
            continue
        p_mask = np.asarray(pred.semantic_mask)
        g_mask = np.asarray(target.mask)
        if p_mask.shape != g_mask.shape:
            raise ValueError(
                "prediction and target mask shapes must match, got "
                f"{p_mask.shape} and {g_mask.shape}"
            )
        valid = g_mask != ignore_index
        b_mask = _compute_boundary_mask(g_mask, ignore_index, boundary_width)
        i_mask = valid & (~b_mask)
        valid_preds.append(p_mask)
        valid_gts.append(g_mask)
        boundary_masks.append(b_mask)
        interior_masks.append(i_mask)

        img_metrics = compute_segmentation_metrics(
            [p_mask], [g_mask], ignore_index=ignore_index
        )
        per_image_rows.append(
            {
                "sample_id": str(target.sample_id),
                "index": img_idx,
                "miou": img_metrics.miou,
                "pixel_accuracy": img_metrics.pixel_accuracy,
                "error_rate": 1.0 - img_metrics.pixel_accuracy,
                "n_pixels": img_metrics.n_pixels,
            }
        )

        if not valid.any():
            continue
        p_v = p_mask[valid]
        g_v = g_mask[valid]
        if not bool((g_v > 0).any()):
            empty_images += 1
            fp_pix = int((p_v > 0).sum())
            if fp_pix > 0:
                empty_images_with_fp += 1
            empty_fp_fractions.append(fp_pix / max(int(valid.sum()), 1))
        else:
            nonempty_images += 1
        for cls in np.unique(np.concatenate([p_v, g_v])):
            cid = int(cls)
            pm = p_v == cid
            gm = g_v == cid
            iv = int((pm & gm).sum())
            pa = int(pm.sum())
            ga = int(gm.sum())
            inter[cid] = inter.get(cid, 0) + iv
            pred_area[cid] = pred_area.get(cid, 0) + pa
            gt_area[cid] = gt_area.get(cid, 0) + ga
            union[cid] = union.get(cid, 0) + (pa + ga - iv)
            if ga > 0:
                support_images[cid] = support_images.get(cid, 0) + 1

    per_class: dict[str, dict[str, Any]] = {}
    for cid in sorted(union):
        u = union[cid]
        if u == 0:
            continue
        name = _resolve_class_name(cid, class_names)
        iv = inter[cid]
        pa = pred_area[cid]
        ga = gt_area[cid]
        dice_denom = pa + ga
        per_class[name] = {
            "class_id": cid,
            "name": name,
            "iou": iv / u,
            "dice": (2.0 * iv / dice_denom) if dice_denom > 0 else 0.0,
            "precision": (iv / pa) if pa > 0 else 0.0,
            "recall": (iv / ga) if ga > 0 else 0.0,
            "gt_pixels": ga,
            "pred_pixels": pa,
            "support_images": support_images.get(cid, 0),
        }

    b_miou, b_acc, b_pixels = _region_iou_stats(valid_preds, valid_gts, boundary_masks)
    i_miou, i_acc, i_pixels = _region_iou_stats(valid_preds, valid_gts, interior_masks)
    total_valid_pixels = b_pixels + i_pixels
    has_boundaries = b_pixels > 0
    if not has_boundaries:
        b_miou = i_miou
        b_acc = i_acc
    boundary_vs_interior = {
        "boundary_width": boundary_width,
        "boundary_accuracy": b_acc,
        "interior_accuracy": i_acc,
        "boundary_miou": b_miou,
        "interior_miou": i_miou,
        "boundary_pixel_fraction": (
            b_pixels / total_valid_pixels if total_valid_pixels > 0 else 0.0
        ),
        "boundary_interior_gap": (i_miou - b_miou) if has_boundaries else 0.0,
        "has_boundaries": has_boundaries,
        "boundary_pixels": b_pixels,
        "interior_pixels": i_pixels,
    }

    per_image_rows.sort(
        key=lambda row: (row["miou"], -row["error_rate"], row["sample_id"])
    )
    worst_samples = per_image_rows[: max(0, top_k_failures)]

    metadata_slices: dict[str, dict[str, dict[str, Any]]] = {}
    if slice_keys:
        for key in slice_keys:
            groups: dict[str, list[int]] = {}
            for idx, target in enumerate(targets):
                if target.mask is None:
                    continue
                meta = target.metadata
                if isinstance(meta, dict) and key in meta and meta[key] is not None:
                    groups.setdefault(str(meta[key]), []).append(idx)
            if not groups:
                continue
            key_slices: dict[str, dict[str, Any]] = {}
            for group_val, idxs in sorted(groups.items()):
                sub_p = [np.asarray(predictions[i].semantic_mask) for i in idxs]
                sub_g = [np.asarray(targets[i].mask) for i in idxs]
                m = compute_segmentation_metrics(
                    sub_p, sub_g, ignore_index=ignore_index
                )
                key_slices[group_val] = {
                    "n_images": len(idxs),
                    "miou": m.miou,
                    "pixel_accuracy": m.pixel_accuracy,
                    "underpowered": len(idxs) < MIN_RELIABLE_SAMPLES,
                }
            metadata_slices[key] = key_slices

    return {
        "task": "segmentation",
        "per_class": per_class,
        "boundary_vs_interior": boundary_vs_interior,
        "empty_targets": {
            "n_empty_images": empty_images,
            "n_nonempty_images": nonempty_images,
            "n_images_with_fp": empty_images_with_fp,
            "empty_fp_rate": (
                empty_images_with_fp / empty_images if empty_images > 0 else 0.0
            ),
            "mean_fp_pixel_fraction": (
                float(np.mean(empty_fp_fractions)) if empty_fp_fractions else 0.0
            ),
        },
        "worst_samples": worst_samples,
        "metadata_slices": metadata_slices,
    }
