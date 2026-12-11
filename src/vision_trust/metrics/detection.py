"""COCO-style detection metrics for vision-trust.

Definitions follow the COCO evaluation protocol:

- IoU thresholds 0.50:0.05:0.95 (10 thresholds) for `mAP`.
- Predictions are matched to ground truth greedily, highest score first.
- Each ground-truth box can be matched at most once.
- Classes are evaluated independently, then averaged (`macro`).
- `mAP50` uses only the 0.50 threshold.

Unmatched predictions are false positives; unmatched ground truth is a false
negative. A class with no ground truth is excluded from the macro average.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

COCO_IOU_THRESHOLDS: tuple[float, ...] = (
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
)


@dataclass(frozen=True)
class DetectionMetrics:
    """Aggregate detection metrics."""

    map: float
    map50: float
    per_class_ap: dict[int, float] = field(default_factory=dict)
    per_class_ap50: dict[int, float] = field(default_factory=dict)
    n_ground_truth: int = 0
    n_predictions: int = 0
    n_images: int = 0
    iou_thresholds: tuple[float, ...] = COCO_IOU_THRESHOLDS

    def to_dict(self) -> dict[str, object]:
        return {
            "map": self.map,
            "map50": self.map50,
            "per_class_ap": {str(k): v for k, v in self.per_class_ap.items()},
            "per_class_ap50": {str(k): v for k, v in self.per_class_ap50.items()},
            "n_ground_truth": self.n_ground_truth,
            "n_predictions": self.n_predictions,
            "n_images": self.n_images,
            "iou_thresholds": list(self.iou_thresholds),
        }


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU between one box and an array of boxes, all in xyxy pixel coords."""
    if boxes.size == 0:
        return np.zeros(0, dtype=float)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_box = max(float(box[2] - box[0]), 0.0) * max(float(box[3] - box[1]), 0.0)
    areas = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(
        boxes[:, 3] - boxes[:, 1], 0, None
    )
    union = area_box + areas - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou.astype(float)


def _validate_boxes(boxes: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(boxes, dtype=float)
    if array.size == 0:
        return array.reshape(0, 4)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError(f"{name} must have shape [N, 4], got {tuple(array.shape)}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(array[:, 2] < array[:, 0]) or np.any(array[:, 3] < array[:, 1]):
        raise ValueError(
            f"{name} contains invalid xyxy coordinates (x2 < x1 or y2 < y1); "
            "did you pass xywh?"
        )
    return array


@dataclass
class _ImageTargets:
    boxes: np.ndarray
    labels: np.ndarray
    used: np.ndarray


def _average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """101-point interpolated AP, matching COCO semantics."""
    if recall.size == 0:
        return 0.0
    recall_points = np.linspace(0.0, 1.0, 101)
    interpolated = []
    for point in recall_points:
        candidates = precision[recall >= point]
        interpolated.append(float(candidates.max()) if candidates.size else 0.0)
    return float(np.mean(interpolated))


def compute_detection_metrics(
    predictions: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ground_truths: list[tuple[np.ndarray, np.ndarray]],
    iou_thresholds: tuple[float, ...] = COCO_IOU_THRESHOLDS,
) -> DetectionMetrics:
    """Compute COCO-style mAP.

    Args:
        predictions: per-image `(boxes, scores, labels)`.
        ground_truths: per-image `(boxes, labels)`.
        iou_thresholds: IoU thresholds to average over.

    Returns:
        `DetectionMetrics` with macro-averaged AP across classes that appear in
        the ground truth.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError(
            "predictions and ground_truths must have the same length, "
            f"got {len(predictions)} and {len(ground_truths)}"
        )

    prepared_preds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    targets: list[_ImageTargets] = []
    for (boxes, scores, labels), (gt_boxes, gt_labels) in zip(
        predictions, ground_truths, strict=True
    ):
        p_boxes = _validate_boxes(boxes, "prediction boxes")
        scores_arr = np.asarray(scores, dtype=float).reshape(-1)
        if not np.all(np.isfinite(scores_arr)):
            raise ValueError("prediction scores must contain only finite values")
        labels_arr = np.asarray(labels).reshape(-1)
        if not (len(p_boxes) == len(scores_arr) == len(labels_arr)):
            raise ValueError(
                "prediction boxes, scores, and labels must have equal length"
            )
        order = np.argsort(-scores_arr, kind="stable")
        prepared_preds.append((p_boxes[order], scores_arr[order], labels_arr[order]))

        g_boxes = _validate_boxes(gt_boxes, "ground-truth boxes")
        g_labels = np.asarray(gt_labels).reshape(-1)
        if len(g_boxes) != len(g_labels):
            raise ValueError("ground-truth boxes and labels must have equal length")
        targets.append(
            _ImageTargets(
                boxes=g_boxes,
                labels=g_labels,
                used=np.zeros(len(g_boxes), dtype=bool),
            )
        )

    classes = sorted({int(label) for target in targets for label in target.labels})
    n_gt = int(sum(len(target.labels) for target in targets))
    n_pred = int(sum(len(pred[1]) for pred in prepared_preds))
    if not classes or n_pred == 0:
        return DetectionMetrics(
            map=0.0,
            map50=0.0,
            per_class_ap={cls: 0.0 for cls in classes},
            per_class_ap50={cls: 0.0 for cls in classes},
            n_ground_truth=n_gt,
            n_predictions=n_pred,
            n_images=len(predictions),
            iou_thresholds=iou_thresholds,
        )

    per_class_ap: dict[int, float] = {}
    per_class_ap50: dict[int, float] = {}

    for cls in classes:
        gt_per_image = [target.labels == cls for target in targets]
        n_cls_gt = int(sum(int(mask.sum()) for mask in gt_per_image))
        if n_cls_gt == 0:
            continue

        # Collect class predictions with their source image.
        entries: list[tuple[float, int, int]] = []
        for img_index, (_boxes, scores, labels) in enumerate(prepared_preds):
            for box_index in np.where(labels == cls)[0]:
                entries.append((float(scores[box_index]), img_index, int(box_index)))
        entries.sort(key=lambda item: -item[0])

        ap_by_threshold: list[float] = []
        for threshold in iou_thresholds:
            # Reset matching state per threshold.
            used = [np.zeros(len(t.labels), dtype=bool) for t in targets]
            true_positives = np.zeros(len(entries), dtype=float)
            false_positives = np.zeros(len(entries), dtype=float)
            for entry_index, (_, img_index, box_index) in enumerate(entries):
                pred_boxes, _, _ = prepared_preds[img_index]
                target = targets[img_index]
                cls_mask = gt_per_image[img_index]
                if not cls_mask.any():
                    false_positives[entry_index] = 1.0
                    continue
                candidate_idx = np.where(cls_mask)[0]
                ious = box_iou(pred_boxes[box_index], target.boxes[candidate_idx])
                best_local = int(np.argmax(ious)) if ious.size else -1
                best_iou = float(ious[best_local]) if ious.size else 0.0
                gt_index = int(candidate_idx[best_local]) if best_local >= 0 else -1
                if (
                    gt_index >= 0
                    and best_iou >= threshold
                    and not used[img_index][gt_index]
                ):
                    true_positives[entry_index] = 1.0
                    used[img_index][gt_index] = True
                else:
                    false_positives[entry_index] = 1.0

            tp_cum = np.cumsum(true_positives)
            fp_cum = np.cumsum(false_positives)
            recall = tp_cum / n_cls_gt
            precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
            ap_by_threshold.append(_average_precision(recall, precision))

        per_class_ap[cls] = float(np.mean(ap_by_threshold))
        # AP50 is the entry for threshold 0.50 if present, else the first.
        if 0.50 in iou_thresholds:
            per_class_ap50[cls] = ap_by_threshold[list(iou_thresholds).index(0.50)]
        else:
            per_class_ap50[cls] = ap_by_threshold[0]

    if not per_class_ap:
        return DetectionMetrics(
            map=0.0,
            map50=0.0,
            n_ground_truth=n_gt,
            n_predictions=n_pred,
            n_images=len(predictions),
            iou_thresholds=iou_thresholds,
        )

    return DetectionMetrics(
        map=float(np.mean(list(per_class_ap.values()))),
        map50=float(np.mean(list(per_class_ap50.values()))),
        per_class_ap=per_class_ap,
        per_class_ap50=per_class_ap50,
        n_ground_truth=n_gt,
        n_predictions=n_pred,
        n_images=len(predictions),
        iou_thresholds=iou_thresholds,
    )
