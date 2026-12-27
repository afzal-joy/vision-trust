"""Detection calibration, score scaling, OOD, and abstention metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vision_trust.core.types import DetectionInput, DetectionPrediction
from vision_trust.metrics.detection import box_iou
from vision_trust.metrics.ood import compute_ood_metrics


@dataclass(frozen=True)
class DetectionCalibrationMetrics:
    """Detection confidence calibration (D-ECE) over predicted bounding boxes."""

    d_ece: float
    d_mce: float
    brier: float
    precision: float
    avg_confidence: float
    n_predictions: int
    n_matched: int
    iou_threshold: float
    bin_counts: list[int]
    bin_confidences: list[float]
    bin_accuracies: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "d_ece": self.d_ece,
            "d_mce": self.d_mce,
            "brier": self.brier,
            "precision": self.precision,
            "avg_confidence": self.avg_confidence,
            "n_predictions": self.n_predictions,
            "n_matched": self.n_matched,
            "iou_threshold": self.iou_threshold,
            "bin_counts": list(self.bin_counts),
            "bin_confidences": list(self.bin_confidences),
            "bin_accuracies": list(self.bin_accuracies),
        }


def _match_boxes_greedy(
    predictions: Sequence[DetectionPrediction],
    ground_truths: Sequence[DetectionInput],
    *,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Match predicted boxes to same-class GT per image; return scores/tp/gt."""
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have equal length")

    all_scores: list[float] = []
    all_tp: list[int] = []
    total_gt = 0

    for pred, gt in zip(predictions, ground_truths, strict=True):
        gt_boxes = (
            np.asarray(gt.boxes, dtype=float).reshape(-1, 4)
            if gt.boxes is not None and len(gt.boxes) > 0
            else np.zeros((0, 4), dtype=float)
        )
        gt_labels = (
            np.asarray(gt.labels, dtype=int).reshape(-1)
            if gt.labels is not None and len(gt.labels) > 0
            else np.zeros(0, dtype=int)
        )
        total_gt += len(gt_boxes)

        p_boxes = np.asarray(pred.boxes, dtype=float).reshape(-1, 4)
        p_scores = np.asarray(pred.scores, dtype=float).reshape(-1)
        p_labels = np.asarray(pred.labels, dtype=int).reshape(-1)
        if not np.all(np.isfinite(p_scores)):
            raise ValueError("prediction scores must contain only finite values")
        if not np.all(np.isfinite(p_boxes)):
            raise ValueError("prediction boxes must contain only finite values")

        keep = p_scores >= score_threshold
        p_boxes, p_scores, p_labels = p_boxes[keep], p_scores[keep], p_labels[keep]
        order = np.argsort(-p_scores, kind="stable")

        used = np.zeros(len(gt_boxes), dtype=bool)
        for idx in order:
            score_val = float(p_scores[idx])
            cls_id = int(p_labels[idx])
            candidates = np.where((gt_labels == cls_id) & (~used))[0]
            matched = 0
            if len(candidates) > 0:
                ious = box_iou(p_boxes[idx], gt_boxes[candidates])
                best_local = int(np.argmax(ious))
                if float(ious[best_local]) >= iou_threshold:
                    used[candidates[best_local]] = True
                    matched = 1
            all_scores.append(score_val)
            all_tp.append(matched)

    return (
        np.asarray(all_scores, dtype=float),
        np.asarray(all_tp, dtype=float),
        total_gt,
    )


def compute_detection_calibration(
    predictions: Sequence[DetectionPrediction],
    ground_truths: Sequence[DetectionInput],
    *,
    iou_threshold: float = 0.5,
    n_bins: int = 10,
) -> DetectionCalibrationMetrics:
    """Compute Detection ECE (D-ECE), D-MCE, Brier, and reliability bins."""
    if n_bins <= 0:
        raise ValueError("n_bins must be > 0")
    scores, is_tp, _ = _match_boxes_greedy(
        predictions, ground_truths, iou_threshold=iou_threshold
    )
    if len(scores) == 0:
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

    clipped = np.clip(scores, 0.0, 1.0)
    boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    counts: list[int] = []
    confs: list[float] = []
    accs: list[float] = []
    n_total = len(clipped)

    for i in range(n_bins):
        lo, hi = boundaries[i], boundaries[i + 1]
        if i == n_bins - 1:
            mask = (clipped >= lo) & (clipped <= hi)
        else:
            mask = (clipped >= lo) & (clipped < hi)
        cnt = int(mask.sum())
        counts.append(cnt)
        if cnt == 0:
            confs.append(0.0)
            accs.append(0.0)
            continue
        b_conf = float(clipped[mask].mean())
        b_acc = float(is_tp[mask].mean())
        gap = abs(b_acc - b_conf)
        ece += (cnt / n_total) * gap
        mce = max(mce, gap)
        confs.append(b_conf)
        accs.append(b_acc)

    brier = float(np.mean((clipped - is_tp) ** 2))
    return DetectionCalibrationMetrics(
        d_ece=float(ece),
        d_mce=float(mce),
        brier=brier,
        precision=float(is_tp.mean()),
        avg_confidence=float(clipped.mean()),
        n_predictions=n_total,
        n_matched=int(is_tp.sum()),
        iou_threshold=iou_threshold,
        bin_counts=counts,
        bin_confidences=confs,
        bin_accuracies=accs,
    )


class DetectionScoreCalibrator:
    """Post-hoc 1D Platt/logistic scaling for detector box scores."""

    def __init__(self) -> None:
        self.scale: float = 1.0
        self.bias: float = 0.0
        self._fitted: bool = False

    @staticmethod
    def _logit(scores: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(scores, dtype=float), 1e-6, 1.0 - 1e-6)
        out: np.ndarray = np.log(clipped / (1.0 - clipped))
        return out

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clip = np.clip(z, -40.0, 40.0)
        out: np.ndarray = 1.0 / (1.0 + np.exp(-z_clip))
        return out

    def fit(
        self,
        predictions: Sequence[DetectionPrediction],
        ground_truths: Sequence[DetectionInput],
        *,
        iou_threshold: float = 0.5,
        max_iter: int = 200,
        lr: float = 0.1,
    ) -> tuple[float, float]:
        """Fit logistic scaling parameters on (box_score, is_tp) pairs."""
        del lr  # Retained for API compatibility.
        scores, is_tp, _ = _match_boxes_greedy(
            predictions, ground_truths, iou_threshold=iou_threshold
        )
        if len(scores) < 2 or len(np.unique(is_tp)) < 2:
            self.scale, self.bias = 1.0, 0.0
            self._fitted = True
            return self.scale, self.bias

        x = self._logit(scores)
        y = is_tp
        a, b = 1.0, 0.0
        reg = 1e-3

        def _objective(scale_val: float, bias_val: float) -> float:
            z = np.clip(scale_val * x + bias_val, -40.0, 40.0)
            nll = float(np.mean(np.logaddexp(0.0, z) - y * z))
            return nll + 0.5 * reg * ((scale_val - 1.0) ** 2 + bias_val**2)

        # Damped 2x2 Newton-Raphson with Armijo backtracking on the strictly
        # convex L2-regularized logistic loss.
        for _ in range(max(1, max_iter)):
            p = self._sigmoid(a * x + b)
            err = p - y
            grad_a = float(np.mean(err * x)) + reg * (a - 1.0)
            grad_b = float(np.mean(err)) + reg * b
            if max(abs(grad_a), abs(grad_b)) < 1e-10:
                break
            w = p * (1.0 - p)
            h_aa = float(np.mean(w * x * x)) + reg
            h_ab = float(np.mean(w * x))
            h_bb = float(np.mean(w)) + reg
            det = h_aa * h_bb - h_ab * h_ab
            if det <= 1e-18:
                da, db = grad_a, grad_b
            else:
                da = (h_bb * grad_a - h_ab * grad_b) / det
                db = (-h_ab * grad_a + h_aa * grad_b) / det
            cur_loss = _objective(a, b)
            slope = grad_a * da + grad_b * db
            if slope <= 0.0:
                da, db = grad_a, grad_b
                slope = grad_a * da + grad_b * db
            step = 1.0
            for _ in range(25):
                cand_a = a - step * da
                cand_b = b - step * db
                if _objective(cand_a, cand_b) <= cur_loss - 1e-4 * step * slope:
                    a, b = cand_a, cand_b
                    break
                step *= 0.5
            else:
                a -= step * da
                b -= step * db
            if max(abs(step * da), abs(step * db)) < 1e-12:
                break
        self.scale = float(a)
        self.bias = float(b)
        self._fitted = True
        return self.scale, self.bias

    def transform_predictions(
        self, predictions: Sequence[DetectionPrediction]
    ) -> list[DetectionPrediction]:
        """Return new DetectionPrediction objects with calibrated box scores."""
        if not self._fitted:
            raise RuntimeError("DetectionScoreCalibrator must be fitted first")
        calibrated: list[DetectionPrediction] = []
        for pred in predictions:
            if len(pred.scores) == 0:
                calibrated.append(pred)
                continue
            new_scores = self._sigmoid(
                self.scale * self._logit(pred.scores) + self.bias
            )
            order = np.argsort(-new_scores, kind="stable")
            calibrated.append(
                DetectionPrediction(
                    sample_id=pred.sample_id,
                    boxes=pred.boxes[order],
                    scores=new_scores[order],
                    labels=pred.labels[order],
                    masks=pred.masks[order] if pred.masks is not None else None,
                    features=(
                        pred.features[order] if pred.features is not None else None
                    ),
                    metadata=pred.metadata,
                )
            )
        return calibrated


@dataclass(frozen=True)
class DetectionAbstentionResult:
    """Detection operating-point precision/recall/coverage at a score threshold."""

    threshold: float
    precision: float
    recall: float
    f1: float
    coverage: float
    fp_per_image: float
    n_kept: int
    n_total_predictions: int
    n_ground_truth: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "coverage": self.coverage,
            "fp_per_image": self.fp_per_image,
            "n_kept": self.n_kept,
            "n_total_predictions": self.n_total_predictions,
            "n_ground_truth": self.n_ground_truth,
        }


def compute_detection_abstention(
    predictions: Sequence[DetectionPrediction],
    ground_truths: Sequence[DetectionInput],
    *,
    threshold: float = 0.5,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate box score thresholding + operating-point curve for detection."""
    n_raw = int(sum(len(p.scores) for p in predictions))
    n_images = max(len(predictions), 1)

    def _eval_at(th: float) -> DetectionAbstentionResult:
        _, is_tp, total_gt = _match_boxes_greedy(
            predictions,
            ground_truths,
            iou_threshold=iou_threshold,
            score_threshold=th,
        )
        n_kept = len(is_tp)
        tp = int(is_tp.sum())
        fp = n_kept - tp
        precision = tp / n_kept if n_kept > 0 else 0.0
        recall = tp / total_gt if total_gt > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        return DetectionAbstentionResult(
            threshold=float(th),
            precision=float(precision),
            recall=float(recall),
            f1=float(f1),
            coverage=float(n_kept / n_raw) if n_raw > 0 else 0.0,
            fp_per_image=float(fp / n_images),
            n_kept=n_kept,
            n_total_predictions=n_raw,
            n_ground_truth=total_gt,
        )

    operating = _eval_at(threshold)
    curve = [_eval_at(float(th)).to_dict() for th in np.linspace(0.1, 0.9, 9)]
    return {
        **operating.to_dict(),
        "curve": curve,
    }


def compute_detection_ood(
    id_predictions: Sequence[DetectionPrediction],
    ood_predictions: Sequence[DetectionPrediction],
    *,
    fp_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute image-level OOD metrics from max detection confidence per image."""
    id_scores = np.array(
        [float(p.scores.max()) if len(p.scores) else 0.0 for p in id_predictions],
        dtype=float,
    )
    ood_scores = np.array(
        [float(p.scores.max()) if len(p.scores) else 0.0 for p in ood_predictions],
        dtype=float,
    )
    metrics = compute_ood_metrics(id_scores, ood_scores)
    ood_fps = [
        int((np.asarray(p.scores, dtype=float) >= fp_threshold).sum())
        for p in ood_predictions
    ]
    n_ood = max(len(ood_predictions), 1)
    return {
        "auroc": metrics.auroc,
        "aupr": metrics.aupr,
        "fpr_at_95_tpr": metrics.fpr_at_95_tpr,
        "ood_fp_per_image": float(sum(ood_fps) / n_ood),
        "ood_empty_image_rate": float(sum(1 for c in ood_fps if c == 0) / n_ood),
        "fp_threshold": fp_threshold,
    }
