"""Semantic-segmentation calibration, streaming bins, pixel OOD, and abstention."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from vision_trust.core.types import SegmentationInput, SegmentationPrediction
from vision_trust.metrics.ood import compute_ood_metrics
from vision_trust.metrics.segmentation import compute_segmentation_metrics


@dataclass(frozen=True)
class PixelCalibrationMetrics:
    """Pixel-level calibration metrics across all scored segmentation pixels."""

    pixel_ece: float
    pixel_mce: float
    pixel_brier: float | None
    pixel_nll: float | None
    pixel_accuracy: float
    avg_confidence: float
    n_pixels: int
    bin_counts: list[int]
    bin_confidences: list[float]
    bin_accuracies: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pixel_ece": self.pixel_ece,
            "pixel_mce": self.pixel_mce,
            "pixel_brier": self.pixel_brier,
            "pixel_nll": self.pixel_nll,
            "pixel_accuracy": self.pixel_accuracy,
            "avg_confidence": self.avg_confidence,
            "n_pixels": self.n_pixels,
            "bin_counts": list(self.bin_counts),
            "bin_confidences": list(self.bin_confidences),
            "bin_accuracies": list(self.bin_accuracies),
        }


def _softmax_chw(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=0, keepdims=True)
    exp = np.exp(shifted)
    out: np.ndarray = exp / np.maximum(exp.sum(axis=0, keepdims=True), 1e-12)
    return out


class StreamingPixelCalibrationAccumulator:
    """O(n_bins) memory accumulator for pixel-level ECE/MCE/Brier/NLL."""

    def __init__(self, n_bins: int = 15, ignore_index: int = 255) -> None:
        if n_bins <= 0:
            raise ValueError("n_bins must be > 0")
        self.n_bins = n_bins
        self.ignore_index = ignore_index
        self._boundaries = np.linspace(0.0, 1.0, n_bins + 1)
        self._bin_counts = np.zeros(n_bins, dtype=np.int64)
        self._bin_conf_sum = np.zeros(n_bins, dtype=np.float64)
        self._bin_acc_sum = np.zeros(n_bins, dtype=np.float64)
        self._total_pixels: int = 0
        self._total_correct: int = 0
        self._total_conf_sum: float = 0.0
        self._brier_sum: float = 0.0
        self._nll_sum: float = 0.0
        self._prob_pixels: int = 0

    def update(
        self,
        semantic_mask: np.ndarray,
        target_mask: np.ndarray,
        *,
        pixel_confidence: np.ndarray | None = None,
        semantic_logits: np.ndarray | None = None,
        temperature: float = 1.0,
    ) -> None:
        """Accumulate statistics from one segmentation image."""
        pred = np.asarray(semantic_mask)
        gt = np.asarray(target_mask)
        if pred.shape != gt.shape:
            raise ValueError(f"Mask shape mismatch: {pred.shape} vs {gt.shape}")
        valid = gt != self.ignore_index
        if not valid.any():
            return

        if semantic_logits is not None:
            if not np.isfinite(temperature) or temperature <= 0.0:
                raise ValueError("temperature must be a finite value > 0")
            logits_raw = np.asarray(semantic_logits, dtype=np.float64)
            if not np.all(np.isfinite(logits_raw)):
                raise ValueError("semantic_logits must contain only finite values")
            logits = logits_raw / max(temperature, 1e-3)
            probs = _softmax_chw(logits)  # [C, H, W]
            conf = probs.max(axis=0)[valid]
            pred_cls = probs.argmax(axis=0)[valid]
            gt_valid = gt[valid]
            c_num = probs.shape[0]
            in_range = (gt_valid >= 0) & (gt_valid < c_num)
            if in_range.any():
                p_valid = probs[:, valid][:, in_range]  # [C, N]
                gt_r = gt_valid[in_range]
                n_r = len(gt_r)
                p_true = p_valid[gt_r, np.arange(n_r)]
                sum_sq = float(np.sum(p_valid**2))
                self._brier_sum += sum_sq + float(n_r) - 2.0 * float(np.sum(p_true))
                self._nll_sum += float(-np.sum(np.log(np.maximum(p_true, 1e-12))))
                self._prob_pixels += int(n_r)
        elif pixel_confidence is not None:
            conf_arr = np.asarray(pixel_confidence, dtype=np.float64)
            if not np.all(np.isfinite(conf_arr[valid])):
                raise ValueError("pixel_confidence must contain only finite values")
            conf = conf_arr[valid]
            if np.any(conf < -1e-6) or np.any(conf > 1.0 + 1e-6):
                raise ValueError("pixel_confidence values must be in [0, 1]")
            conf = np.clip(conf, 0.0, 1.0)
            pred_cls = pred[valid]
            gt_valid = gt[valid]
        else:
            raise ValueError(
                "Either pixel_confidence or semantic_logits is required for pixel ECE"
            )

        correct = (pred_cls == gt_valid).astype(np.float64)
        n = len(conf)
        self._total_pixels += n
        self._total_correct += int(correct.sum())
        self._total_conf_sum += float(conf.sum())

        for i in range(self.n_bins):
            lo, hi = self._boundaries[i], self._boundaries[i + 1]
            if i == self.n_bins - 1:
                mask = (conf >= lo) & (conf <= hi)
            else:
                mask = (conf >= lo) & (conf < hi)
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            self._bin_counts[i] += cnt
            self._bin_conf_sum[i] += float(conf[mask].sum())
            self._bin_acc_sum[i] += float(correct[mask].sum())

    def compute(self) -> PixelCalibrationMetrics:
        """Finalize streaming metrics."""
        if self._total_pixels == 0:
            return PixelCalibrationMetrics(
                pixel_ece=0.0,
                pixel_mce=0.0,
                pixel_brier=None,
                pixel_nll=None,
                pixel_accuracy=0.0,
                avg_confidence=0.0,
                n_pixels=0,
                bin_counts=[0] * self.n_bins,
                bin_confidences=[0.0] * self.n_bins,
                bin_accuracies=[0.0] * self.n_bins,
            )

        ece = 0.0
        mce = 0.0
        bin_counts = [int(c) for c in self._bin_counts]
        bin_confs: list[float] = []
        bin_accs: list[float] = []
        for i in range(self.n_bins):
            cnt = bin_counts[i]
            if cnt == 0:
                bin_confs.append(0.0)
                bin_accs.append(0.0)
                continue
            b_conf = float(self._bin_conf_sum[i] / cnt)
            b_acc = float(self._bin_acc_sum[i] / cnt)
            gap = abs(b_acc - b_conf)
            ece += (cnt / self._total_pixels) * gap
            mce = max(mce, gap)
            bin_confs.append(b_conf)
            bin_accs.append(b_acc)

        brier = (
            float(self._brier_sum / self._prob_pixels)
            if self._prob_pixels > 0
            else None
        )
        nll = (
            float(self._nll_sum / self._prob_pixels) if self._prob_pixels > 0 else None
        )
        return PixelCalibrationMetrics(
            pixel_ece=float(ece),
            pixel_mce=float(mce),
            pixel_brier=brier,
            pixel_nll=nll,
            pixel_accuracy=float(self._total_correct / self._total_pixels),
            avg_confidence=float(self._total_conf_sum / self._total_pixels),
            n_pixels=self._total_pixels,
            bin_counts=bin_counts,
            bin_confidences=bin_confs,
            bin_accuracies=bin_accs,
        )


def fit_pixel_temperature(
    predictions: Sequence[SegmentationPrediction],
    targets: Sequence[np.ndarray],
    *,
    ignore_index: int = 255,
    max_pixels_per_image: int = 4096,
    seed: int = 0,
) -> float:
    """Fit scalar temperature scaling on subsampled valid segmentation pixels."""
    rng = np.random.default_rng(seed)
    sampled_logits: list[np.ndarray] = []
    sampled_targets: list[np.ndarray] = []
    for pred, gt in zip(predictions, targets, strict=True):
        if pred.semantic_logits is None:
            continue
        logits = np.asarray(pred.semantic_logits, dtype=np.float32)  # [C, H, W]
        gt_arr = np.asarray(gt)
        valid = (gt_arr != ignore_index) & (gt_arr >= 0) & (gt_arr < logits.shape[0])
        ys, xs = np.where(valid)
        if len(ys) == 0:
            continue
        if len(ys) > max_pixels_per_image:
            pick = rng.choice(len(ys), size=max_pixels_per_image, replace=False)
            ys, xs = ys[pick], xs[pick]
        sampled_logits.append(logits[:, ys, xs].T)  # [M, C]
        sampled_targets.append(gt_arr[ys, xs].astype(int))

    if not sampled_logits:
        return 1.0
    from vision_trust.methods.calibration import TemperatureScaler

    all_logits = np.vstack(sampled_logits)
    all_targets = np.concatenate(sampled_targets)
    scaler = TemperatureScaler()
    res = scaler.fit(all_logits, all_targets)
    return res.temperature


def pixel_uncertainty_map(
    semantic_logits: np.ndarray,
    method: Literal["msp", "energy", "max_logit", "entropy"] = "msp",
    *,
    temperature: float = 1.0,
) -> np.ndarray:
    """Return [H, W] ID-likeness map (higher = more confident / in-distribution)."""
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be a finite value > 0")
    logits = np.asarray(semantic_logits, dtype=np.float64)
    if logits.ndim != 3:
        raise ValueError(f"semantic_logits must be [C, H, W], got {logits.shape}")
    if not np.all(np.isfinite(logits)):
        raise ValueError("semantic_logits must contain only finite values")
    if method == "max_logit":
        out: np.ndarray = logits.max(axis=0)
        return out
    if method == "energy":
        logits_t = logits / temperature
        m = logits_t.max(axis=0, keepdims=True)
        lse = m.squeeze(0) + np.log(np.exp(logits_t - m).sum(axis=0))
        return np.asarray(lse * temperature, dtype=np.float64)
    probs = _softmax_chw(logits)
    if method == "msp":
        msp_out: np.ndarray = probs.max(axis=0)
        return msp_out
    if method == "entropy":
        ent = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=0)
        return np.asarray(
            -ent, dtype=np.float64
        )  # higher = lower entropy = more ID-like
    raise ValueError(f"Unknown segmentation OOD method: {method!r}")


def compute_segmentation_ood(
    id_predictions: Sequence[SegmentationPrediction],
    ood_predictions: Sequence[SegmentationPrediction],
    *,
    method: Literal["msp", "energy", "max_logit", "entropy"] = "msp",
) -> dict[str, Any]:
    """Compute image-level OOD AUROC/AUPR/FPR95 from mean pixel ID-likeness."""

    def _image_score(pred: SegmentationPrediction) -> float:
        if pred.semantic_logits is not None:
            return float(
                pixel_uncertainty_map(pred.semantic_logits, method=method).mean()
            )
        if pred.pixel_confidence is not None and method == "msp":
            conf_arr = np.asarray(pred.pixel_confidence, dtype=float)
            if not np.all(np.isfinite(conf_arr)):
                raise ValueError("pixel_confidence must contain only finite values")
            return float(conf_arr.mean())
        raise ValueError(
            f"Segmentation OOD method '{method}' requires semantic_logits from adapter"
        )

    id_scores = np.array([_image_score(p) for p in id_predictions], dtype=float)
    ood_scores = np.array([_image_score(p) for p in ood_predictions], dtype=float)
    metrics = compute_ood_metrics(id_scores, ood_scores)
    return {
        "auroc": metrics.auroc,
        "aupr": metrics.aupr,
        "fpr_at_95_tpr": metrics.fpr_at_95_tpr,
        "id_mean_score": float(id_scores.mean()),
        "ood_mean_score": float(ood_scores.mean()),
    }


def compute_segmentation_abstention(
    predictions: Sequence[SegmentationPrediction],
    samples: Sequence[SegmentationInput],
    *,
    threshold: float = 0.5,
    ignore_index: int = 255,
) -> dict[str, Any]:
    """Evaluate pixel confidence thresholding (selective pixel accuracy & mIoU)."""

    def _eval_at(th: float) -> dict[str, float | int]:
        total_valid = 0
        kept_pixels = 0
        kept_correct = 0
        masked_preds: list[np.ndarray] = []
        masked_targets: list[np.ndarray] = []
        for pred, sample in zip(predictions, samples, strict=True):
            if sample.mask is None:
                continue
            gt = np.asarray(sample.mask)
            valid = gt != ignore_index
            n_v = int(valid.sum())
            if n_v == 0:
                continue
            total_valid += n_v
            conf = pred.pixel_confidence
            if conf is None:
                if pred.semantic_logits is not None:
                    logits_arr = np.asarray(pred.semantic_logits, dtype=np.float64)
                    if not np.all(np.isfinite(logits_arr)):
                        raise ValueError(
                            "semantic_logits must contain only finite values"
                        )
                    conf = _softmax_chw(logits_arr).max(axis=0)
                else:
                    raise ValueError(
                        "Segmentation abstention requires pixel_confidence or logits"
                    )
            else:
                conf_arr = np.asarray(conf, dtype=np.float64)
                if not np.all(np.isfinite(conf_arr[valid])):
                    raise ValueError("pixel_confidence must contain only finite values")
                conf = conf_arr
            keep = valid & (np.asarray(conf) >= th)
            kept_pixels += int(keep.sum())
            kept_correct += int((pred.semantic_mask[keep] == gt[keep]).sum())

            # Mark abstained pixels as ignore_index so selective mIoU scores kept ones.
            gt_kept = gt.copy()
            gt_kept[~keep] = ignore_index
            masked_preds.append(pred.semantic_mask)
            masked_targets.append(gt_kept)

        coverage = kept_pixels / total_valid if total_valid > 0 else 0.0
        sel_acc = kept_correct / kept_pixels if kept_pixels > 0 else 0.0
        sel_miou = (
            compute_segmentation_metrics(
                masked_preds, masked_targets, ignore_index=ignore_index
            ).miou
            if masked_preds and kept_pixels > 0
            else 0.0
        )
        return {
            "threshold": float(th),
            "coverage": float(coverage),
            "selective_pixel_accuracy": float(sel_acc),
            "selective_miou": float(sel_miou),
            "n_kept_pixels": int(kept_pixels),
        }

    op = _eval_at(threshold)
    curve = [_eval_at(float(th)) for th in np.linspace(0.0, 0.9, 10)]
    return {
        "threshold": float(threshold),
        "coverage": float(op["coverage"]),
        "selective_pixel_accuracy": float(op["selective_pixel_accuracy"]),
        "selective_miou": float(op["selective_miou"]),
        "selective_risk": (
            1.0 - float(op["selective_pixel_accuracy"])
            if float(op["coverage"]) > 0.0
            else 0.0
        ),
        "curve": curve,
    }
