"""OOD detection metrics for classification trust evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OODMetrics:
    auroc: float
    aupr: float
    fpr_at_95_tpr: float


def _validate_scores(scores: np.ndarray, name: str = "scores") -> np.ndarray:
    arr = np.asarray(scores, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute AUROC without sklearn dependency."""
    y_true = np.asarray(y_true, dtype=bool).reshape(-1)
    scores = _validate_scores(scores, "scores")
    if len(y_true) != len(scores):
        raise ValueError("y_true and scores must have the same length")
    n_pos = int(y_true.sum())
    n_neg = int((~y_true).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires both positive and negative samples")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    # handle ties by average rank
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            avg_rank = ranks[order[i:j]].mean()
            ranks[order[i:j]] = avg_rank
        i = j
    pos_ranks = ranks[y_true].sum()
    auc = (pos_ranks - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)


def _average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=bool).reshape(-1)
    scores = _validate_scores(scores, "scores")
    if len(y_true) != len(scores):
        raise ValueError("y_true and scores must have the same length")
    n_pos = int(y_true.sum())
    if n_pos == 0:
        raise ValueError("AUPR requires positive samples")
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = scores[order]
    # Group tied score thresholds so AUPR is order-invariant and matches
    # sklearn's step-function precision-recall integration.
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idx = np.r_[distinct_idx, len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[threshold_idx]
    fps = (threshold_idx + 1) - tps
    precision = tps / np.maximum(tps + fps, 1)
    recall = tps / n_pos
    prev_recall = np.r_[0.0, recall[:-1]]
    return float(np.sum(precision * (recall - prev_recall)))


def fpr_at_95_tpr(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute FPR when TPR is at least 95%. y_true=1 means OOD/positive."""
    y_true = np.asarray(y_true, dtype=bool).reshape(-1)
    scores = _validate_scores(scores, "scores")
    if len(y_true) != len(scores):
        raise ValueError("y_true and scores must have the same length")
    thresholds = np.unique(scores)[::-1]
    best_fpr = 1.0
    for t in thresholds:
        pred_pos = scores >= t
        tp = np.sum(pred_pos & y_true)
        fp = np.sum(pred_pos & ~y_true)
        fn = np.sum(~pred_pos & y_true)
        tn = np.sum(~pred_pos & ~y_true)
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        if tpr >= 0.95:
            best_fpr = min(best_fpr, float(fpr))
    return float(best_fpr)


def compute_ood_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> OODMetrics:
    """Compute AUROC/AUPR/FPR@95TPR. Higher score should mean more ID-like."""
    id_arr = _validate_scores(id_scores, "id_scores")
    ood_arr = _validate_scores(ood_scores, "ood_scores")
    y_true = np.concatenate(
        [np.zeros(len(id_arr), dtype=int), np.ones(len(ood_arr), dtype=int)]
    )
    scores = np.concatenate([id_arr, ood_arr])
    # Higher score = more ID-like; convert to OOD-likeness for metrics.
    oodness = -scores
    return OODMetrics(
        auroc=_roc_auc(y_true, oodness),
        aupr=_average_precision(y_true, oodness),
        fpr_at_95_tpr=fpr_at_95_tpr(y_true, oodness),
    )


def msp_scores(probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(probs, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"probs must have non-empty shape [N, C], got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("probs must contain only finite values")
    return np.asarray(arr.max(axis=1), dtype=float)


def energy_scores(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be a finite value > 0")
    arr = np.asarray(logits, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"logits must have non-empty shape [N, C], got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits must contain only finite values")
    logits_t = arr / float(temperature)
    # energy = -T * logsumexp(logits/T); higher energy means more OOD.
    # Return -energy so higher score means more ID-like.
    max_logits = logits_t.max(axis=1, keepdims=True)
    lse = max_logits.squeeze(1) + np.log(np.exp(logits_t - max_logits).sum(axis=1))
    energy = -temperature * lse
    return np.asarray(-energy, dtype=float)  # higher = more ID-like (lower energy)
