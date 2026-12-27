"""Calibration metrics for classification trust evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CalibrationMetrics:
    ece: float
    mce: float
    brier: float
    nll: float
    accuracy: float
    avg_confidence: float
    bin_counts: list[int]
    bin_confidences: list[float]
    bin_accuracies: list[float]


def _validate_probs_targets(
    probs: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    probs_arr = np.asarray(probs, dtype=float)
    targets_arr = np.asarray(targets, dtype=int)
    if probs_arr.ndim != 2:
        raise ValueError("probs must have shape [N, C]")
    if targets_arr.ndim != 1:
        raise ValueError("targets must have shape [N]")
    if len(probs_arr) == 0:
        raise ValueError("probs and targets must not be empty (N == 0)")
    if probs_arr.shape[1] == 0:
        raise ValueError("probs must have at least one class (C > 0)")
    if len(probs_arr) != len(targets_arr):
        raise ValueError("probs and targets must have same length")
    if not np.all(np.isfinite(probs_arr)):
        raise ValueError("probs must contain only finite values")
    if np.any(probs_arr < -1e-6) or np.any(probs_arr > 1.0 + 1e-6):
        raise ValueError("probs values must be in [0, 1]")
    probs_arr = np.clip(probs_arr, 0.0, 1.0)
    if not np.allclose(probs_arr.sum(axis=1), 1.0, atol=1e-3):
        raise ValueError("probs rows must sum to 1.0")
    min_t = int(targets_arr.min())
    max_t = int(targets_arr.max())
    if min_t < 0 or max_t >= probs_arr.shape[1]:
        raise ValueError(
            f"targets must be valid class indices in [0, {probs_arr.shape[1] - 1}], "
            f"got range [{min_t}, {max_t}]"
        )
    return probs_arr, targets_arr


def compute_calibration_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> CalibrationMetrics:
    """Compute ECE, MCE, Brier, NLL, and reliability bins."""
    probs, targets = _validate_probs_targets(probs, targets)
    if n_bins <= 0:
        raise ValueError("n_bins must be > 0")

    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = predictions == targets

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_counts: list[int] = []
    bin_confidences: list[float] = []
    bin_accuracies: list[float] = []

    for i in range(n_bins):
        lower = bin_boundaries[i]
        upper = bin_boundaries[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences >= lower) & (confidences < upper)
        count = int(mask.sum())
        bin_counts.append(count)
        if count == 0:
            bin_confidences.append(0.0)
            bin_accuracies.append(0.0)
            continue
        bin_conf = float(confidences[mask].mean())
        bin_acc = float(accuracies[mask].mean())
        gap = abs(bin_acc - bin_conf)
        ece += (count / len(probs)) * gap
        mce = max(mce, gap)
        bin_confidences.append(bin_conf)
        bin_accuracies.append(bin_acc)

    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(targets)), targets] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    eps = 1e-12
    nll = float(-np.mean(np.log(probs[np.arange(len(targets)), targets] + eps)))

    return CalibrationMetrics(
        ece=float(ece),
        mce=float(mce),
        brier=brier,
        nll=nll,
        accuracy=float(accuracies.mean()),
        avg_confidence=float(confidences.mean()),
        bin_counts=bin_counts,
        bin_confidences=bin_confidences,
        bin_accuracies=bin_accuracies,
    )


def compute_adaptive_ece(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Adaptive ECE: equal-mass bins instead of equal-width bins.

    Reference: Nixon et al., "Measuring Calibration in Deep Learning" (2019).
    Equal-mass bins avoid the empty-bin problem that plagues standard ECE on
    small evaluation sets.
    """
    probs, targets = _validate_probs_targets(probs, targets)
    if n_bins <= 0:
        raise ValueError("n_bins must be > 0")
    confidences = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == targets).astype(float)
    order = np.argsort(confidences, kind="mergesort")
    confidences = confidences[order]
    correct = correct[order]

    # Average correctness across tied confidences so equal-mass splitting
    # is invariant to the input order of tied samples.
    i = 0
    n = len(confidences)
    while i < n:
        j = i + 1
        while j < n and confidences[j] == confidences[i]:
            j += 1
        if j - i > 1:
            correct[i:j] = float(correct[i:j].mean())
        i = j

    chunks = np.array_split(np.arange(n), n_bins)
    total = n
    ece = 0.0
    for chunk in chunks:
        if chunk.size == 0:
            continue
        gap = abs(correct[chunk].mean() - confidences[chunk].mean())
        ece += (chunk.size / total) * gap
    return float(ece)


def compute_classwise_ece(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> dict[int, float]:
    """Class-wise ECE: one-vs-rest calibration error for every class.

    Reference: Kull et al., "Beyond Temperature Scaling" (2019).
    Bins each class probability p_c directly over [0, 1] rather than folding
    p_c and (1 - p_c) via top-label confidence.
    """
    probs, targets = _validate_probs_targets(probs, targets)
    if n_bins <= 0:
        raise ValueError("n_bins must be > 0")
    n = len(probs)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    results: dict[int, float] = {}
    for cls in range(probs.shape[1]):
        class_probs = probs[:, cls]
        class_targets = (targets == cls).astype(float)
        ece_cls = 0.0
        for i in range(n_bins):
            lower = bin_boundaries[i]
            upper = bin_boundaries[i + 1]
            if i == n_bins - 1:
                mask = (class_probs >= lower) & (class_probs <= upper)
            else:
                mask = (class_probs >= lower) & (class_probs < upper)
            count = int(mask.sum())
            if count == 0:
                continue
            bin_conf = float(class_probs[mask].mean())
            bin_freq = float(class_targets[mask].mean())
            ece_cls += (count / n) * abs(bin_freq - bin_conf)
        results[cls] = float(ece_cls)
    return results


def compute_ace(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Alias for adaptive ECE, matching how ACE is usually reported."""
    return compute_adaptive_ece(probs, targets, n_bins=n_bins)
