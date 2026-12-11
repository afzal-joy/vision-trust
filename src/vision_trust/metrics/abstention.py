"""Abstention and selective-prediction metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AbstentionResult:
    """Result of applying a threshold-based abstention policy."""

    threshold: float
    abstain: np.ndarray
    coverage: float
    selective_risk: float
    selective_accuracy: float


def threshold_abstention(
    scores: np.ndarray,
    correct: np.ndarray,
    threshold: float,
    *,
    higher_is_more_confident: bool = True,
) -> AbstentionResult:
    """Apply a simple threshold abstention policy.

    If `higher_is_more_confident` is True, samples with score < threshold abstain.
    Otherwise samples with score > threshold abstain.
    """
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    if scores.ndim != 1 or correct.ndim != 1 or len(scores) != len(correct):
        raise ValueError("scores and correct must be 1D arrays of equal length")

    if higher_is_more_confident:
        abstain = scores < threshold
    else:
        abstain = scores > threshold

    keep = ~abstain
    coverage = float(keep.mean()) if len(keep) else 0.0
    if keep.any():
        selective_accuracy = float(correct[keep].mean())
        selective_risk = 1.0 - selective_accuracy
    else:
        selective_accuracy = 0.0
        selective_risk = 0.0

    return AbstentionResult(
        threshold=float(threshold),
        abstain=abstain,
        coverage=coverage,
        selective_risk=selective_risk,
        selective_accuracy=selective_accuracy,
    )


def selective_prediction_curve(
    scores: np.ndarray,
    correct: np.ndarray,
    thresholds: np.ndarray | list[float] | None = None,
    *,
    higher_is_more_confident: bool = True,
) -> list[dict[str, float | int]]:
    """Compute coverage/risk over a grid of abstention thresholds."""
    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, 11)
    thresholds = np.asarray(thresholds, dtype=float)
    results: list[dict[str, float | int]] = []
    for threshold in thresholds:
        result = threshold_abstention(
            scores,
            correct,
            threshold,
            higher_is_more_confident=higher_is_more_confident,
        )
        results.append(
            {
                "threshold": float(result.threshold),
                "coverage": result.coverage,
                "risk": result.selective_risk,
                "n_kept": int((~result.abstain).sum()),
            }
        )
    return results
