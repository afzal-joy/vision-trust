"""Robustness metrics for classification corruption evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RobustnessMetrics:
    clean_accuracy: float
    corrupted_accuracy: dict[str, dict[int, float]]
    mean_corruption_accuracy: float
    relative_drop: float
    absolute_drop: float = 0.0
    relative_drop_ratio: float = 0.0


def compute_robustness_metrics(
    clean_accuracy: float,
    corrupted_accuracy: dict[str, dict[int, float]],
) -> RobustnessMetrics:
    """Aggregate per-corruption/per-severity accuracies."""
    all_values: list[float] = []
    for severities in corrupted_accuracy.values():
        all_values.extend(float(v) for v in severities.values())
    mean_corruption_accuracy = float(np.mean(all_values)) if all_values else 0.0
    absolute_drop = float(clean_accuracy - mean_corruption_accuracy)
    relative_drop_ratio = (
        float(absolute_drop / clean_accuracy) if clean_accuracy > 0 else 0.0
    )
    return RobustnessMetrics(
        clean_accuracy=float(clean_accuracy),
        corrupted_accuracy=corrupted_accuracy,
        mean_corruption_accuracy=mean_corruption_accuracy,
        relative_drop=absolute_drop,
        absolute_drop=absolute_drop,
        relative_drop_ratio=relative_drop_ratio,
    )


def agreement_rate(
    clean_labels: Sequence[int],
    perturbed_labels: Sequence[int],
) -> float:
    """Fraction of predictions unchanged after perturbation."""
    if len(clean_labels) != len(perturbed_labels):
        raise ValueError("clean_labels and perturbed_labels must have same length")
    if not clean_labels:
        return 0.0
    return float(np.mean(np.asarray(clean_labels) == np.asarray(perturbed_labels)))
