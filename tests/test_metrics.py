"""Golden-fixture tests for core metrics."""

from __future__ import annotations

import numpy as np

from vision_trust.metrics.abstention import (
    selective_prediction_curve,
    threshold_abstention,
)
from vision_trust.metrics.calibration import compute_calibration_metrics
from vision_trust.metrics.ood import compute_ood_metrics
from vision_trust.metrics.robustness import agreement_rate, compute_robustness_metrics


def test_calibration_metrics_known_case() -> None:
    probs = np.array(
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.7, 0.3],
            [0.6, 0.4],
        ],
        dtype=float,
    )
    targets = np.array([0, 0, 1, 1], dtype=int)
    m = compute_calibration_metrics(probs, targets, n_bins=5)
    assert np.isclose(m.accuracy, 0.5)
    assert 0.0 <= m.ece <= 1.0
    assert m.brier > 0.0


def test_ood_metrics_separable_scores() -> None:
    id_scores = np.array([0.9, 0.8, 0.95, 0.85])
    ood_scores = np.array([0.1, 0.2, 0.15, 0.05])
    m = compute_ood_metrics(id_scores, ood_scores)
    assert m.auroc == 1.0
    assert m.fpr_at_95_tpr == 0.0


def test_robustness_aggregation() -> None:
    m = compute_robustness_metrics(
        clean_accuracy=0.9,
        corrupted_accuracy={"noise": {1: 0.8, 2: 0.6}, "blur": {1: 0.7, 2: 0.5}},
    )
    assert np.isclose(m.mean_corruption_accuracy, 0.65)
    assert np.isclose(m.relative_drop, 0.25)


def test_threshold_abstention_policy() -> None:
    scores = np.array([0.9, 0.8, 0.4, 0.2])
    correct = np.array([True, False, True, False])
    result = threshold_abstention(scores, correct, threshold=0.5)
    assert result.abstain.tolist() == [False, False, True, True]
    assert np.isclose(result.coverage, 0.5)
    assert np.isclose(result.selective_accuracy, 0.5)
    assert np.isclose(result.selective_risk, 0.5)


def test_selective_prediction_curve_shape() -> None:
    scores = np.array([0.9, 0.8, 0.4, 0.2])
    correct = np.array([True, False, True, False])
    curve = selective_prediction_curve(scores, correct, thresholds=[0.0, 0.5, 1.0])
    assert len(curve) == 3
    assert curve[0]["coverage"] == 1.0
    assert curve[2]["coverage"] == 0.0


def test_perturbation_agreement_rate() -> None:
    assert agreement_rate([1, 2, 3], [1, 2, 2]) == 2 / 3
