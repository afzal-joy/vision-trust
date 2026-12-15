"""Known-answer tests for detection metrics (COCO-style mAP)."""

from __future__ import annotations

import numpy as np
import pytest

from vision_trust.metrics.detection import box_iou, compute_detection_metrics


def _pred(boxes, scores, labels) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.asarray(boxes, dtype=float).reshape(-1, 4),
        np.asarray(scores, dtype=float),
        np.asarray(labels, dtype=int),
    )


def _gt(boxes, labels) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(boxes, dtype=float).reshape(-1, 4),
        np.asarray(labels, dtype=int),
    )


def test_perfect_match_gives_map_one() -> None:
    metrics = compute_detection_metrics(
        [_pred([[0, 0, 10, 10]], [0.9], [1])],
        [_gt([[0, 0, 10, 10]], [1])],
    )
    assert metrics.map == pytest.approx(1.0)
    assert metrics.map50 == pytest.approx(1.0)


def test_no_predictions_gives_zero() -> None:
    metrics = compute_detection_metrics(
        [_pred([], [], [])],
        [_gt([[0, 0, 10, 10]], [1])],
    )
    assert metrics.map == 0.0
    assert metrics.n_predictions == 0


def test_false_positive_ranked_above_true_positive_lowers_ap() -> None:
    # COCO's precision envelope only penalises false positives that outrank a
    # true positive, so the FP must sit at the top of the ranking.
    metrics = compute_detection_metrics(
        [
            _pred(
                [[50, 50, 60, 60], [0, 0, 10, 10]],
                [0.95, 0.90],
                [1, 1],
            )
        ],
        [_gt([[0, 0, 10, 10]], [1])],
    )
    assert metrics.map50 == pytest.approx(0.5)
    assert metrics.n_predictions == 2


def test_false_positive_below_true_positive_does_not_lower_ap() -> None:
    # Documented COCO behaviour: trailing false positives are free because the
    # precision envelope is monotone. This is intentional, not a bug.
    metrics = compute_detection_metrics(
        [
            _pred(
                [[0, 0, 10, 10], [50, 50, 60, 60]],
                [0.90, 0.80],
                [1, 1],
            )
        ],
        [_gt([[0, 0, 10, 10]], [1])],
    )
    assert metrics.map50 == pytest.approx(1.0)


def test_duplicate_lower_ranked_does_not_change_ap_under_coco_envelope() -> None:
    # Two predictions for one ground truth. The second is a false positive but is
    # ranked below the true positive, so COCO's monotone precision envelope leaves
    # AP unchanged. Duplicates only cost AP when they outrank the true positive.
    metrics = compute_detection_metrics(
        [_pred([[0, 0, 10, 10], [0, 0, 10, 10]], [0.95, 0.90], [1, 1])],
        [_gt([[0, 0, 10, 10]], [1])],
    )
    assert metrics.map50 == pytest.approx(1.0)
    assert metrics.n_predictions == 2


def test_duplicate_higher_ranked_halves_ap() -> None:
    # If the duplicate outranks the match, the first (matched) prediction is the
    # false positive and AP drops.
    metrics = compute_detection_metrics(
        [_pred([[50, 50, 60, 60], [0, 0, 10, 10]], [0.95, 0.90], [1, 1])],
        [_gt([[0, 0, 10, 10]], [1])],
    )
    assert metrics.map50 == pytest.approx(0.5)


def test_iou_exactly_half_matches_at_050_only() -> None:
    # IoU = 0.5 exactly: matches the 0.50 threshold, fails every higher one.
    metrics = compute_detection_metrics(
        [_pred([[0, 0, 10, 10]], [0.9], [1])],
        [_gt([[0, 0, 10, 20]], [1])],
    )
    assert metrics.map50 == pytest.approx(1.0)
    assert metrics.map == pytest.approx(0.1)


def test_class_without_ground_truth_is_excluded() -> None:
    metrics = compute_detection_metrics(
        [_pred([[0, 0, 10, 10]], [0.9], [1])],
        [_gt([[0, 0, 10, 10]], [1])],
    )
    assert set(metrics.per_class_ap) == {1}


def test_box_iou_known_values() -> None:
    assert box_iou(np.array([0, 0, 10, 10]), np.array([[0, 0, 10, 10]]))[
        0
    ] == pytest.approx(1.0)
    assert box_iou(np.array([0, 0, 10, 10]), np.array([[10, 10, 20, 20]]))[
        0
    ] == pytest.approx(0.0)


def test_rejects_invalid_xyxy() -> None:
    with pytest.raises(ValueError, match="xyxy"):
        compute_detection_metrics(
            [_pred([[10, 10, 0, 0]], [0.9], [1])],
            [_gt([[0, 0, 10, 10]], [1])],
        )


def test_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="equal length"):
        compute_detection_metrics(
            [_pred([[0, 0, 10, 10]], [0.9, 0.8], [1])],
            [_gt([[0, 0, 10, 10]], [1])],
        )
