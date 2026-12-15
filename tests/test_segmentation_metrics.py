"""Known-answer tests for segmentation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from vision_trust.metrics.segmentation import compute_segmentation_metrics


def test_perfect_prediction() -> None:
    mask = np.array([[0, 0], [1, 1]])
    metrics = compute_segmentation_metrics([mask], [mask])
    assert metrics.miou == pytest.approx(1.0)
    assert metrics.dice == pytest.approx(1.0)
    assert metrics.pixel_accuracy == pytest.approx(1.0)


def test_completely_wrong_prediction() -> None:
    prediction = np.array([[1, 1], [1, 1]])
    target = np.array([[0, 0], [0, 0]])
    metrics = compute_segmentation_metrics([prediction], [target])
    assert metrics.miou == pytest.approx(0.0)
    assert metrics.pixel_accuracy == pytest.approx(0.0)


def test_half_correct_miou_known_value() -> None:
    prediction = np.array([[0, 0], [1, 1]])
    target = np.array([[0, 0], [0, 0]])
    metrics = compute_segmentation_metrics([prediction], [target])
    # class 0: inter=2, union=4 -> 0.5 ; class 1: inter=0, union=2 -> 0.0
    assert metrics.per_class_iou[0] == pytest.approx(0.5)
    assert metrics.per_class_iou[1] == pytest.approx(0.0)
    assert metrics.miou == pytest.approx(0.25)


def test_ignore_index_pixels_excluded() -> None:
    prediction = np.array([[0, 1], [1, 1]])
    target = np.array([[0, 255], [255, 255]])
    metrics = compute_segmentation_metrics([prediction], [target], ignore_index=255)
    assert metrics.n_pixels == 1
    assert metrics.pixel_accuracy == pytest.approx(1.0)


def test_mismatched_shapes_rejected() -> None:
    with pytest.raises(ValueError, match="shapes must match"):
        compute_segmentation_metrics([np.zeros((2, 2))], [np.zeros((3, 3))])


def test_aggregates_across_images() -> None:
    masks = [np.array([[0, 0]]), np.array([[1, 1]])]
    metrics = compute_segmentation_metrics(masks, masks)
    assert metrics.n_images == 2
    assert metrics.miou == pytest.approx(1.0)
