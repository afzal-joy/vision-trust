"""Capability-matrix tests: unsupported task/metric combinations fail loudly."""

from __future__ import annotations

import pytest

from vision_trust.core.capabilities import require_support, supports
from vision_trust.core.errors import UnsupportedForTask
from vision_trust.core.types import TaskType


def test_accuracy_only_for_classification() -> None:
    assert supports("accuracy", TaskType.CLASSIFICATION)
    assert not supports("accuracy", TaskType.DETECTION)
    with pytest.raises(UnsupportedForTask):
        require_support("accuracy", TaskType.DETECTION)


def test_map_only_for_detection() -> None:
    assert supports("map", TaskType.DETECTION)
    assert not supports("map", TaskType.SEGMENTATION)
    assert not supports("map", TaskType.CLASSIFICATION)


def test_miou_only_for_segmentation() -> None:
    assert supports("miou", TaskType.SEGMENTATION)
    assert not supports("miou", TaskType.DETECTION)


def test_error_message_names_capability_and_task() -> None:
    with pytest.raises(UnsupportedForTask) as exc_info:
        require_support("mahalanobis", TaskType.DETECTION)
    message = str(exc_info.value)
    assert "mahalanobis" in message
    assert "detection" in message
    assert exc_info.value.capability == "mahalanobis"
    assert exc_info.value.task is TaskType.DETECTION


def test_unknown_capability_is_unsupported() -> None:
    assert not supports("does_not_exist", TaskType.CLASSIFICATION)


def test_detection_metrics_reject_classification_task() -> None:
    """The matrix must prevent meaningful-looking cross-task metrics."""
    assert supports("map", TaskType.DETECTION)
    assert not supports("map", TaskType.CLASSIFICATION)
    assert not supports("miou", TaskType.CLASSIFICATION)
    assert supports("miou", TaskType.SEGMENTATION)
    assert not supports("miou", TaskType.DETECTION)
    with pytest.raises(UnsupportedForTask):
        require_support("miou", TaskType.DETECTION)


def test_corruption_applies_to_all_task_families() -> None:
    for task in (
        TaskType.CLASSIFICATION,
        TaskType.DETECTION,
        TaskType.SEGMENTATION,
    ):
        assert supports("corruption", task)
