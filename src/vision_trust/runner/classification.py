"""Task-aware inference runners for vision-trust."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TypeVar

from vision_trust.adapters.base import (
    ClassifierAdapter,
    DetectorAdapter,
    SegmentationAdapter,
)
from vision_trust.core.types import (
    ClassificationInput,
    ClassificationPrediction,
    DetectionInput,
    DetectionPrediction,
    SegmentationInput,
    SegmentationPrediction,
)
from vision_trust.data._image_io import open_sample_image

_T = TypeVar("_T", ClassificationInput, DetectionInput, SegmentationInput)


def _hydrate_batch(batch: Sequence[_T]) -> list[_T]:
    """Open images for a single batch without pinning the whole dataset in RAM."""
    return [
        replace(item, image=open_sample_image(item)) if item.image is None else item
        for item in batch
    ]


def run_classification_inference(
    adapter: ClassifierAdapter,
    inputs: Sequence[ClassificationInput],
    batch_size: int = 32,
    *,
    on_batch: Callable[[int, int], None] | None = None,
) -> list[ClassificationPrediction]:
    """Run batched classification inference through an adapter."""
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    predictions: list[ClassificationPrediction] = []
    total = len(inputs)
    for start in range(0, total, batch_size):
        batch = _hydrate_batch(inputs[start : start + batch_size])
        predictions.extend(adapter.predict(batch))
        if on_batch is not None:
            on_batch(len(predictions), total)
    return predictions


def run_detection_inference(
    adapter: DetectorAdapter,
    inputs: Sequence[DetectionInput],
    batch_size: int = 8,
    *,
    on_batch: Callable[[int, int], None] | None = None,
) -> list[DetectionPrediction]:
    """Run detection inference over a sequence of inputs."""
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    predictions: list[DetectionPrediction] = []
    total = len(inputs)
    for start in range(0, total, batch_size):
        batch = _hydrate_batch(inputs[start : start + batch_size])
        predictions.extend(adapter.predict(batch))
        if on_batch is not None:
            on_batch(len(predictions), total)
    return predictions


def run_segmentation_inference(
    adapter: SegmentationAdapter,
    inputs: Sequence[SegmentationInput],
    batch_size: int = 8,
    *,
    on_batch: Callable[[int, int], None] | None = None,
) -> list[SegmentationPrediction]:
    """Run segmentation inference over a sequence of inputs."""
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    predictions: list[SegmentationPrediction] = []
    total = len(inputs)
    for start in range(0, total, batch_size):
        batch = _hydrate_batch(inputs[start : start + batch_size])
        predictions.extend(adapter.predict(batch))
        if on_batch is not None:
            on_batch(len(predictions), total)
    return predictions
