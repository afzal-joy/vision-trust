"""Canonical task types and prediction schemas for vision-trust."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np


class TaskType(StrEnum):
    """Vision task types supported by the trust layer."""

    CLASSIFICATION = "classification"
    DETECTION = "detection"
    SEGMENTATION = "segmentation"


@dataclass(frozen=True)
class ClassificationInput:
    """A single classification sample and its optional target."""

    sample_id: str
    image: Any
    target: int | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ClassificationPrediction:
    """Model output for a single classification sample."""

    sample_id: str
    probs: list[float]
    pred_label: int
    confidence: float
    logits: list[float] | None = None
    embedding: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DetectionInput:
    """A single detection or instance-segmentation sample with optional ground truth.

    `boxes` and `labels` are parallel sequences. Boxes use absolute pixel
    coordinates in `xyxy` order. Optional `masks` has shape `[N, H, W]` (bool or
    binary uint8) matching `boxes`.
    """

    sample_id: str
    image: Any
    boxes: np.ndarray | None = None
    labels: np.ndarray | None = None
    masks: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.boxes is not None and self.labels is not None:
            if len(self.boxes) != len(self.labels):
                raise ValueError(
                    "DetectionInput boxes and labels must have equal length, "
                    f"got {len(self.boxes)} and {len(self.labels)}"
                )
        if self.boxes is not None and len(self.boxes) > 0:
            if self.boxes.ndim != 2 or self.boxes.shape[1] != 4:
                raise ValueError(
                    "DetectionInput boxes must have shape [N, 4], "
                    f"got {tuple(self.boxes.shape)}"
                )
        if self.masks is not None:
            if self.masks.ndim != 3:
                raise ValueError(
                    "DetectionInput masks must have shape [N, H, W], "
                    f"got {tuple(self.masks.shape)}"
                )
            if self.boxes is not None and len(self.masks) != len(self.boxes):
                raise ValueError(
                    "DetectionInput masks and boxes must have equal length, "
                    f"got {len(self.masks)} and {len(self.boxes)}"
                )


@dataclass(frozen=True)
class DetectionPrediction:
    """Model output for a single detection or instance-segmentation sample.

    Boxes are absolute pixel coordinates in `xyxy` order and are expected to be
    sorted by descending score where the model provides scores.
    """

    sample_id: str
    boxes: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    masks: np.ndarray | None = None
    features: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.scores)
        if len(self.boxes) != n or len(self.labels) != n:
            raise ValueError(
                "DetectionPrediction boxes, scores, and labels must have equal "
                f"length, got {len(self.boxes)}, {n}, {len(self.labels)}"
            )
        if n and (self.boxes.ndim != 2 or self.boxes.shape[1] != 4):
            raise ValueError(
                "DetectionPrediction boxes must have shape [N, 4], "
                f"got {tuple(self.boxes.shape)}"
            )
        if self.masks is not None:
            if self.masks.ndim != 3:
                raise ValueError(
                    "DetectionPrediction masks must have shape [N, H, W], "
                    f"got {tuple(self.masks.shape)}"
                )
            if len(self.masks) != n:
                raise ValueError(
                    "DetectionPrediction masks must match score count, "
                    f"got {len(self.masks)} and {n}"
                )


@dataclass(frozen=True)
class SegmentationInput:
    """A single segmentation sample with an optional ground-truth mask.

    The mask is an integer array of shape `[H, W]` where each value is a class
    index. `ignore_index` (typically 255) marks pixels excluded from scoring.
    """

    sample_id: str
    image: Any
    mask: np.ndarray | None = None
    ignore_index: int = 255
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mask is not None and self.mask.ndim != 2:
            raise ValueError(
                "SegmentationInput mask must have shape [H, W], "
                f"got {tuple(self.mask.shape)}"
            )


@dataclass(frozen=True)
class SegmentationPrediction:
    """Model output for a single segmentation sample."""

    sample_id: str
    semantic_mask: np.ndarray
    pixel_confidence: np.ndarray | None = None
    semantic_logits: np.ndarray | None = None
    embedding_map: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.semantic_mask.ndim != 2:
            raise ValueError(
                "SegmentationPrediction semantic_mask must have shape [H, W], "
                f"got {tuple(self.semantic_mask.shape)}"
            )
        if (
            self.pixel_confidence is not None
            and self.pixel_confidence.shape != self.semantic_mask.shape
        ):
            raise ValueError(
                "SegmentationPrediction pixel_confidence shape must match mask: "
                f"{self.pixel_confidence.shape} vs {self.semantic_mask.shape}"
            )
