"""Base adapter interfaces for vision-trust."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from vision_trust.core.types import (
    ClassificationInput,
    ClassificationPrediction,
    DetectionInput,
    DetectionPrediction,
    SegmentationInput,
    SegmentationPrediction,
)


class ClassifierAdapter(ABC):
    """Adapter interface for classification models."""

    name: str = "classifier"

    @abstractmethod
    def predict(
        self, inputs: Sequence[ClassificationInput]
    ) -> list[ClassificationPrediction]:
        """Run inference and return canonical classification predictions."""


class DetectorAdapter(ABC):
    """Adapter interface for object-detection models."""

    name: str = "detector"

    @abstractmethod
    def predict(self, inputs: Sequence[DetectionInput]) -> list[DetectionPrediction]:
        """Run inference and return canonical detection predictions."""


class SegmentationAdapter(ABC):
    """Adapter interface for semantic-segmentation models."""

    name: str = "segmentation"

    @abstractmethod
    def predict(
        self, inputs: Sequence[SegmentationInput]
    ) -> list[SegmentationPrediction]:
        """Run inference and return canonical segmentation predictions."""
