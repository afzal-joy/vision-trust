"""Tests for detection and segmentation adapters."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from vision_trust.adapters.torch_detector import TorchDetectorAdapter
from vision_trust.adapters.torch_segmentation import TorchSegmentationAdapter
from vision_trust.core.types import (
    DetectionInput,
    DetectionPrediction,
    SegmentationInput,
    SegmentationPrediction,
)


def _image() -> Image.Image:
    return Image.new("RGB", (32, 32), color=(10, 20, 30))


def _identity_transform(image: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0


# ---------------------------------------------------------------- detection


class DictDetector(nn.Module):
    def __init__(self, boxes, scores, labels) -> None:
        super().__init__()
        self._out = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "scores": torch.tensor(scores, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }

    def forward(self, x: torch.Tensor):  # noqa: ANN001
        return self._out


def test_detector_accepts_dict_output() -> None:
    model = DictDetector([[0, 0, 10, 10]], [0.9], [1])
    adapter = TorchDetectorAdapter(model, transform=_identity_transform)
    prediction = adapter.predict([DetectionInput("s1", _image())])[0]
    assert isinstance(prediction, DetectionPrediction)
    assert prediction.boxes.tolist() == [[0.0, 0.0, 10.0, 10.0]]
    assert prediction.scores.tolist() == pytest.approx([0.9])
    assert prediction.labels.tolist() == [1]


def test_detector_accepts_tuple_output() -> None:
    class TupleDetector(nn.Module):
        def forward(self, x):  # noqa: ANN001
            return (
                torch.tensor([[0.0, 0.0, 5.0, 5.0]]),
                torch.tensor([0.7]),
                torch.tensor([3]),
            )

    adapter = TorchDetectorAdapter(TupleDetector(), transform=_identity_transform)
    prediction = adapter.predict([DetectionInput("s1", _image())])[0]
    assert prediction.labels.tolist() == [3]


def test_detector_sorts_by_score_and_filters_threshold() -> None:
    model = DictDetector(
        [[0, 0, 10, 10], [1, 1, 9, 9], [2, 2, 8, 8]],
        [0.2, 0.9, 0.5],
        [1, 1, 1],
    )
    adapter = TorchDetectorAdapter(
        model, transform=_identity_transform, score_threshold=0.3
    )
    prediction = adapter.predict([DetectionInput("s1", _image())])[0]
    assert prediction.scores.tolist() == pytest.approx([0.9, 0.5])


def test_detector_rejects_xywh_boxes() -> None:
    model = DictDetector([[10, 10, 0, 0]], [0.9], [1])
    adapter = TorchDetectorAdapter(model, transform=_identity_transform)
    with pytest.raises(ValueError, match="xyxy"):
        adapter.predict([DetectionInput("s1", _image())])


def test_detector_rejects_mismatched_lengths() -> None:
    model = DictDetector([[0, 0, 10, 10]], [0.9, 0.8], [1])
    adapter = TorchDetectorAdapter(model, transform=_identity_transform)
    with pytest.raises(ValueError, match="mismatched"):
        adapter.predict([DetectionInput("s1", _image())])


def test_detection_input_rejects_box_label_mismatch() -> None:
    with pytest.raises(ValueError, match="equal length"):
        DetectionInput(
            "s1",
            _image(),
            boxes=np.zeros((2, 4)),
            labels=np.zeros(3, dtype=int),
        )


def test_detection_input_rejects_bad_box_shape() -> None:
    with pytest.raises(ValueError, match=r"\[N, 4\]"):
        DetectionInput("s1", _image(), boxes=np.zeros((2, 3)), labels=np.zeros(2))


# ------------------------------------------------------------- segmentation


class LogitsSegmenter(nn.Module):
    def __init__(self, num_classes: int = 3, size: int = 8) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.size = size

    def forward(self, x):  # noqa: ANN001
        return torch.randn(1, self.num_classes, self.size, self.size)


def test_segmenter_produces_mask_and_confidence() -> None:
    adapter = TorchSegmentationAdapter(
        LogitsSegmenter(), transform=_identity_transform, num_classes=3
    )
    prediction = adapter.predict([SegmentationInput("s1", _image())])[0]
    assert isinstance(prediction, SegmentationPrediction)
    assert prediction.semantic_mask.shape == (8, 8)
    assert prediction.pixel_confidence is not None
    assert prediction.pixel_confidence.shape == (8, 8)
    assert float(prediction.pixel_confidence.min()) >= 0.0
    assert float(prediction.pixel_confidence.max()) <= 1.0


def test_segmenter_rejects_class_count_mismatch() -> None:
    adapter = TorchSegmentationAdapter(
        LogitsSegmenter(num_classes=3), transform=_identity_transform, num_classes=5
    )
    with pytest.raises(ValueError, match="classes, expected"):
        adapter.predict([SegmentationInput("s1", _image())])


def test_segmenter_rejects_mask_shape_mismatch() -> None:
    class BadSegmenter(nn.Module):
        def forward(self, x):  # noqa: ANN001
            return torch.zeros(1, 2, 5, 5)

    adapter = TorchSegmentationAdapter(BadSegmenter(), transform=_identity_transform)
    sample = SegmentationInput("s1", _image(), mask=np.zeros((8, 8), dtype=int))
    with pytest.raises(ValueError, match="does not match target mask"):
        adapter.predict([sample])


def test_segmenter_accepts_pretaken_argmax_mask() -> None:
    class MaskSegmenter(nn.Module):
        def forward(self, x):  # noqa: ANN001
            return torch.zeros(1, 6, 6, dtype=torch.long)

    adapter = TorchSegmentationAdapter(MaskSegmenter(), transform=_identity_transform)
    prediction = adapter.predict([SegmentationInput("s1", _image())])[0]
    assert prediction.semantic_mask.shape == (6, 6)
    assert prediction.pixel_confidence is None


def test_segmentation_input_rejects_bad_mask_ndim() -> None:
    with pytest.raises(ValueError, match=r"\[H, W\]"):
        SegmentationInput("s1", _image(), mask=np.zeros((2, 2, 2), dtype=int))


def test_segmentation_prediction_rejects_confidence_shape() -> None:
    with pytest.raises(ValueError, match="must match mask"):
        SegmentationPrediction(
            sample_id="s1",
            semantic_mask=np.zeros((4, 4), dtype=int),
            pixel_confidence=np.zeros((3, 3)),
        )
