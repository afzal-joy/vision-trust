"""PyTorch object-detection adapter for vision-trust."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from vision_trust.adapters.base import DetectorAdapter
from vision_trust.core.types import DetectionInput, DetectionPrediction
from vision_trust.data._image_io import open_sample_image

DetectorOutput = dict[str, Any]


class TorchDetectorAdapter(DetectorAdapter):
    """Wrap a PyTorch detector producing a dict or (boxes, scores, labels) tuple.

    Expected dict keys: `boxes`, `scores`, `labels`, and optionally `masks`.
    Boxes are absolute pixel coordinates in `xyxy` order.
    """

    name = "torch_detector"

    def __init__(
        self,
        model: nn.Module | Callable[[torch.Tensor], DetectorOutput],
        transform: Callable[[Any], torch.Tensor] | None = None,
        device: str | torch.device = "cpu",
        score_threshold: float = 0.0,
        max_detections: int | None = None,
    ) -> None:
        self.model = model
        self.transform = transform
        self.device = torch.device(device)
        if not 0.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold must be between 0 and 1")
        if max_detections is not None and max_detections <= 0:
            raise ValueError("max_detections must be > 0")
        self.score_threshold = score_threshold
        self.max_detections = max_detections

        if isinstance(self.model, nn.Module):
            self.model.to(self.device)
            self.model.eval()

    def _prepare(self, item: DetectionInput) -> torch.Tensor:
        image: Any = open_sample_image(item) if item.image is None else item.image
        if self.transform is not None:
            image = self.transform(image)
        if not isinstance(image, torch.Tensor):
            raise TypeError("Detection image must be a torch.Tensor after transform")
        return image.to(self.device)

    def _extract(self, output: Any) -> tuple[Any, Any, Any, Any]:
        if (
            isinstance(output, (list, tuple))
            and len(output) == 1
            and isinstance(output[0], dict)
        ):
            output = output[0]
        if isinstance(output, dict):
            boxes = output.get("boxes")
            scores = output.get("scores")
            labels = output.get("labels")
            masks = output.get("masks")
        elif isinstance(output, (tuple, list)) and len(output) >= 3:
            boxes, scores, labels = output[0], output[1], output[2]
            masks = output[3] if len(output) > 3 else None
        else:
            raise TypeError(
                "Detector output must be a dict or a (boxes, scores, labels) tuple"
            )
        if boxes is None or scores is None or labels is None:
            raise ValueError("Detector output is missing boxes, scores, or labels")
        return boxes, scores, labels, masks

    @staticmethod
    def _to_numpy(value: Any) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    def predict(self, inputs: Sequence[DetectionInput]) -> list[DetectionPrediction]:
        predictions: list[DetectionPrediction] = []
        was_training = False
        if isinstance(self.model, nn.Module):
            was_training = self.model.training
            self.model.eval()
        try:
            with torch.no_grad():
                for item in inputs:
                    batch = self._prepare(item).unsqueeze(0)
                    output = self.model(batch)
                    predictions.append(self._to_prediction(item, output))
        finally:
            if isinstance(self.model, nn.Module) and was_training:
                self.model.train()
        return predictions

    def _to_prediction(self, item: DetectionInput, output: Any) -> DetectionPrediction:
        raw_boxes, raw_scores, raw_labels, raw_masks = self._extract(output)
        boxes = np.asarray(self._to_numpy(raw_boxes), dtype=float).reshape(-1, 4)
        scores = np.asarray(self._to_numpy(raw_scores), dtype=float).reshape(-1)
        labels = np.asarray(self._to_numpy(raw_labels)).reshape(-1)
        masks = (
            self._normalize_masks(self._to_numpy(raw_masks))
            if raw_masks is not None
            else None
        )

        if not (len(boxes) == len(scores) == len(labels)):
            raise ValueError(
                "Detector returned mismatched boxes/scores/labels lengths: "
                f"{len(boxes)}, {len(scores)}, {len(labels)}"
            )
        if len(boxes) and (
            np.any(boxes[:, 2] < boxes[:, 0]) or np.any(boxes[:, 3] < boxes[:, 1])
        ):
            raise ValueError(
                "Detector boxes are not valid xyxy (x2 < x1 or y2 < y1); "
                "convert xywh outputs before using this adapter"
            )

        keep = scores >= self.score_threshold
        if self.max_detections is not None:
            order = np.argsort(-scores)[: self.max_detections]
            keep = np.zeros(len(scores), dtype=bool)
            keep[order] = True
            keep &= scores >= self.score_threshold
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        if masks is not None:
            masks = masks[keep]

        order = np.argsort(-scores, kind="stable")
        return DetectionPrediction(
            sample_id=item.sample_id,
            boxes=boxes[order],
            scores=scores[order],
            labels=labels[order],
            masks=masks[order] if masks is not None else None,
            metadata={
                "image_size": _image_size(item.image) or item.metadata.get("image_size")
            },
        )

    @staticmethod
    def _normalize_masks(raw: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        arr = np.asarray(raw)
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0]
        if arr.ndim != 3:
            raise ValueError(
                "Detector masks must have shape [N, H, W] or [N, 1, H, W], "
                f"got {tuple(arr.shape)}"
            )
        if np.issubdtype(arr.dtype, np.floating):
            return arr >= threshold
        return arr.astype(bool)


def _image_size(image: Any) -> tuple[int, int] | None:
    if hasattr(image, "size") and isinstance(image.size, tuple):
        width, height = image.size
        return (int(width), int(height))
    shape = getattr(image, "shape", None)
    if shape is not None and len(shape) >= 2:
        return (int(shape[-1]), int(shape[-2]))
    return None
