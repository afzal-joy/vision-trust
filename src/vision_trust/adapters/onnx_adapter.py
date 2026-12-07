"""ONNX Runtime adapters for classification, detection, and semantic segmentation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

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


def _load_session(model_or_session: str | Path | Any) -> Any:
    if hasattr(model_or_session, "run") and hasattr(model_or_session, "get_inputs"):
        return model_or_session
    import importlib

    try:
        ort: Any = importlib.import_module("onnxruntime")
    except ImportError as exc:
        raise ImportError(
            "ONNX adapters require the 'onnx' extra. "
            "Install with: pip install 'vision-trust[onnx]'"
        ) from exc
    return ort.InferenceSession(str(model_or_session))


def _default_chw(
    image: Any,
    size: tuple[int, int] | None = None,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    pil = image if isinstance(image, Image.Image) else Image.fromarray(image)
    pil = pil.convert("RGB")
    if size is not None:
        pil = pil.resize((size[1], size[0]), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    norm = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(
        std, dtype=np.float32
    )
    return np.asarray(np.transpose(norm, (2, 0, 1))[None, ...], dtype=np.float32)


class ONNXClassifierAdapter(ClassifierAdapter):
    """Run ONNX classification sessions without needing PyTorch."""

    name = "onnx_classifier"

    def __init__(
        self,
        model_or_session: str | Path | Any,
        *,
        preprocess: Callable[[Any], np.ndarray] | None = None,
        image_size: tuple[int, int] = (224, 224),
        class_names: list[str] | None = None,
    ) -> None:
        self.session = _load_session(model_or_session)
        self.input_name = self.session.get_inputs()[0].name
        self.preprocess = preprocess
        self.image_size = image_size
        self.class_names = class_names

    def predict(
        self, inputs: Sequence[ClassificationInput]
    ) -> list[ClassificationPrediction]:
        preds: list[ClassificationPrediction] = []
        for item in inputs:
            img = open_sample_image(item) if item.image is None else item.image
            arr = (
                self.preprocess(img)
                if self.preprocess is not None
                else _default_chw(img, size=self.image_size)
            )
            if arr.ndim == 3:
                arr = arr[None, ...]
            logits = np.asarray(
                self.session.run(None, {self.input_name: arr.astype(np.float32)})[0],
                dtype=float,
            ).reshape(-1)
            shifted = logits - logits.max()
            exp = np.exp(shifted)
            probs = exp / np.maximum(exp.sum(), 1e-12)
            pred_label = int(np.argmax(probs))
            preds.append(
                ClassificationPrediction(
                    sample_id=item.sample_id,
                    probs=probs.tolist(),
                    pred_label=pred_label,
                    confidence=float(probs[pred_label]),
                    logits=logits.tolist(),
                )
            )
        return preds


class ONNXDetectorAdapter(DetectorAdapter):
    """Run ONNX object detection sessions returning boxes/scores/labels."""

    name = "onnx_detector"

    def __init__(
        self,
        model_or_session: str | Path | Any,
        *,
        preprocess: Callable[[Any], np.ndarray] | None = None,
        postprocess: Callable[[list[Any], Any], tuple[Any, ...]] | None = None,
        score_threshold: float = 0.0,
    ) -> None:
        self.session = _load_session(model_or_session)
        self.input_name = self.session.get_inputs()[0].name
        self.preprocess = preprocess
        self.postprocess = postprocess
        self.score_threshold = score_threshold

    def predict(self, inputs: Sequence[DetectionInput]) -> list[DetectionPrediction]:
        preds: list[DetectionPrediction] = []
        for item in inputs:
            img = open_sample_image(item) if item.image is None else item.image
            arr = (
                self.preprocess(img)
                if self.preprocess is not None
                else _default_chw(img, size=None)
            )
            if arr.ndim == 3:
                arr = arr[None, ...]
            outputs = self.session.run(None, {self.input_name: arr.astype(np.float32)})
            if self.postprocess is not None:
                parsed = self.postprocess(outputs, img)
            elif len(outputs) >= 3:
                parsed = (outputs[0], outputs[1], outputs[2])
            else:
                raise ValueError(
                    "ONNX detector expected at least 3 output tensors "
                    "(boxes, scores, labels) or a postprocess fn"
                )
            boxes = np.asarray(parsed[0], dtype=float).reshape(-1, 4)
            scores = np.asarray(parsed[1], dtype=float).reshape(-1)
            labels = np.asarray(parsed[2], dtype=int).reshape(-1)
            masks = (
                np.asarray(parsed[3], dtype=bool)
                if len(parsed) > 3 and parsed[3] is not None
                else None
            )
            keep = scores >= self.score_threshold
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            if masks is not None:
                masks = masks[keep]
            order = np.argsort(-scores, kind="stable")
            preds.append(
                DetectionPrediction(
                    sample_id=item.sample_id,
                    boxes=boxes[order],
                    scores=scores[order],
                    labels=labels[order],
                    masks=masks[order] if masks is not None else None,
                )
            )
        return preds


class ONNXSegmentationAdapter(SegmentationAdapter):
    """Run ONNX semantic segmentation sessions without needing PyTorch."""

    name = "onnx_segmentation"

    def __init__(
        self,
        model_or_session: str | Path | Any,
        *,
        preprocess: Callable[[Any], np.ndarray] | None = None,
    ) -> None:
        self.session = _load_session(model_or_session)
        self.input_name = self.session.get_inputs()[0].name
        self.preprocess = preprocess

    def predict(
        self, inputs: Sequence[SegmentationInput]
    ) -> list[SegmentationPrediction]:
        preds: list[SegmentationPrediction] = []
        for item in inputs:
            img = open_sample_image(item) if item.image is None else item.image
            arr = (
                self.preprocess(img)
                if self.preprocess is not None
                else _default_chw(img, size=None)
            )
            if arr.ndim == 3:
                arr = arr[None, ...]
            logits = np.asarray(
                self.session.run(None, {self.input_name: arr.astype(np.float32)})[0],
                dtype=np.float32,
            )
            if logits.ndim == 4:
                logits = logits[0]
            shifted = logits - logits.max(axis=0, keepdims=True)
            exp = np.exp(shifted)
            probs = exp / np.maximum(exp.sum(axis=0, keepdims=True), 1e-12)
            preds.append(
                SegmentationPrediction(
                    sample_id=item.sample_id,
                    semantic_mask=probs.argmax(axis=0).astype(np.int64),
                    pixel_confidence=probs.max(axis=0).astype(np.float32),
                    semantic_logits=logits,
                )
            )
        return preds
