"""Callable adapters wrapping arbitrary Python functions without PyTorch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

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


def _ensure_finite(arr: Any, label: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} received non-finite (NaN/Inf) output")


def _softmax_1d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float).reshape(-1)
    shifted = arr - np.max(arr)
    exp = np.exp(shifted)
    out: np.ndarray = exp / np.maximum(exp.sum(), 1e-12)
    return out


class CallableClassifierAdapter(ClassifierAdapter):
    """Wrap any `fn(image) -> logits | probs | dict` into a ClassifierAdapter."""

    name = "callable_classifier"

    def __init__(
        self,
        fn: Callable[[Any], Any],
        *,
        is_logits: bool = True,
        name: str | None = None,
    ) -> None:
        self.fn = fn
        self.is_logits = is_logits
        if name:
            self.name = name

    def predict(
        self, inputs: Sequence[ClassificationInput]
    ) -> list[ClassificationPrediction]:
        preds: list[ClassificationPrediction] = []
        for item in inputs:
            img = open_sample_image(item) if item.image is None else item.image
            out = self.fn(img)
            if isinstance(out, ClassificationPrediction):
                _ensure_finite(out.probs, "CallableClassifierAdapter")
                if out.logits is not None:
                    _ensure_finite(out.logits, "CallableClassifierAdapter")
                preds.append(out)
                continue
            if isinstance(out, dict):
                logits_raw = out.get("logits")
                probs_raw = out.get("probs")
                emb_raw = out.get("embedding")
                if probs_raw is not None:
                    probs = np.asarray(probs_raw, dtype=float).reshape(-1)
                    _ensure_finite(probs, "CallableClassifierAdapter")
                    if logits_raw is not None:
                        logits_arr = np.asarray(logits_raw, dtype=float).reshape(-1)
                        _ensure_finite(logits_arr, "CallableClassifierAdapter")
                        logits_list: list[float] | None = logits_arr.tolist()
                    else:
                        logits_list = None
                elif logits_raw is not None:
                    logits_arr = np.asarray(logits_raw, dtype=float).reshape(-1)
                    _ensure_finite(logits_arr, "CallableClassifierAdapter")
                    probs = _softmax_1d(logits_arr)
                    logits_list = logits_arr.tolist()
                else:
                    raise ValueError("Callable classifier dict missing probs/logits")
                emb_list = (
                    np.asarray(emb_raw, dtype=float).reshape(-1).tolist()
                    if emb_raw is not None
                    else None
                )
            else:
                vec = np.asarray(out, dtype=float).reshape(-1)
                _ensure_finite(vec, "CallableClassifierAdapter")
                if self.is_logits:
                    logits_list = vec.tolist()
                    probs = _softmax_1d(vec)
                else:
                    logits_list = None
                    probs = vec / np.maximum(vec.sum(), 1e-12)
                emb_list = None
            pred_label = int(np.argmax(probs))
            preds.append(
                ClassificationPrediction(
                    sample_id=item.sample_id,
                    probs=probs.tolist(),
                    pred_label=pred_label,
                    confidence=float(probs[pred_label]),
                    logits=logits_list,
                    embedding=emb_list,
                )
            )
        return preds


class CallableDetectorAdapter(DetectorAdapter):
    """Wrap any `fn(image) -> dict | (boxes, scores, labels[, masks])` detector."""

    name = "callable_detector"

    def __init__(
        self,
        fn: Callable[[Any], Any],
        *,
        score_threshold: float = 0.0,
        name: str | None = None,
    ) -> None:
        self.fn = fn
        self.score_threshold = score_threshold
        if name:
            self.name = name

    def predict(self, inputs: Sequence[DetectionInput]) -> list[DetectionPrediction]:
        preds: list[DetectionPrediction] = []
        for item in inputs:
            img = open_sample_image(item) if item.image is None else item.image
            out = self.fn(img)
            if isinstance(out, DetectionPrediction):
                _ensure_finite(out.boxes, "CallableDetectorAdapter")
                _ensure_finite(out.scores, "CallableDetectorAdapter")
                preds.append(out)
                continue
            if isinstance(out, dict):
                boxes = np.asarray(out["boxes"], dtype=float).reshape(-1, 4)
                scores = np.asarray(out["scores"], dtype=float).reshape(-1)
                labels = np.asarray(out["labels"], dtype=int).reshape(-1)
                masks = out.get("masks")
            elif isinstance(out, (tuple, list)) and len(out) >= 3:
                boxes = np.asarray(out[0], dtype=float).reshape(-1, 4)
                scores = np.asarray(out[1], dtype=float).reshape(-1)
                labels = np.asarray(out[2], dtype=int).reshape(-1)
                masks = out[3] if len(out) > 3 else None
            else:
                raise TypeError(
                    "Callable detector must return dict or "
                    "(boxes, scores, labels[, masks])"
                )
            _ensure_finite(boxes, "CallableDetectorAdapter")
            _ensure_finite(scores, "CallableDetectorAdapter")
            masks_arr = np.asarray(masks, dtype=bool) if masks is not None else None
            keep = scores >= self.score_threshold
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            if masks_arr is not None:
                masks_arr = masks_arr[keep]
            order = np.argsort(-scores, kind="stable")
            preds.append(
                DetectionPrediction(
                    sample_id=item.sample_id,
                    boxes=boxes[order],
                    scores=scores[order],
                    labels=labels[order],
                    masks=masks_arr[order] if masks_arr is not None else None,
                )
            )
        return preds


class CallableSegmentationAdapter(SegmentationAdapter):
    """Wrap `fn(image) -> logits [C, H, W] | mask [H, W]` into SegmentationAdapter."""

    name = "callable_segmentation"

    def __init__(
        self,
        fn: Callable[[Any], Any],
        *,
        name: str | None = None,
    ) -> None:
        self.fn = fn
        if name:
            self.name = name

    def predict(
        self, inputs: Sequence[SegmentationInput]
    ) -> list[SegmentationPrediction]:
        preds: list[SegmentationPrediction] = []
        for item in inputs:
            img = open_sample_image(item) if item.image is None else item.image
            out = self.fn(img)
            if isinstance(out, SegmentationPrediction):
                if out.pixel_confidence is not None:
                    _ensure_finite(out.pixel_confidence, "CallableSegmentationAdapter")
                if out.semantic_logits is not None:
                    _ensure_finite(out.semantic_logits, "CallableSegmentationAdapter")
                preds.append(out)
                continue
            logits: np.ndarray | None = None
            if isinstance(out, dict):
                if "semantic_mask" in out:
                    sem = np.asarray(out["semantic_mask"], dtype=np.int64)
                    conf = (
                        np.asarray(out["pixel_confidence"], dtype=np.float32)
                        if out.get("pixel_confidence") is not None
                        else None
                    )
                    if out.get("semantic_logits") is not None:
                        logits = np.asarray(out["semantic_logits"], dtype=np.float32)
                    if conf is not None:
                        _ensure_finite(conf, "CallableSegmentationAdapter")
                    if logits is not None:
                        _ensure_finite(logits, "CallableSegmentationAdapter")
                    preds.append(
                        SegmentationPrediction(
                            sample_id=item.sample_id,
                            semantic_mask=sem,
                            pixel_confidence=conf,
                            semantic_logits=logits,
                        )
                    )
                    continue
                arr = np.asarray(out.get("logits", out.get("out")))
            else:
                arr = np.asarray(out)
            if not np.all(np.isfinite(arr)):
                raise ValueError(
                    "CallableSegmentationAdapter received non-finite (NaN/Inf) output"
                )
            if arr.ndim == 3:
                shifted = arr.astype(np.float32) - arr.max(axis=0, keepdims=True)
                exp = np.exp(shifted)
                probs = exp / np.maximum(exp.sum(axis=0, keepdims=True), 1e-12)
                sem = probs.argmax(axis=0).astype(np.int64)
                conf = probs.max(axis=0).astype(np.float32)
                logits = arr.astype(np.float32)
            elif arr.ndim == 2:
                sem = arr.astype(np.int64)
                conf = np.ones_like(sem, dtype=np.float32)
            else:
                raise ValueError(
                    "Callable segmentation output must have 2 or 3 dims, "
                    f"got {arr.shape}"
                )
            preds.append(
                SegmentationPrediction(
                    sample_id=item.sample_id,
                    semantic_mask=sem,
                    pixel_confidence=conf,
                    semantic_logits=logits,
                )
            )
        return preds
