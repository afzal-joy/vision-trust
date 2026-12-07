"""Ultralytics YOLO / YOLO-seg detector and instance-segmentation adapter."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

from vision_trust.adapters.base import DetectorAdapter
from vision_trust.core.types import DetectionInput, DetectionPrediction
from vision_trust.data._image_io import open_sample_image


class UltralyticsDetectorAdapter(DetectorAdapter):
    """Wrap a YOLO / YOLO-seg model (box detection or instance segmentation).

    Accepts either an instantiated `ultralytics.YOLO` object or a `.pt` weights
    path / model name loaded via `ultralytics.YOLO(model)`.
    """

    name = "ultralytics_detector"

    def __init__(
        self,
        model: Any,
        *,
        conf: float = 0.25,
        iou: float = 0.7,
        device: str | None = None,
        mask_threshold: float = 0.5,
        allowed_labels: set[int] | None = None,
        label_remap: dict[int, int] | None = None,
    ) -> None:
        if isinstance(model, str):
            import importlib

            try:
                ultra: Any = importlib.import_module("ultralytics")
            except ImportError as exc:
                raise ImportError(
                    "UltralyticsDetectorAdapter requires the 'ultralytics' extra. "
                    "Install with: pip install 'vision-trust[ultralytics]'"
                ) from exc
            model = ultra.YOLO(model)
        self.model = model
        self.score_threshold = conf
        self.iou = iou
        self.device = device
        self.mask_threshold = mask_threshold
        self.allowed_labels = allowed_labels
        self.label_remap = label_remap

    def predict(self, inputs: Sequence[DetectionInput]) -> list[DetectionPrediction]:
        preds: list[DetectionPrediction] = []
        for item in inputs:
            img = open_sample_image(item) if item.image is None else item.image
            kwargs: dict[str, Any] = {
                "conf": self.score_threshold,
                "iou": self.iou,
                "verbose": False,
            }
            if self.device is not None:
                kwargs["device"] = self.device
            results = self.model.predict(img, **kwargs)
            res = results[0] if isinstance(results, (list, tuple)) else results
            boxes_obj = getattr(res, "boxes", None)
            if boxes_obj is None or len(boxes_obj.xyxy) == 0:
                preds.append(
                    DetectionPrediction(
                        sample_id=item.sample_id,
                        boxes=np.zeros((0, 4), dtype=float),
                        scores=np.zeros(0, dtype=float),
                        labels=np.zeros(0, dtype=int),
                    )
                )
                continue

            boxes = _to_np(boxes_obj.xyxy).astype(float).reshape(-1, 4)
            scores = _to_np(boxes_obj.conf).astype(float).reshape(-1)
            labels = _to_np(boxes_obj.cls).astype(int).reshape(-1)

            keep = np.ones(len(scores), dtype=bool)
            if self.allowed_labels is not None:
                keep &= np.isin(labels, list(self.allowed_labels))
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            if self.label_remap:
                labels = np.asarray(
                    [self.label_remap.get(int(lbl), int(lbl)) for lbl in labels],
                    dtype=int,
                )

            masks_obj = getattr(res, "masks", None)
            masks_out: np.ndarray | None = None
            if masks_obj is not None and getattr(masks_obj, "data", None) is not None:
                if hasattr(img, "size"):
                    orig_w, orig_h = int(img.size[0]), int(img.size[1])
                else:
                    img_arr = np.asarray(img)
                    orig_w, orig_h = int(img_arr.shape[1]), int(img_arr.shape[0])
                raw_m = _to_np(masks_obj.data)[keep]
                if raw_m.ndim == 3:
                    resized = []
                    for m in raw_m:
                        b = m >= self.mask_threshold
                        if b.shape != (orig_h, orig_w):
                            b = (
                                np.asarray(
                                    Image.fromarray(b.astype(np.uint8) * 255).resize(
                                        (orig_w, orig_h),
                                        resample=Image.Resampling.NEAREST,
                                    )
                                )
                                > 127
                            )
                        resized.append(b)
                    masks_out = (
                        np.stack(resized, axis=0)
                        if resized
                        else np.zeros((0, orig_h, orig_w), dtype=bool)
                    )

            order = np.argsort(-scores, kind="stable")
            preds.append(
                DetectionPrediction(
                    sample_id=item.sample_id,
                    boxes=boxes[order],
                    scores=scores[order],
                    labels=labels[order],
                    masks=masks_out[order] if masks_out is not None else None,
                )
            )
        return preds


def _to_np(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        return np.asarray(val.detach().cpu().numpy())
    return np.asarray(val)
