"""Adapters for Hugging Face transformers vision models (ViT, DETR, SegFormer)."""

from __future__ import annotations

from collections.abc import Sequence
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


def _require_transformers() -> Any:
    import importlib

    try:
        return importlib.import_module("transformers")
    except ImportError as exc:
        raise ImportError(
            "Hugging Face adapters require the 'hf' extra. "
            "Install with: pip install 'vision-trust[hf]'"
        ) from exc


class HuggingFaceClassifierAdapter(ClassifierAdapter):
    """Wrap Hugging Face image classification models (ViT, Swin, ConvNeXt)."""

    name = "hf_classifier"

    def __init__(
        self,
        model: Any,
        processor: Any | None = None,
        *,
        device: str = "cpu",
        class_names: list[str] | None = None,
    ) -> None:
        if processor is None or isinstance(model, str):
            transformers = _require_transformers()
            if isinstance(model, str):
                model_id = model
                model = transformers.AutoModelForImageClassification.from_pretrained(
                    model_id
                )
                if processor is None:
                    processor = transformers.AutoImageProcessor.from_pretrained(
                        model_id
                    )
            else:
                raise ValueError(
                    "processor is required when passing an instantiated "
                    "Hugging Face model"
                )
        self.model = model
        self.processor = processor
        self.device = device
        self.class_names = class_names
        if hasattr(self.model, "to"):
            self.model.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()

    def predict(
        self, inputs: Sequence[ClassificationInput]
    ) -> list[ClassificationPrediction]:
        import torch

        preds: list[ClassificationPrediction] = []
        with torch.no_grad():
            for item in inputs:
                img = open_sample_image(item) if item.image is None else item.image
                if self.processor is not None:
                    encoded = self.processor(images=img, return_tensors="pt")
                    encoded = {
                        k: v.to(self.device) if hasattr(v, "to") else v
                        for k, v in encoded.items()
                    }
                    out = self.model(**encoded)
                else:
                    out = self.model(img)
                logits_t = out.logits if hasattr(out, "logits") else out
                logits_np = logits_t[0].detach().cpu().numpy().astype(float)
                shifted = logits_np - logits_np.max()
                exp = np.exp(shifted)
                probs = exp / np.maximum(exp.sum(), 1e-12)
                pred_label = int(np.argmax(probs))
                preds.append(
                    ClassificationPrediction(
                        sample_id=item.sample_id,
                        probs=probs.tolist(),
                        pred_label=pred_label,
                        confidence=float(probs[pred_label]),
                        logits=logits_np.tolist(),
                    )
                )
        return preds


class HuggingFaceDetectorAdapter(DetectorAdapter):
    """Wrap any Hugging Face object detector (DETR, RT-DETR, YOLOS, DeformableDETR)."""

    name = "hf_detector"

    def __init__(
        self,
        model: Any,
        processor: Any | None = None,
        *,
        score_threshold: float = 0.25,
        device: str = "cpu",
        allowed_labels: set[int] | None = None,
        label_remap: dict[int, int] | None = None,
    ) -> None:
        if processor is None or isinstance(model, str):
            transformers = _require_transformers()
            if isinstance(model, str):
                model_id = model
                model = transformers.AutoModelForObjectDetection.from_pretrained(
                    model_id
                )
                if processor is None:
                    processor = transformers.AutoImageProcessor.from_pretrained(
                        model_id
                    )
            else:
                raise ValueError(
                    "processor is required when passing an instantiated "
                    "Hugging Face model"
                )
        self.model = model
        self.processor = processor
        self.score_threshold = score_threshold
        self.device = device
        self.allowed_labels = allowed_labels
        self.label_remap = label_remap
        if hasattr(self.model, "to"):
            self.model.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()

    def predict(self, inputs: Sequence[DetectionInput]) -> list[DetectionPrediction]:
        import torch

        preds: list[DetectionPrediction] = []
        with torch.no_grad():
            for item in inputs:
                img = open_sample_image(item) if item.image is None else item.image
                encoded = self.processor(images=img, return_tensors="pt")
                encoded = {
                    k: v.to(self.device) if hasattr(v, "to") else v
                    for k, v in encoded.items()
                }
                outputs = self.model(**encoded)
                if hasattr(img, "size"):
                    target_w, target_h = int(img.size[0]), int(img.size[1])
                else:
                    img_arr = np.asarray(img)
                    target_h, target_w = int(img_arr.shape[0]), int(img_arr.shape[1])
                processed = self.processor.post_process_object_detection(
                    outputs,
                    threshold=self.score_threshold,
                    target_sizes=torch.tensor([[target_h, target_w]]),
                )[0]
                boxes = (
                    processed["boxes"]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(float)
                    .reshape(-1, 4)
                )
                scores = (
                    processed["scores"].detach().cpu().numpy().astype(float).reshape(-1)
                )
                labels = (
                    processed["labels"].detach().cpu().numpy().astype(int).reshape(-1)
                )
                if self.allowed_labels is not None:
                    keep = np.isin(labels, list(self.allowed_labels))
                    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
                if self.label_remap:
                    labels = np.asarray(
                        [self.label_remap.get(int(lbl), int(lbl)) for lbl in labels],
                        dtype=int,
                    )
                order = np.argsort(-scores, kind="stable")
                preds.append(
                    DetectionPrediction(
                        sample_id=item.sample_id,
                        boxes=boxes[order],
                        scores=scores[order],
                        labels=labels[order],
                    )
                )
        return preds


class HuggingFaceSegmentationAdapter(SegmentationAdapter):
    """Wrap Hugging Face semantic segmentation models (SegFormer, DPT, UPerNet)."""

    name = "hf_segmentation"

    def __init__(
        self,
        model: Any,
        processor: Any | None = None,
        *,
        device: str = "cpu",
    ) -> None:
        if processor is None or isinstance(model, str):
            transformers = _require_transformers()
            if isinstance(model, str):
                model_id = model
                model = transformers.AutoModelForSemanticSegmentation.from_pretrained(
                    model_id
                )
                if processor is None:
                    processor = transformers.AutoImageProcessor.from_pretrained(
                        model_id
                    )
            else:
                raise ValueError(
                    "processor is required when passing an instantiated "
                    "Hugging Face model"
                )
        self.model = model
        self.processor = processor
        self.device = device
        if hasattr(self.model, "to"):
            self.model.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()

    def predict(
        self, inputs: Sequence[SegmentationInput]
    ) -> list[SegmentationPrediction]:
        import torch
        import torch.nn.functional as F

        preds: list[SegmentationPrediction] = []
        with torch.no_grad():
            for item in inputs:
                img = open_sample_image(item) if item.image is None else item.image
                encoded = self.processor(images=img, return_tensors="pt")
                encoded = {
                    k: v.to(self.device) if hasattr(v, "to") else v
                    for k, v in encoded.items()
                }
                outputs = self.model(**encoded)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs
                if item.mask is not None:
                    target_h, target_w = (
                        int(item.mask.shape[0]),
                        int(item.mask.shape[1]),
                    )
                elif hasattr(img, "size"):
                    target_w, target_h = int(img.size[0]), int(img.size[1])
                else:
                    img_arr = np.asarray(img)
                    target_h, target_w = int(img_arr.shape[0]), int(img_arr.shape[1])
                if tuple(logits.shape[-2:]) != (target_h, target_w):
                    logits = F.interpolate(
                        logits,
                        size=(target_h, target_w),
                        mode="bilinear",
                        align_corners=False,
                    )
                probs = torch.softmax(logits[0], dim=0)
                conf_t, mask_t = torch.max(probs, dim=0)
                preds.append(
                    SegmentationPrediction(
                        sample_id=item.sample_id,
                        semantic_mask=mask_t.detach().cpu().numpy().astype(np.int64),
                        pixel_confidence=conf_t.detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32),
                        semantic_logits=logits[0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32),
                    )
                )
        return preds
