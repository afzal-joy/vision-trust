"""Turnkey torchvision adapters for classification, detection, Mask R-CNN, and seg."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

from vision_trust.adapters.torch_classifier import TorchClassifierAdapter
from vision_trust.adapters.torch_detector import TorchDetectorAdapter
from vision_trust.adapters.torch_segmentation import TorchSegmentationAdapter
from vision_trust.core.types import (
    DetectionInput,
    DetectionPrediction,
    SegmentationInput,
    SegmentationPrediction,
)
from vision_trust.data._image_io import open_sample_image


def _resize_pil_max_side(image: Image.Image, max_side: int | None) -> Image.Image:
    rgb = image.convert("RGB")
    if not max_side or max_side <= 0:
        return rgb
    w, h = rgb.size
    scale = min(1.0, float(max_side) / max(w, h))
    if scale >= 1.0:
        return rgb
    return rgb.resize(
        (max(1, int(w * scale)), max(1, int(h * scale))),
        resample=Image.Resampling.BILINEAR,
    )


class TorchvisionClassifierAdapter(TorchClassifierAdapter):
    """Pre-wired ImageNet-style torchvision classifier adapter."""

    name = "torchvision_classifier"

    def __init__(
        self,
        model: Any,
        *,
        image_size: int = 224,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        transform: Callable[[Any], Any] | None = None,
        class_names: list[str] | None = None,
        device: str = "cpu",
        embedding_hook: str | None = None,
    ) -> None:
        if transform is None:
            from torchvision import transforms  # type: ignore[import-untyped]

            def _default_tx(img: Any) -> Any:
                pil = img if isinstance(img, Image.Image) else Image.fromarray(img)
                return transforms.Compose(
                    [
                        transforms.Resize((image_size, image_size)),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=mean, std=std),
                    ]
                )(pil.convert("RGB"))

            transform = _default_tx
        super().__init__(
            model=model,
            transform=transform,
            class_names=class_names,
            device=device,
            embedding_hook=embedding_hook,
        )


class TorchvisionDetectorAdapter(TorchDetectorAdapter):
    """Pre-wired torchvision Faster/Retina/FCOS/Mask R-CNN detector adapter.

    Automatically downscales large images up to `max_side`, rescales boxes and
    instance masks back into original pixel coordinates, and applies optional
    `label_remap` / `allowed_labels` filtering.
    """

    name = "torchvision_detector"

    def __init__(
        self,
        model: Any,
        *,
        max_side: int | None = 512,
        score_threshold: float = 0.05,
        max_detections: int | None = 100,
        mask_threshold: float = 0.5,
        allowed_labels: set[int] | None = None,
        label_remap: dict[int, int] | None = None,
        device: str = "cpu",
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        self.max_side = max_side
        self.mask_threshold = mask_threshold
        self.allowed_labels = allowed_labels
        self.label_remap = label_remap
        if transform is None:
            from importlib import import_module

            tf_func = import_module("torchvision.transforms.functional")

            def _det_tx(img: Any) -> Any:
                pil = img if isinstance(img, Image.Image) else Image.fromarray(img)
                return (
                    tf_func.pil_to_tensor(_resize_pil_max_side(pil, max_side)).float()
                    / 255.0
                )

            transform = _det_tx
        super().__init__(
            model=model,
            transform=transform,
            device=device,
            score_threshold=score_threshold,
            max_detections=max_detections,
        )

    def _to_prediction(self, item: DetectionInput, output: Any) -> DetectionPrediction:
        result = output[0] if isinstance(output, list) else output
        orig_img = open_sample_image(item) if item.image is None else item.image
        if hasattr(orig_img, "size"):
            orig_w, orig_h = int(orig_img.size[0]), int(orig_img.size[1])
        else:
            orig_arr = np.asarray(orig_img)
            orig_w, orig_h = int(orig_arr.shape[1]), int(orig_arr.shape[0])
        resized = _resize_pil_max_side(
            orig_img
            if isinstance(orig_img, Image.Image)
            else Image.fromarray(orig_img),
            self.max_side,
        )
        mod_w, mod_h = resized.size

        boxes = self._to_numpy(result["boxes"]).astype(float).reshape(-1, 4)
        scores = self._to_numpy(result["scores"]).astype(float).reshape(-1)
        labels = self._to_numpy(result["labels"]).astype(int).reshape(-1)
        raw_masks = result.get("masks")

        keep = scores >= self.score_threshold
        if self.allowed_labels is not None:
            keep &= np.isin(labels, list(self.allowed_labels))
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

        if len(boxes):
            boxes[:, [0, 2]] *= orig_w / max(mod_w, 1)
            boxes[:, [1, 3]] *= orig_h / max(mod_h, 1)
        if self.label_remap:
            labels = np.asarray(
                [self.label_remap.get(int(lbl), int(lbl)) for lbl in labels],
                dtype=int,
            )

        masks_out: np.ndarray | None = None
        if raw_masks is not None:
            m_arr = self._normalize_masks(
                self._to_numpy(raw_masks), self.mask_threshold
            )
            m_arr = m_arr[keep]
            if len(m_arr) and m_arr.shape[1:] != (orig_h, orig_w):
                resized_masks = []
                for m in m_arr:
                    pil_m = Image.fromarray(m.astype(np.uint8) * 255).resize(
                        (orig_w, orig_h), resample=Image.Resampling.NEAREST
                    )
                    resized_masks.append(np.asarray(pil_m) > 127)
                masks_out = np.stack(resized_masks, axis=0)
            else:
                masks_out = (
                    m_arr if len(m_arr) else np.zeros((0, orig_h, orig_w), dtype=bool)
                )

        if self.max_detections is not None and len(scores) > self.max_detections:
            order = np.argsort(-scores, kind="stable")[: self.max_detections]
        else:
            order = np.argsort(-scores, kind="stable")

        return DetectionPrediction(
            sample_id=item.sample_id,
            boxes=boxes[order],
            scores=scores[order],
            labels=labels[order],
            masks=masks_out[order] if masks_out is not None else None,
            metadata={"image_size": (orig_w, orig_h)},
        )


class TorchvisionSegmentationAdapter(TorchSegmentationAdapter):
    """Pre-wired torchvision semantic segmentation adapter.

    Automatically resizes to `max_side`, ImageNet-normalizes, and bilinear-upsamples
    output logits back to original image dimensions `(H, W)`. If `foreground_class_id`
    is set (e.g., `15` for VOC/COCO person), converts multi-class logits into clean
    2-class binary `[2, H, W]` logits (`background` vs `foreground`).
    """

    name = "torchvision_segmentation"

    def __init__(
        self,
        model: Any,
        *,
        max_side: int | None = 512,
        foreground_class_id: int | None = None,
        num_classes: int | None = None,
        device: str = "cpu",
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        import torch
        from torch import nn

        self.max_side = max_side
        self.foreground_class_id = foreground_class_id
        resolved_model = model
        if foreground_class_id is not None:
            num_classes = 2
            fg = int(foreground_class_id)

            class _BinarySegWrapper(nn.Module):
                def __init__(self, inner: nn.Module) -> None:
                    super().__init__()
                    self.inner = inner

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    out = self.inner(x)
                    logits = out["out"] if isinstance(out, dict) else out
                    fg_logit = logits[:, fg : fg + 1]
                    others = [
                        logits[:, :fg],
                        logits[:, fg + 1 :],
                    ]
                    other_cat = torch.cat([o for o in others if o.shape[1] > 0], dim=1)
                    bg_logit = (
                        torch.logsumexp(other_cat, dim=1, keepdim=True)
                        if other_cat.shape[1] > 0
                        else torch.zeros_like(fg_logit)
                    )
                    return torch.cat([bg_logit, fg_logit], dim=1)

            wrapper_name = f"{type(model).__name__}Binary"
            _BinarySegWrapper.__name__ = wrapper_name
            _BinarySegWrapper.__qualname__ = wrapper_name
            resolved_model = _BinarySegWrapper(model)

        if transform is None:
            from torchvision import transforms

            def _seg_tx(img: Any) -> Any:
                pil = img if isinstance(img, Image.Image) else Image.fromarray(img)
                pil = _resize_pil_max_side(pil, max_side)
                return transforms.Compose(
                    [
                        transforms.ToTensor(),
                        transforms.Normalize(
                            mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                        ),
                    ]
                )(pil)

            transform = _seg_tx

        super().__init__(
            model=resolved_model,
            transform=transform,
            device=device,
            num_classes=num_classes,
        )

    def _to_prediction(
        self, item: SegmentationInput, raw_output: Any
    ) -> SegmentationPrediction:
        import torch
        import torch.nn.functional as F

        logits = self._unwrap(raw_output)
        if isinstance(logits, torch.Tensor):
            if logits.ndim == 3:
                logits = logits.unsqueeze(0)
            target_h, target_w = self._target_hw(item)
            if logits.ndim == 4 and tuple(logits.shape[-2:]) != (target_h, target_w):
                logits = F.interpolate(
                    logits,
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                )
            logits = logits[0]
        return super()._to_prediction(item, logits)

    @staticmethod
    def _target_hw(item: SegmentationInput) -> tuple[int, int]:
        if item.mask is not None:
            return (int(item.mask.shape[0]), int(item.mask.shape[1]))
        img = open_sample_image(item) if item.image is None else item.image
        if hasattr(img, "size"):
            return (int(img.size[1]), int(img.size[0]))
        img_arr = np.asarray(img)
        return (int(img_arr.shape[0]), int(img_arr.shape[1]))
