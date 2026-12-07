"""PyTorch semantic-segmentation adapter for vision-trust."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from vision_trust.adapters.base import SegmentationAdapter
from vision_trust.core.types import SegmentationInput, SegmentationPrediction
from vision_trust.data._image_io import open_sample_image


class TorchSegmentationAdapter(SegmentationAdapter):
    """Wrap a PyTorch segmentation model producing `[C, H, W]` logits.

    Accepts model output as a `[C, H, W]` or `[1, C, H, W]` tensor, a dict with a
    `logits` or `out` key, or already-argmaxed `[H, W]` class indices.
    """

    name = "torch_segmentation"

    def __init__(
        self,
        model: nn.Module | Callable[[torch.Tensor], Any],
        transform: Callable[[Any], torch.Tensor] | None = None,
        device: str | torch.device = "cpu",
        num_classes: int | None = None,
        ignore_index: int = 255,
    ) -> None:
        self.model = model
        self.transform = transform
        self.device = torch.device(device)
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        if isinstance(self.model, nn.Module):
            self.model.to(self.device)
            self.model.eval()

    def _prepare(self, item: SegmentationInput) -> torch.Tensor:
        image: Any = open_sample_image(item) if item.image is None else item.image
        if self.transform is not None:
            image = self.transform(image)
        if not isinstance(image, torch.Tensor):
            raise TypeError("Segmentation image must be a torch.Tensor after transform")
        return image.to(self.device)

    @staticmethod
    def _unwrap(output: Any) -> Any:
        if isinstance(output, dict):
            for key in ("logits", "out", "output"):
                if key in output:
                    return output[key]
            raise ValueError("Segmentation dict output has no logits/out/output key")
        if isinstance(output, (tuple, list)) and output:
            return output[0]
        return output

    def predict(
        self, inputs: Sequence[SegmentationInput]
    ) -> list[SegmentationPrediction]:
        if not inputs:
            return []
        predictions: list[SegmentationPrediction] = []
        was_training = False
        if isinstance(self.model, nn.Module):
            was_training = self.model.training
            self.model.eval()
        try:
            with torch.no_grad():
                prepared = [self._prepare(item) for item in inputs]
                same_shape = len(prepared) > 1 and all(
                    t.shape == prepared[0].shape for t in prepared
                )
                batched_used = False
                if same_shape:
                    try:
                        batch = torch.stack(prepared, dim=0)
                        raw_out = self._unwrap(self.model(batch))
                        if (
                            isinstance(raw_out, torch.Tensor)
                            and raw_out.ndim in (3, 4)
                            and raw_out.shape[0] == len(inputs)
                        ):
                            for idx, item in enumerate(inputs):
                                pred = self._to_prediction(item, raw_out[idx])
                                self._check_target_shape(item, pred)
                                predictions.append(pred)
                            batched_used = True
                    except Exception:
                        predictions.clear()
                if not batched_used:
                    for item, tensor in zip(inputs, prepared, strict=True):
                        output = self.model(tensor.unsqueeze(0))
                        pred = self._to_prediction(item, output)
                        self._check_target_shape(item, pred)
                        predictions.append(pred)
        finally:
            if isinstance(self.model, nn.Module) and was_training:
                self.model.train()
        return predictions

    @staticmethod
    def _check_target_shape(
        item: SegmentationInput, prediction: SegmentationPrediction
    ) -> None:
        if item.mask is not None and prediction.semantic_mask.shape != item.mask.shape:
            raise ValueError(
                "Predicted mask shape does not match target mask: "
                f"{prediction.semantic_mask.shape} vs {item.mask.shape}"
            )

    def _to_prediction(
        self, item: SegmentationInput, output: Any
    ) -> SegmentationPrediction:
        value = self._unwrap(output)
        if isinstance(value, torch.Tensor):
            tensor = value.detach()
            if tensor.ndim == 4:
                if tensor.shape[0] != 1:
                    raise ValueError(
                        "Segmentation output batch dimension must be 1, got "
                        f"{tuple(tensor.shape)}"
                    )
                tensor = tensor[0]
            if tensor.ndim == 2:
                mask = tensor.cpu().numpy().astype(np.int64)
                return SegmentationPrediction(
                    sample_id=item.sample_id, semantic_mask=mask
                )
            # Integer tensors are already argmaxed class indices, not logits.
            if not tensor.is_floating_point():
                if tensor.ndim == 3:
                    if tensor.shape[0] != 1:
                        raise ValueError(
                            "Pre-argmaxed mask must have batch dimension 1, got "
                            f"{tuple(tensor.shape)}"
                        )
                    tensor = tensor[0]
                return SegmentationPrediction(
                    sample_id=item.sample_id,
                    semantic_mask=tensor.cpu().numpy().astype(np.int64),
                )
            if tensor.ndim != 3:
                raise ValueError(
                    f"Segmentation output must be [C, H, W], got {tuple(tensor.shape)}"
                )
            if self.num_classes is not None and tensor.shape[0] != self.num_classes:
                raise ValueError(
                    f"Model returned {tensor.shape[0]} classes, expected "
                    f"{self.num_classes}"
                )
            probs = torch.softmax(tensor, dim=0)
            confidence, argmax_mask = probs.max(dim=0)
            return SegmentationPrediction(
                sample_id=item.sample_id,
                semantic_mask=argmax_mask.cpu().numpy().astype(np.int64),
                pixel_confidence=confidence.cpu().numpy().astype(np.float32),
                semantic_logits=tensor.cpu().numpy().astype(np.float32),
            )
        array = np.asarray(value)
        if array.ndim == 2:
            return SegmentationPrediction(
                sample_id=item.sample_id,
                semantic_mask=array.astype(np.int64),
            )
        raise TypeError("Unsupported segmentation output type")
