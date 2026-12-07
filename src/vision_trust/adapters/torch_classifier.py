"""PyTorch classifier adapter for vision-trust."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from vision_trust.adapters.base import ClassifierAdapter
from vision_trust.core.types import ClassificationInput, ClassificationPrediction
from vision_trust.data._image_io import open_sample_image


class TorchClassifierAdapter(ClassifierAdapter):
    """Wrap a PyTorch classifier for canonical trust-evaluation inference."""

    name = "torch_classifier"

    def __init__(
        self,
        model: nn.Module | Callable[[torch.Tensor], torch.Tensor],
        transform: Callable[[Any], torch.Tensor] | None = None,
        class_names: Sequence[str] | None = None,
        device: str | torch.device = "cpu",
        embedding_hook: str | None = None,
    ) -> None:
        self.model = model
        self.transform = transform
        self.class_names = list(class_names) if class_names is not None else None
        self.device = torch.device(device)
        self.embedding_hook = embedding_hook
        self._embedding: torch.Tensor | None = None
        self._hook_handle: torch.utils.hooks.RemovableHandle | None = None

        if isinstance(self.model, nn.Module):
            self.model.to(self.device)
            self.model.eval()
        if self.embedding_hook is not None:
            self._register_embedding_hook(self.embedding_hook)

    def _register_embedding_hook(self, layer_name: str) -> None:
        if not isinstance(self.model, nn.Module):
            raise TypeError("embedding_hook requires an nn.Module model")
        modules = dict(self.model.named_modules())
        if layer_name not in modules:
            raise ValueError(f"Embedding hook layer not found: {layer_name}")
        layer = modules[layer_name]

        def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            tensor = output
            if isinstance(output, (tuple, list)):
                tensor = output[0]
            if not isinstance(tensor, torch.Tensor):
                raise TypeError("Embedding hook output must be a torch.Tensor")
            if tensor.ndim > 2:
                tensor = tensor.flatten(start_dim=1)
            self._embedding = tensor.detach()

        self._hook_handle = layer.register_forward_hook(_hook)

    def close(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def _prepare_batch(self, inputs: Sequence[ClassificationInput]) -> torch.Tensor:
        tensors: list[torch.Tensor] = []
        for item in inputs:
            image: Any = open_sample_image(item) if item.image is None else item.image
            if self.transform is not None:
                image = self.transform(image)
            if not isinstance(image, torch.Tensor):
                raise TypeError(
                    "Each input image must be a torch.Tensor after transform"
                )
            tensors.append(image)
        batch = torch.stack(tensors, dim=0)
        return batch.to(self.device)

    def _forward(self, batch: torch.Tensor) -> torch.Tensor:
        output = self.model(batch)
        if not isinstance(output, torch.Tensor):
            raise TypeError("Model must return a torch.Tensor of logits")
        return output

    @staticmethod
    def _to_probs(logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 2:
            raise ValueError(
                f"Expected logits with shape [B, C], got {tuple(logits.shape)}"
            )
        return torch.softmax(logits, dim=1)

    def predict(
        self, inputs: Sequence[ClassificationInput]
    ) -> list[ClassificationPrediction]:
        if not inputs:
            return []
        batch = self._prepare_batch(inputs)
        self._embedding = None
        was_training = False
        if isinstance(self.model, nn.Module):
            was_training = self.model.training
            self.model.eval()
        try:
            with torch.no_grad():
                logits = self._forward(batch)
        finally:
            if isinstance(self.model, nn.Module) and was_training:
                self.model.train()

        if not isinstance(logits, torch.Tensor):
            raise TypeError("Model output must be a torch.Tensor of logits")
        if logits.shape[0] != len(inputs):
            raise ValueError(
                f"Model returned {logits.shape[0]} predictions for {len(inputs)} inputs"
            )
        if self.class_names is not None and logits.shape[1] != len(self.class_names):
            raise ValueError(
                f"Model returned {logits.shape[1]} classes, "
                f"but {len(self.class_names)} class names were provided"
            )
        probs = self._to_probs(logits).cpu().numpy()
        logits_np = logits.detach().cpu().numpy()
        pred_labels = np.argmax(probs, axis=1)
        confidences = np.max(probs, axis=1)
        embeddings = (
            self._embedding.detach().cpu().numpy()
            if self._embedding is not None
            else None
        )

        predictions: list[ClassificationPrediction] = []
        for i, item in enumerate(inputs):
            predictions.append(
                ClassificationPrediction(
                    sample_id=item.sample_id,
                    probs=probs[i].astype(float).tolist(),
                    pred_label=int(pred_labels[i]),
                    confidence=float(confidences[i]),
                    logits=logits_np[i].astype(float).tolist(),
                    embedding=embeddings[i].astype(float).tolist()
                    if embeddings is not None
                    else None,
                    metadata={"target": item.target, **item.metadata},
                )
            )
        return predictions
