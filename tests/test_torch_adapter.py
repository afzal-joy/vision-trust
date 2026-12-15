"""Tests for the PyTorch classifier adapter."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from vision_trust.adapters.torch_classifier import TorchClassifierAdapter
from vision_trust.core.types import ClassificationInput


def _inputs(count: int = 2) -> list[ClassificationInput]:
    return [
        ClassificationInput(
            sample_id=f"sample_{i}",
            image=torch.rand(3, 8, 8),
            target=0,
            metadata={},
        )
        for i in range(count)
    ]


def test_adapter_rejects_mismatched_batch_size() -> None:
    class BadModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros((len(x) + 1, 2))

    adapter = TorchClassifierAdapter(BadModel())
    with pytest.raises(ValueError, match="predictions for 2 inputs"):
        adapter.predict(_inputs(2))


def test_adapter_supports_callable_model() -> None:
    def model(x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(torch.rand((x.shape[0], 2)), dim=1)

    adapter = TorchClassifierAdapter(model)
    predictions = adapter.predict(_inputs(2))
    assert len(predictions) == 2
    assert all(len(p.probs) == 2 for p in predictions)
