"""Tests for attribution sanity checks (negative controls)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from vision_trust.metrics.sanity import (
    model_randomization_check,
    permutation_check,
    spearman_rank_correlation,
)


class WeightsModel(nn.Module):
    """Output depends on its weights, so attributions must change when they do."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(16, 1)

    def forward(self, x):  # noqa: ANN001
        return self.linear(x)


def _weight_sensitive_explain(model: nn.Module) -> np.ndarray:
    """Attribution that genuinely depends on the model's weights."""
    with torch.no_grad():
        return model.linear.weight.detach().numpy().reshape(4, 4)


def _degenerate_explain(model: nn.Module) -> np.ndarray:  # noqa: ARG001
    """A method that ignores the model entirely — must fail the check."""
    return np.tile(np.arange(16, dtype=float).reshape(4, 4), 1)


def test_spearman_perfect_positive() -> None:
    a = np.arange(10, dtype=float)
    assert spearman_rank_correlation(a, a) == pytest.approx(1.0)


def test_spearman_perfect_negative() -> None:
    a = np.arange(10, dtype=float)
    assert spearman_rank_correlation(a, -a) == pytest.approx(-1.0)


def test_spearman_handles_ties() -> None:
    a = np.array([1.0, 1.0, 2.0, 3.0])
    assert spearman_rank_correlation(a, a) == pytest.approx(1.0)


def test_weight_sensitive_method_passes() -> None:
    torch.manual_seed(0)
    model = WeightsModel()
    result = model_randomization_check(
        _weight_sensitive_explain, model, method="weights", seed=99
    )
    assert result.check == "model_randomization"
    assert result.passed is True, (
        f"correlation {result.statistic:.3f} should be low for a "
        "weight-sensitive method"
    )


def test_degenerate_method_fails() -> None:
    """The check must have teeth: a model-independent method must fail."""
    torch.manual_seed(0)
    model = WeightsModel()
    result = model_randomization_check(_degenerate_explain, model, method="degenerate")
    assert result.statistic == pytest.approx(1.0, abs=1e-6)
    assert result.passed is False


def test_permutation_check_passes_for_deterministic_method() -> None:
    model = WeightsModel()
    result = permutation_check(_weight_sensitive_explain, model)
    assert result.check == "determinism"
    assert result.passed is True
    assert result.statistic == pytest.approx(1.0, abs=1e-6)


def test_sanity_result_serializes() -> None:
    model = WeightsModel()
    result = model_randomization_check(_weight_sensitive_explain, model)
    data = result.to_dict()
    assert set(data) == {
        "method",
        "check",
        "statistic",
        "passed",
        "threshold",
        "n_samples",
        "notes",
    }
