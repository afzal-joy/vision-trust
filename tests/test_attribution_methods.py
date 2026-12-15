"""Tests for attribution methods: Grad-CAM++, Score-CAM, guided
backprop, and occlusion."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from vision_trust.methods.attribution import (
    GradCAMAttribution,
    GradCAMPlusPlusAttribution,
    GuidedBackpropAttribution,
    OcclusionAttribution,
    ScoreCAMAttribution,
)


class SmallCNN(nn.Module):
    """Deterministic conv net with a named layer `features`."""

    def __init__(self, num_classes: int = 4, seed: int = 0) -> None:
        super().__init__()
        # Seed so these tests are deterministic: an unseeded init can make
        # Grad-CAM legitimately all-zero (ReLU/gradient sign), which would make
        # the assertions flaky rather than meaningful.
        torch.manual_seed(seed)
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(8, num_classes)

    def forward(self, x):  # noqa: ANN001
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def _inputs(batch: int = 2) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    torch.manual_seed(0)
    images = torch.rand(batch, 3, 16, 16)
    targets = torch.arange(batch) % 4
    return images, targets, [f"s{i}" for i in range(batch)]


def _is_valid_attribution(result) -> bool:  # noqa: ANN001
    array = result.attribution
    return (
        array.shape == (16, 16)
        and np.isfinite(array).all()
        and float(np.abs(array).max()) > 0
    )


@pytest.mark.parametrize(
    "method",
    [
        GradCAMAttribution("features.0"),
        GradCAMPlusPlusAttribution("features.0"),
        GuidedBackpropAttribution(),
        ScoreCAMAttribution("features.0", max_channels=4),
    ],
)
def test_attribution_method_produces_valid_map(method) -> None:
    model = SmallCNN()
    images, targets, ids = _inputs()
    results = method.explain(model, images, targets, ids)

    assert len(results) == 2
    for result in results:
        assert result.method == method.name
        assert _is_valid_attribution(result), f"{method.name} produced an empty map"


def test_occlusion_is_non_negative_and_occasionally_zero() -> None:
    """Occlusion measures the drop in target probability when a patch is hidden.

    A randomly initialised model can have no patch that lowers the target score,
    which correctly yields an all-zero map. The guarantees are therefore: the
    shape is right, values are finite and non-negative, and at least one sample
    in a batch shows signal.
    """
    model = SmallCNN()
    torch.manual_seed(1)
    images = torch.rand(4, 3, 16, 16)
    targets = torch.tensor([0, 1, 2, 3])
    results = OcclusionAttribution(patch_size=8, stride=4).explain(
        model, images, targets, ["a", "b", "c", "d"]
    )
    for result in results:
        assert result.attribution.shape == (16, 16)
        assert np.isfinite(result.attribution).all()
        assert (result.attribution >= 0).all()
    assert any(float(r.attribution.max()) > 0 for r in results)


def test_grad_cam_pp_differs_from_grad_cam() -> None:
    model = SmallCNN()
    images, targets, ids = _inputs()
    plain = GradCAMAttribution("features.0").explain(model, images, targets, ids)
    plus = GradCAMPlusPlusAttribution("features.0").explain(model, images, targets, ids)
    # Different weighting schemes should not be numerically identical.
    assert not np.allclose(plain[0].attribution, plus[0].attribution)


def test_guided_backprop_uses_positive_gradients_only() -> None:
    model = SmallCNN()
    images, targets, ids = _inputs()
    results = GuidedBackpropAttribution().explain(model, images, targets, ids)
    assert (results[0].attribution >= 0).all()


def test_occlusion_rejects_bad_patch_size() -> None:
    with pytest.raises(ValueError, match="patch_size and stride"):
        OcclusionAttribution(patch_size=0)


def test_occlusion_records_hyperparameters() -> None:
    model = SmallCNN()
    images, targets, ids = _inputs(1)
    result = OcclusionAttribution(patch_size=8, stride=8).explain(
        model, images, targets, ids
    )[0]
    assert result.metadata["patch_size"] == 8
    assert result.metadata["stride"] == 8


def test_score_cam_rejects_missing_layer() -> None:
    model = SmallCNN()
    images, targets, ids = _inputs(1)
    with pytest.raises(ValueError, match="Target layer not found"):
        ScoreCAMAttribution("does_not_exist").explain(model, images, targets, ids)


def test_grad_cam_pp_rejects_missing_layer() -> None:
    model = SmallCNN()
    images, targets, ids = _inputs(1)
    with pytest.raises(ValueError, match="Target layer not found"):
        GradCAMPlusPlusAttribution("does_not_exist").explain(
            model, images, targets, ids
        )


def test_methods_declare_cost() -> None:
    assert GuidedBackpropAttribution.cost == "cheap"
    assert GradCAMPlusPlusAttribution.cost == "moderate"
    assert OcclusionAttribution.cost == "expensive"
    assert ScoreCAMAttribution.cost == "expensive"
