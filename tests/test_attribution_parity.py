"""Parity tests: our attribution methods against independent reference math.

These do not import Captum (heavy, optional). Instead each test restates the
reference algorithm directly and checks the library output matches it. That
catches the class of bug where a weight-averaging or normalisation step drifts
away from the published definition.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from vision_trust.methods.attribution import (
    GradCAMAttribution,
    IntegratedGradientsAttribution,
    SaliencyAttribution,
)


class FixedNet(nn.Module):
    """Deterministic tiny conv net with a single named conv layer."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        torch.manual_seed(123)
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.fc = nn.Linear(4, num_classes)

    def forward(self, x):  # noqa: ANN001
        acts = torch.relu(self.conv(x))
        pooled = acts.mean(dim=(2, 3))
        return self.fc(pooled)


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(7)
    return torch.rand(2, 3, 8, 8), torch.tensor([0, 2])


def test_saliency_matches_manual_input_gradient() -> None:
    model = FixedNet()
    images, targets = _batch()

    library = SaliencyAttribution().explain(model, images, targets, ["a", "b"])

    # Reference: gradient of the target logit, absolute value, max over channels.
    reference_inputs = images.clone().detach().requires_grad_(True)
    outputs = model(reference_inputs)
    scores = outputs.gather(1, targets.view(-1, 1)).squeeze(1)
    scores.sum().backward()  # type: ignore[no-untyped-call]
    assert reference_inputs.grad is not None
    reference = reference_inputs.grad.detach().abs().max(dim=1).values.numpy()

    assert np.allclose(library[0].attribution, reference[0], atol=1e-6)
    assert np.allclose(library[1].attribution, reference[1], atol=1e-6)


def test_integrated_gradients_satisfies_completeness_approximately() -> None:
    """IG should approximately sum to f(x) - f(baseline) when using enough steps."""
    model = FixedNet()
    images, targets = _batch()
    steps = 128

    results = IntegratedGradientsAttribution(steps=steps, baseline=0.0).explain(
        model, images, targets, ["a", "b"]
    )

    # Recompute the completeness gap directly from the same integration grid.
    baseline = torch.zeros_like(images)
    total = torch.zeros_like(images)
    for step in range(1, steps + 1):
        alpha = step / steps
        scaled = (baseline + alpha * (images - baseline)).detach().requires_grad_(True)
        outputs = model(scaled)
        score = outputs.gather(1, targets.view(-1, 1)).squeeze(1).sum()
        model.zero_grad(set_to_none=True)
        score.backward()  # type: ignore[no-untyped-call]
        assert scaled.grad is not None
        total += scaled.grad.detach()
    average_grad = total / steps
    attributions = (images - baseline) * average_grad

    with torch.no_grad():
        f_input = model(images).gather(1, targets.view(-1, 1)).squeeze(1)
        f_baseline = model(baseline).gather(1, targets.view(-1, 1)).squeeze(1)

    for index in range(len(images)):
        delta = float((f_input[index] - f_baseline[index]).item())
        summed = float(attributions[index].sum().item())
        # Allow 10% relative tolerance: the discrete Riemann sum is approximate.
        assert abs(summed - delta) <= 0.1 * max(abs(delta), 1.0)

    # And the library's per-pixel map must equal the channel-max of ours.
    reference = attributions.abs().max(dim=1).values.detach().numpy()
    assert np.allclose(results[0].attribution, reference[0], atol=1e-6)


def test_grad_cam_matches_manual_computation() -> None:
    model = FixedNet()
    images, targets = _batch()

    library = GradCAMAttribution("conv").explain(model, images, targets, ["a", "b"])

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def capture(_module, _inputs, output):  # noqa: ANN001
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    handle = model.conv.register_forward_hook(capture)
    try:
        reference_inputs = images.clone().detach().requires_grad_(True)
        outputs = model(reference_inputs)
        score = outputs.gather(1, targets.view(-1, 1)).squeeze(1).sum()
        model.zero_grad(set_to_none=True)
        score.backward()  # type: ignore[no-untyped-call]
    finally:
        handle.remove()

    acts = activations[0].detach()
    grads = gradients[0].detach()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * acts).sum(dim=1)).numpy()

    for index in range(len(images)):
        reference = cam[index]
        span = reference.max() - reference.min()
        reference = (reference - reference.min()) / span if span > 0 else reference
        assert np.allclose(library[index].attribution, reference, atol=1e-5)
