"""Opt-in adversarial evaluation (defensive only).

This module exists so a team can *measure* how brittle a deployed model is. It is
not an attack toolkit: it is deliberately small, slow, and clearly labelled, and
it is off by default everywhere.

Reference: Madry et al., "Towards Deep Learning Models Resistant to Adversarial
Attacks" (2018) for PGD; Goodfellow et al. (2015) for FGSM.
"""

from __future__ import annotations

from typing import Any

import numpy as np

DEFENSIVE_NOTICE = (
    "Adversarial evaluation is for measuring model robustness (defensive use "
    "only). Results are upper bounds on fragility, not proof of security."
)


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - torch optional
        raise RuntimeError(
            "Adversarial evaluation requires PyTorch (install vision-trust[torch])"
        ) from exc
    return torch


def fgsm_perturb(
    model: Any,
    images: Any,
    labels: Any,
    epsilon: float = 0.03,
) -> Any:
    """Fast Gradient Sign Method perturbation.

    Returns the perturbed images clipped to a valid pixel range. `epsilon` is in
    the same units as the input tensor (typically [0, 1]).
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")
    torch = _require_torch()
    was_training = getattr(model, "training", False)
    model.eval()
    try:
        with torch.enable_grad():
            inputs = images.clone().detach().requires_grad_(True)
            outputs = model(inputs)
            loss = torch.nn.functional.cross_entropy(outputs, labels)
            model.zero_grad(set_to_none=True)
            loss.backward()
        if inputs.grad is None:
            raise RuntimeError("FGSM gradient is missing")
        perturbed = inputs.detach() + epsilon * inputs.grad.sign()
        return torch.clamp(perturbed, 0.0, 1.0)
    finally:
        if was_training:
            model.train()


def pgd_perturb(
    model: Any,
    images: Any,
    labels: Any,
    epsilon: float = 0.03,
    alpha: float | None = None,
    steps: int = 10,
) -> Any:
    """Projected Gradient Descent (L-inf) perturbation.

    Defaults to `alpha = epsilon / 4` and 10 steps, which is the common cheap
    setting. More steps means a stronger (more pessimistic) estimate.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")
    if steps <= 0:
        raise ValueError("steps must be > 0")
    torch = _require_torch()
    step_size = alpha if alpha is not None else epsilon / 4.0

    was_training = getattr(model, "training", False)
    model.eval()
    original = images.clone().detach()
    adversarial = original.clone()
    try:
        for _ in range(steps):
            with torch.enable_grad():
                adversarial.requires_grad_(True)
                outputs = model(adversarial)
                loss = torch.nn.functional.cross_entropy(outputs, labels)
                model.zero_grad(set_to_none=True)
                loss.backward()
            if adversarial.grad is None:
                raise RuntimeError("PGD gradient is missing")
            with torch.no_grad():
                adversarial = adversarial + step_size * adversarial.grad.sign()
                delta = torch.clamp(adversarial - original, -epsilon, epsilon)
                adversarial = torch.clamp(original + delta, 0.0, 1.0).detach()
        return adversarial
    finally:
        if was_training:
            model.train()


def adversarial_accuracy(
    model: Any,
    images: Any,
    labels: Any,
    *,
    method: str = "pgd",
    epsilon: float = 0.03,
    steps: int = 10,
) -> dict[str, float]:
    """Accuracy before and after an adversarial perturbation.

    Returns `{clean_accuracy, adversarial_accuracy, relative_drop}`.
    """
    torch = _require_torch()
    with torch.no_grad():
        clean_predictions = model(images).argmax(dim=1)
        clean_accuracy = float((clean_predictions == labels).float().mean().item())

    if method == "pgd":
        adversarial = pgd_perturb(model, images, labels, epsilon=epsilon, steps=steps)
    else:
        adversarial = fgsm_perturb(model, images, labels, epsilon=epsilon)

    with torch.no_grad():
        adversarial_predictions = model(adversarial).argmax(dim=1)
        adversarial_accuracy_value = float(
            (adversarial_predictions == labels).float().mean().item()
        )

    return {
        "clean_accuracy": clean_accuracy,
        "adversarial_accuracy": adversarial_accuracy_value,
        "relative_drop": clean_accuracy - adversarial_accuracy_value,
    }


def linf_norm(delta: np.ndarray) -> float:
    """L-infinity norm of a perturbation array (useful for test assertions)."""
    return float(np.abs(np.asarray(delta, dtype=float)).max(initial=0.0))
