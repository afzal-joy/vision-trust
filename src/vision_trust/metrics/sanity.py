"""Negative controls for attribution methods.

A saliency method that looks the same on a trained model and on a model with
randomised weights is not explaining the model — it is drawing something
plausible. These checks catch that.

Two standard tests (Adebayo et al., "Sanity Checks for Saliency Maps"):

- **Model parameter randomisation**: re-initialise the model's weights and re-run
  attribution. A real method's output changes substantially; a degenerate method
  (e.g. one that ignores weights) does not.
- **Label randomisation**: retrain/re-fit on shuffled labels. Expensive, so the
  library ships the model-randomisation variant and documents the other.

The comparison statistic is Spearman rank correlation between attributions from
the original and randomised model. Low correlation = passes (method is sensitive
to the model). High correlation = fails (method is degenerate).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SanityCheckResult:
    """Outcome of one attribution sanity check."""

    method: str
    check: str
    statistic: float
    passed: bool
    threshold: float
    n_samples: int
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "check": self.check,
            "statistic": self.statistic,
            "passed": self.passed,
            "threshold": self.threshold,
            "n_samples": self.n_samples,
            "notes": list(self.notes),
        }


def spearman_rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation, handling ties by average rank."""
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    if a.size != b.size:
        raise ValueError("arrays must have the same size")
    if a.size < 2:
        return 0.0
    ra = _rankdata(a)
    rb = _rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    if denom == 0:
        return 0.0
    return float((ra * rb).sum() / denom)


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and sorted_values[j] == sorted_values[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = ranks[order[i:j]].mean()
        i = j
    return ranks


def _flatten(attribution: np.ndarray) -> np.ndarray:
    return np.asarray(attribution, dtype=float).reshape(-1)


def model_randomization_check(
    explain: Callable[[Any], np.ndarray],
    model: Any,
    *,
    method: str = "attribution",
    threshold: float = 0.7,
    reinit: Callable[[Any], None] | None = None,
    seed: int = 0,
) -> SanityCheckResult:
    """Check that attribution changes when model weights are randomised.

    Args:
        explain: callable taking a model and returning a 2D attribution array.
        model: the trained model (mutated in place if `reinit` is None).
        threshold: maximum Spearman correlation to still *pass*. Above this the
            method is considered insensitive to the model.
        reinit: optional function that randomises a model in place. Defaults to
            PyTorch module re-initialisation when torch is available.
    """
    original = _flatten(explain(model))

    if reinit is None:
        reinit = _default_torch_reinit(seed)

    # Work on a copy so the caller's model is untouched where possible.
    target = _try_copy(model)
    reinit(target)
    randomised = _flatten(explain(target))

    statistic = abs(spearman_rank_correlation(original, randomised))
    notes = [
        "Spearman correlation between attributions from the trained and "
        "re-initialised model",
        "high correlation means the method may not depend on the learned weights",
    ]
    return SanityCheckResult(
        method=method,
        check="model_randomization",
        statistic=statistic,
        passed=statistic <= threshold,
        threshold=threshold,
        n_samples=int(original.size),
        notes=notes,
    )


def _try_copy(model: Any) -> Any:
    import copy

    try:
        return copy.deepcopy(model)
    except Exception:
        return model


def _default_torch_reinit(seed: int) -> Callable[[Any], None]:
    def reinit(model: Any) -> None:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - torch absent
            raise RuntimeError(
                "model_randomization_check needs torch or an explicit reinit"
            ) from exc
        cpu_state = torch.get_rng_state()
        cuda_states = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        try:
            torch.manual_seed(seed)
            for module in model.modules():
                reset = getattr(module, "reset_parameters", None)
                if callable(reset):
                    reset()
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)

    return reinit


def permutation_check(
    explain: Callable[[Any], np.ndarray],
    model: Any,
    *,
    method: str = "attribution",
    threshold: float = 0.9,
    seed: int = 0,
) -> SanityCheckResult:
    """Determinism control: repeated runs of a deterministic method must agree.

    This is the *opposite* control to randomisation. If a method claims to be
    deterministic and two runs disagree, something is nondeterministic and the
    reported attribution is unreliable.
    """
    first = _flatten(explain(model))
    second = _flatten(explain(model))
    statistic = abs(spearman_rank_correlation(first, second))
    return SanityCheckResult(
        method=method,
        check="determinism",
        statistic=statistic,
        passed=statistic >= threshold,
        threshold=threshold,
        n_samples=int(first.size),
        notes=["same input and model should give the same attribution"],
    )
