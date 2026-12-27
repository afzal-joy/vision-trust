"""Uncertainty estimation for vision-trust metrics.

Every headline number should carry a sample size and an interval. This module
provides:

- `MetricEstimate` — the standard `{value, n, ci_low, ci_high, method}` record.
- Wilson score interval for proportions (accuracy, AUROC-like bounded metrics).
- Percentile bootstrap for arbitrary statistics (ECE, Brier, mAP, mIoU).
- Paired bootstrap and McNemar tests for comparing two runs on the same samples.

Design notes:

- Bootstrap is seeded and deterministic given `seed` and `n_resamples`.
- The default resample count is small so CPU runs stay cheap; the report records
  how many resamples were used, because a CI without that is not reproducible.
- Nothing here claims statistical guarantees. With 50 samples, an interval is
  wide and honest rather than precise and wrong.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Below this many samples, intervals are reported but flagged as underpowered.
MIN_RELIABLE_SAMPLES = 30


@dataclass(frozen=True)
class MetricEstimate:
    """A metric value with its sample size and uncertainty interval."""

    value: float
    n: int
    ci_low: float | None = None
    ci_high: float | None = None
    method: str = "point"
    level: float = 0.95
    n_resamples: int | None = None
    underpowered: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "n": self.n,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "method": self.method,
            "level": self.level,
            "n_resamples": self.n_resamples,
            "underpowered": self.underpowered,
            "notes": list(self.notes),
        }

    @property
    def width(self) -> float | None:
        """Interval width, or None when no interval was computed."""
        if self.ci_low is None or self.ci_high is None:
            return None
        return self.ci_high - self.ci_low


def _underpowered(n: int) -> bool:
    return n < MIN_RELIABLE_SAMPLES


def wilson_interval(
    successes: int,
    n: int,
    level: float = 0.95,
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because it behaves correctly for
    proportions near 0 or 1 and for small n, which is exactly where trust
    reports get used.
    """
    if n <= 0:
        raise ValueError("n must be > 0")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between 0 and 1")

    z = _z_for_level(level)
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    low = (centre - margin) / denominator
    high = (centre + margin) / denominator
    return float(max(0.0, low)), float(min(1.0, high))


def _z_for_level(level: float) -> float:
    """Two-sided normal quantile for a confidence level."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between 0 and 1")
    return _inverse_normal((1.0 + level) / 2.0)


def _inverse_normal(p: float) -> float:
    """Inverse standard-normal CDF via bracketed Newton iteration.

    The normal CDF is monotone and smooth, so a safeguarded Newton search
    converges in a handful of steps and is easy to verify against known
    quantiles. No magic constants to get wrong.
    """
    if not 0.0 < p < 1.0:
        raise ValueError("p must be between 0 and 1")
    if p == 0.5:
        return 0.0

    low, high = -12.0, 12.0
    x = 0.0
    for _ in range(100):
        cdf = _normal_cdf(x)
        error = cdf - p
        if abs(error) < 1e-12:
            return x
        # Maintain a bracket so the search cannot diverge.
        if error < 0:
            low = x
        else:
            high = x
        density = float(np.exp(-x * x / 2.0) / np.sqrt(2.0 * np.pi))
        if density < 1e-300:
            x = (low + high) / 2.0
            continue
        step = error / density
        candidate = x - step
        if not low < candidate < high:
            candidate = (low + high) / 2.0
        if abs(candidate - x) < 1e-12:
            return candidate
        x = candidate
    return x


def _normal_cdf(x: float) -> float:
    return float(0.5 * (1.0 + _erf(x / np.sqrt(2.0))))


def _erf(x: float) -> float:
    """Exact standard-library error function."""
    return math.erf(x)


def proportion_estimate(
    successes: int,
    n: int,
    level: float = 0.95,
    label: str = "proportion",
) -> MetricEstimate:
    """Estimate a proportion with a Wilson interval."""
    if n <= 0:
        raise ValueError("n must be > 0")
    low, high = wilson_interval(successes, n, level)
    notes = []
    if _underpowered(n):
        notes.append(
            f"n={n} is below the {MIN_RELIABLE_SAMPLES}-sample guidance; "
            "the interval is wide and should not be read as a precise estimate"
        )
    return MetricEstimate(
        value=successes / n,
        n=n,
        ci_low=low,
        ci_high=high,
        method="wilson",
        level=level,
        underpowered=_underpowered(n),
        notes=[f"{label}: {successes}/{n}"] + notes,
    )


def bootstrap_estimate(
    statistic: Callable[[np.ndarray], float],
    samples: np.ndarray,
    *,
    n_resamples: int = 500,
    level: float = 0.95,
    seed: int = 0,
    method: str = "bootstrap-percentile",
    notes: Sequence[str] = (),
) -> MetricEstimate:
    """Percentile bootstrap interval for an arbitrary statistic.

    Args:
        statistic: maps a resampled array to a scalar. It receives index arrays,
            so it can compute metrics over per-sample contributions.
        samples: the observed per-sample array the statistic consumes.
        n_resamples: number of bootstrap draws; recorded in the estimate.
    """
    if n_resamples <= 0:
        raise ValueError("n_resamples must be > 0")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between 0 and 1")
    array = np.asarray(samples)
    n = len(array)
    if n == 0:
        raise ValueError("samples must not be empty")

    observed = float(statistic(np.arange(n)))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        draws[i] = float(statistic(idx))

    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(draws, [alpha, 1.0 - alpha])
    extra_notes = list(notes)
    if _underpowered(n):
        extra_notes.append(f"n={n} is below the {MIN_RELIABLE_SAMPLES}-sample guidance")
    return MetricEstimate(
        value=observed,
        n=n,
        ci_low=float(low),
        ci_high=float(high),
        method=method,
        level=level,
        n_resamples=n_resamples,
        underpowered=_underpowered(n),
        notes=extra_notes,
    )


@dataclass(frozen=True)
class SignificanceResult:
    """Outcome of comparing two runs measured on the same samples."""

    metric: str
    estimate_a: float
    estimate_b: float
    difference: float
    p_value: float
    method: str
    significant: bool
    level: float = 0.05
    ci_low: float | None = None
    ci_high: float | None = None
    n: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "estimate_a": self.estimate_a,
            "estimate_b": self.estimate_b,
            "difference": self.difference,
            "p_value": self.p_value,
            "method": self.method,
            "significant": self.significant,
            "level": self.level,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n": self.n,
        }


def paired_bootstrap_test(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    *,
    metric: str = "accuracy",
    n_resamples: int = 2000,
    level: float = 0.05,
    seed: int = 0,
) -> SignificanceResult:
    """Paired bootstrap test for two runs scored on the same samples.

    `correct_a` and `correct_b` are per-sample booleans (or 0/1) for the same
    sample ordering. The bootstrap resamples *sample indices*, so pairing is
    preserved, which is what makes the comparison valid.
    """
    if n_resamples <= 0:
        raise ValueError("n_resamples must be > 0")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between 0 and 1")
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(
            "correct_a and correct_b must have the same length to be paired, "
            f"got {a.shape} and {b.shape}"
        )
    n = len(a)
    if n == 0:
        raise ValueError("arrays must not be empty")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("arrays must contain only finite values")

    observed_diff = float(b.mean() - a.mean())
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[i] = float(b[idx].mean() - a[idx].mean())

    # Two-sided p-value: how often the bootstrap difference crosses zero.
    if observed_diff >= 0:
        p = 2.0 * float(np.mean(diffs <= 0))
    else:
        p = 2.0 * float(np.mean(diffs >= 0))
    p = min(1.0, p)

    alpha = level / 2.0
    low, high = np.quantile(diffs, [alpha, 1.0 - alpha])
    return SignificanceResult(
        metric=metric,
        estimate_a=float(a.mean()),
        estimate_b=float(b.mean()),
        difference=observed_diff,
        p_value=p,
        method="paired_bootstrap",
        significant=p < level,
        level=level,
        ci_low=float(low),
        ci_high=float(high),
        n=n,
    )


def mcnemar_test(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    *,
    metric: str = "accuracy",
    level: float = 0.05,
) -> SignificanceResult:
    """Exact McNemar test for paired binary outcomes.

    Counts the discordant pairs (a right/b wrong, a wrong/b right) and tests
    whether they are symmetric. Uses the exact binomial form for small counts.
    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between 0 and 1")
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("arrays must have the same length to be paired")
    n = len(a)
    if n == 0:
        raise ValueError("arrays must not be empty")

    b_only = int(np.sum(~a & b))
    a_only = int(np.sum(a & ~b))
    discordant = a_only + b_only
    if discordant == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(1.0, 2.0 * _binomial_cdf(k, discordant, 0.5))

    return SignificanceResult(
        metric=metric,
        estimate_a=float(a.mean()),
        estimate_b=float(b.mean()),
        difference=float(b.mean() - a.mean()),
        p_value=float(p),
        method="mcnemar_exact",
        significant=p < level,
        level=level,
        n=n,
    )


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), computed iteratively."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    total = 0.0
    log_p = np.log(p)
    log_q = np.log1p(-p)
    for i in range(k + 1):
        log_prob = _log_choose(n, i) + i * log_p + (n - i) * log_q
        total += float(np.exp(log_prob))
    return min(1.0, total)


def _log_choose(n: int, k: int) -> float:
    from math import lgamma

    return float(lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1))


def minimum_detectable_difference(
    p: float,
    n: int,
    level: float = 0.95,
    power: float = 0.8,
) -> float | None:
    """Approximate smallest proportion difference detectable at this n.

    Rough normal-approximation planning figure used for the docs table. Returns
    None when n is too small for the approximation to mean anything.
    """
    if not 0.0 < power < 1.0:
        raise ValueError("power must be between 0 and 1")
    if n <= 0 or not 0.0 < p < 1.0:
        return None
    z_alpha = _z_for_level(level)
    z_power = _inverse_normal(power)
    if z_alpha + z_power <= 0.0:
        return None
    se = np.sqrt(2.0 * p * (1.0 - p) / n)
    return float((z_alpha + z_power) * se)


def samples_needed(
    delta: float,
    p: float = 0.5,
    level: float = 0.95,
    power: float = 0.8,
) -> int | None:
    """Approximate samples needed to detect a proportion difference `delta`."""
    if not 0.0 < power < 1.0:
        raise ValueError("power must be between 0 and 1")
    if delta <= 0 or not 0.0 < p < 1.0:
        return None
    z_alpha = _z_for_level(level)
    z_power = _inverse_normal(power)
    if z_alpha + z_power <= 0.0:
        return None
    n = 2.0 * (z_alpha + z_power) ** 2 * p * (1.0 - p) / (delta * delta)
    return int(np.ceil(n))
