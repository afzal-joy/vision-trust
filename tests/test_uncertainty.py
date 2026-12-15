"""Tests for uncertainty estimation and significance testing."""

from __future__ import annotations

import numpy as np
import pytest

from vision_trust.metrics.uncertainty import (
    MIN_RELIABLE_SAMPLES,
    MetricEstimate,
    bootstrap_estimate,
    mcnemar_test,
    minimum_detectable_difference,
    paired_bootstrap_test,
    proportion_estimate,
    samples_needed,
    wilson_interval,
)


def test_wilson_known_values() -> None:
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3)
    assert high == pytest.approx(0.7634, abs=1e-3)


def test_wilson_clamps_to_unit_interval() -> None:
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert high < 1.0
    low2, high2 = wilson_interval(10, 10)
    assert high2 == 1.0
    assert low2 > 0.0


def test_wilson_coverage_near_nominal() -> None:
    """The interval should contain the true proportion ~95% of the time."""
    rng = np.random.default_rng(123)
    true_p, n, trials = 0.7, 200, 1500
    covered = 0
    for _ in range(trials):
        successes = int(rng.binomial(n, true_p))
        low, high = wilson_interval(successes, n)
        if low <= true_p <= high:
            covered += 1
    rate = covered / trials
    assert 0.925 <= rate <= 0.975, f"coverage {rate:.3f} outside expected band"


def test_proportion_estimate_flags_small_n() -> None:
    small = proportion_estimate(9, 10)
    assert small.underpowered is True
    assert small.n == 10
    large = proportion_estimate(900, 1000)
    assert large.underpowered is False
    assert large.ci_low < large.value < large.ci_high


def test_metric_estimate_serializes() -> None:
    estimate = MetricEstimate(
        value=0.9, n=100, ci_low=0.85, ci_high=0.94, method="wilson"
    )
    data = estimate.to_dict()
    assert data["value"] == 0.9
    assert data["n"] == 100
    assert data["ci_low"] == 0.85
    assert set(data) >= {"value", "n", "ci_low", "ci_high", "method", "level"}
    assert estimate.width == pytest.approx(0.09)


def test_bootstrap_estimate_is_deterministic_given_seed() -> None:
    data = np.random.default_rng(0).normal(size=100)
    first = bootstrap_estimate(
        lambda idx: float(data[idx].mean()), data, n_resamples=200, seed=5
    )
    second = bootstrap_estimate(
        lambda idx: float(data[idx].mean()), data, n_resamples=200, seed=5
    )
    assert first.ci_low == second.ci_low
    assert first.ci_high == second.ci_high
    assert first.n_resamples == 200


def test_bootstrap_interval_contains_observed_mean() -> None:
    data = np.random.default_rng(1).normal(loc=3.0, scale=1.0, size=300)
    estimate = bootstrap_estimate(
        lambda idx: float(data[idx].mean()), data, n_resamples=500, seed=2
    )
    assert estimate.ci_low <= estimate.value <= estimate.ci_high


def test_paired_bootstrap_detects_real_improvement() -> None:
    rng = np.random.default_rng(7)
    n = 400
    a = rng.binomial(1, 0.7, n).astype(bool)
    b = a.copy()
    wrong = np.where(~a)[0]
    fixed = wrong[rng.random(len(wrong)) < 0.5]
    b[fixed] = True

    result = paired_bootstrap_test(a.astype(float), b.astype(float), seed=1)
    assert result.difference > 0.1
    assert result.significant is True
    assert result.p_value < 0.01


def test_paired_bootstrap_same_data_is_not_significant() -> None:
    rng = np.random.default_rng(3)
    a = rng.binomial(1, 0.8, 300).astype(float)
    result = paired_bootstrap_test(a, a.copy(), seed=1)
    assert result.difference == 0.0
    assert result.significant is False


def test_mcnemar_detects_asymmetry() -> None:
    rng = np.random.default_rng(11)
    n = 300
    a = rng.binomial(1, 0.6, n).astype(bool)
    b = a.copy()
    wrong = np.where(~a)[0]
    b[wrong[rng.random(len(wrong)) < 0.6]] = True
    result = mcnemar_test(a, b)
    assert result.significant is True
    assert result.p_value < 0.01


def test_mcnemar_identical_is_not_significant() -> None:
    a = np.array([True, False, True, True])
    assert mcnemar_test(a, a.copy()).p_value == 1.0


def test_paired_requires_equal_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        paired_bootstrap_test(np.zeros(5), np.zeros(4))


def test_samples_needed_increases_as_effect_shrinks() -> None:
    coarse = samples_needed(0.05)
    fine = samples_needed(0.01)
    assert coarse is not None and fine is not None
    assert fine > coarse


def test_minimum_detectable_difference_decreases_with_n() -> None:
    small_n = minimum_detectable_difference(0.5, 100)
    large_n = minimum_detectable_difference(0.5, 10000)
    assert small_n is not None and large_n is not None
    assert large_n < small_n


def test_minimum_detectable_difference_matches_planning_table() -> None:
    # n=4361 for delta=0.03 at p=0.5 is the documented planning figure.
    needed = samples_needed(0.03, p=0.5)
    assert needed is not None
    assert 4000 < needed < 4800


def test_min_reliable_samples_constant_documented() -> None:
    assert MIN_RELIABLE_SAMPLES == 30
