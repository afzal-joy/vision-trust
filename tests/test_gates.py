"""Tests for CI gate evaluation."""

from __future__ import annotations

from vision_trust.reporting.gates import evaluate_gates


def _report() -> dict:
    return {
        "summary": {"accuracy": 0.8, "mean_corruption_accuracy": 0.7},
        "sections": {"calibration": {"ece": 0.02}},
    }


def test_gate_pass_and_fail() -> None:
    policy = {
        "gates": {
            "min_accuracy": 0.75,
            "max_ece": 0.05,
            "min_mean_corruption_accuracy": 0.8,
        }
    }
    outcome = evaluate_gates(_report(), policy)
    by_name = {r.name: r for r in outcome.results}
    assert by_name["min_accuracy"].passed is True
    assert by_name["max_ece"].passed is True
    assert by_name["min_mean_corruption_accuracy"].passed is False
    assert outcome.passed is False
    assert len(outcome.failures) == 1


def test_outcome_passed_when_all_green() -> None:
    outcome = evaluate_gates(_report(), {"gates": {"min_accuracy": 0.5}})
    assert outcome.passed is True
    assert outcome.failures == []
    assert bool(outcome) is True


def test_required_section_gate() -> None:
    policy = {"gates": {"required_sections": ["calibration", "ood"]}}
    outcome = evaluate_gates(_report(), policy)
    by_name = {r.name: r for r in outcome.results}
    assert by_name["required_section:calibration"].passed is True
    assert by_name["required_section:ood"].passed is False
    assert outcome.passed is False


def test_regression_gate_improved() -> None:
    baseline = {"sections": {"calibration": {"ece": 0.10}}}
    current = {"sections": {"calibration": {"ece": 0.08}}}
    outcome = evaluate_gates(
        current, {"gates": {"max_ece_regression": 0.01}}, baseline=baseline
    )
    assert outcome.passed is True


def test_regression_gate_worse() -> None:
    baseline = {"sections": {"calibration": {"ece": 0.05}}}
    current = {"sections": {"calibration": {"ece": 0.10}}}
    outcome = evaluate_gates(
        current, {"gates": {"max_ece_regression": 0.01}}, baseline=baseline
    )
    assert outcome.passed is False
    assert "deteriorated" in outcome.failures[0].message


def test_regression_gate_without_baseline_fails() -> None:
    outcome = evaluate_gates(
        {"sections": {"calibration": {"ece": 0.05}}},
        {"gates": {"max_ece_regression": 0.01}},
    )
    assert outcome.passed is False


def test_unknown_gate_fails_loudly() -> None:
    outcome = evaluate_gates(_report(), {"gates": {"min_not_a_metric": 1}})
    assert outcome.passed is False
    assert "Unknown gate" in outcome.results[0].message
