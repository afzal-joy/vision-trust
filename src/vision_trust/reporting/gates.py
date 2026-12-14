"""CI gate policies for vision-trust reports.

Supports three kinds of gate:

1. Threshold gates  — absolute floor/ceiling on a report value.
2. Regression gates — comparison against a baseline run.
3. Required gates   — fail if a report section is missing.

All gate evaluation returns a `GateOutcome` whose `.passed` is the single answer a
CI job needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# name -> (report path, comparison operator)
THRESHOLD_GATES: dict[str, tuple[str, str]] = {
    "min_accuracy": ("summary.accuracy", ">="),
    "max_ece": ("sections.calibration.ece", "<="),
    "max_mce": ("sections.calibration.mce", "<="),
    "max_brier": ("sections.calibration.brier", "<="),
    "max_nll": ("sections.calibration.nll", "<="),
    "min_ood_auroc_msp": ("sections.ood.msp.auroc", ">="),
    "min_ood_auroc_energy": ("sections.ood.energy.auroc", ">="),
    "min_ood_auroc_mahalanobis": ("sections.ood.mahalanobis.auroc", ">="),
    "min_mean_corruption_accuracy": ("summary.mean_corruption_accuracy", ">="),
    "max_corruption_relative_drop": ("sections.robustness.relative_drop", "<="),
    "min_abstention_coverage": ("summary.abstention_coverage", ">="),
    "max_abstention_risk": ("summary.abstention_selective_risk", "<="),
    "min_conformal_coverage": ("summary.conformal_coverage", ">="),
    "max_conformal_avg_set_size": ("summary.conformal_avg_set_size", "<="),
    # Detection
    "min_map": ("summary.map", ">="),
    "min_map50": ("summary.map50", ">="),
    "min_mean_corruption_map": ("summary.mean_corruption_map", ">="),
    "max_d_ece": ("summary.d_ece", "<="),
    "min_detection_precision": ("summary.abstention_precision", ">="),
    # Segmentation
    "min_miou": ("summary.miou", ">="),
    "min_dice": ("summary.dice", ">="),
    "min_pixel_accuracy": ("summary.pixel_accuracy", ">="),
    "min_mean_corruption_miou": ("summary.mean_corruption_miou", ">="),
    "max_pixel_ece": ("summary.pixel_ece", "<="),
    "min_abstention_selective_miou": ("summary.abstention_selective_miou", ">="),
}

# Regression gate name -> (report path, direction)
# "up"  : current must not exceed baseline + tolerance  (e.g. ECE getting worse)
# "down": current must not fall below baseline - tolerance (e.g. accuracy dropping)
REGRESSION_GATES: dict[str, tuple[str, str]] = {
    "max_ece_regression": ("sections.calibration.ece", "up"),
    "max_brier_regression": ("sections.calibration.brier", "up"),
    "max_nll_regression": ("sections.calibration.nll", "up"),
    "max_accuracy_regression": ("summary.accuracy", "down"),
    "max_mean_corruption_accuracy_regression": (
        "summary.mean_corruption_accuracy",
        "down",
    ),
    "max_ood_auroc_msp_regression": ("sections.ood.msp.auroc", "down"),
    "max_map_regression": ("summary.map", "down"),
    "max_map50_regression": ("summary.map50", "down"),
    "max_miou_regression": ("summary.miou", "down"),
    "max_dice_regression": ("summary.dice", "down"),
}

# Drift gate name -> (drift dict path, comparison operator)
DRIFT_GATES: dict[str, tuple[str, str]] = {
    "max_confidence_drift": ("confidence_drift.ks_statistic", "<="),
    "max_confidence_psi": ("confidence_drift.psi", "<="),
    "max_confidence_wasserstein": ("confidence_drift.wasserstein_1", "<="),
    "max_prediction_drift": ("prediction_drift.tv_distance", "<="),
    "max_prediction_psi": ("prediction_drift.psi", "<="),
    "max_prediction_js": ("prediction_drift.js_divergence", "<="),
    "max_embedding_drift": ("embedding_drift.mmd", "<="),
    "max_embedding_frechet": ("embedding_drift.frechet_distance", "<="),
}


@dataclass(frozen=True)
class GateResult:
    """Outcome of a single gate check."""

    name: str
    passed: bool
    actual: float | int | bool | None
    expected: float | int | bool | None
    message: str
    kind: str = "threshold"


@dataclass
class GateOutcome:
    """Aggregate outcome of evaluating a gate policy."""

    results: list[GateResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True when every gate passed."""
        return all(result.passed for result in self.results)

    @property
    def failures(self) -> list[GateResult]:
        """Only the failing gates."""
        return [result for result in self.results if not result.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "results": [result.__dict__ for result in self.results],
            "failures": [result.__dict__ for result in self.failures],
        }

    def __bool__(self) -> bool:
        return self.passed


def _get_path(data: dict[str, Any], path: str) -> Any:
    cur: Any = data
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def evaluate_gates(
    report_dict: dict[str, Any],
    policy: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    *,
    drift: dict[str, Any] | None = None,
    baseline_dir: str | Path | None = None,
    current_dir: str | Path | None = None,
) -> GateOutcome:
    """Evaluate a gate policy against a report dict.

    Supported policy form:

    ```yaml
    gates:
      min_accuracy: 0.75                 # threshold
      max_ece_regression: 0.01           # needs --baseline
      fail_on_significant_regression: true
      max_confidence_drift: 0.15         # KS drift vs baseline
      required_sections: [ood]           # fail if missing
    ```
    """
    gates = policy.get("gates", policy)
    if not isinstance(gates, dict):
        raise ValueError("Gate policy must be a mapping of gate names to values")

    resolved_drift = drift
    outcome = GateOutcome()
    for key, expected in gates.items():
        if key == "require_protocol":
            if expected:
                protocol = report_dict.get("protocol")
                id_fp = (
                    (protocol.get("id_dataset") or {}).get("fingerprint")
                    if isinstance(protocol, dict)
                    else None
                )
                valid = isinstance(protocol, dict) and id_fp not in (
                    None,
                    "",
                    "unknown",
                )
                outcome.results.append(
                    GateResult(
                        name="require_protocol",
                        passed=valid,
                        actual=valid,
                        expected=True,
                        message=(
                            "evaluation protocol present"
                            if valid
                            else "report lacks a valid evaluation protocol"
                        ),
                        kind="required",
                    )
                )
        elif key == "required_sections":
            outcome.results.extend(_required_sections(report_dict, expected))
        elif key == "fail_on_significant_regression":
            res = _significant_regression_result(
                report_dict,
                expected,
                baseline=baseline,
                baseline_dir=baseline_dir,
                current_dir=current_dir,
            )
            if res is not None:
                outcome.results.append(res)
        elif key in DRIFT_GATES:
            if resolved_drift is None:
                section_drift = _get_path(report_dict, "sections.drift")
                if isinstance(section_drift, dict):
                    resolved_drift = section_drift
                elif baseline_dir is not None and current_dir is not None:
                    from vision_trust.metrics.drift import compute_run_drift

                    resolved_drift = compute_run_drift(
                        baseline_dir, current_dir
                    ).to_dict()
            path, op = DRIFT_GATES[key]
            actual = (
                _get_path(resolved_drift, path)
                if isinstance(resolved_drift, dict)
                else None
            )
            if actual is None:
                outcome.results.append(
                    GateResult(
                        name=key,
                        passed=False,
                        actual=None,
                        expected=expected,
                        message=(
                            f"{key}: missing drift measurement '{path}' "
                            "(provide --baseline or --drift)"
                        ),
                        kind="drift",
                    )
                )
            else:
                outcome.results.append(
                    GateResult(
                        name=key,
                        passed=_compare(actual, op, expected),
                        actual=actual,
                        expected=expected,
                        message=f"{key}: actual={actual} expected {op} {expected}",
                        kind="drift",
                    )
                )
        elif key in THRESHOLD_GATES:
            path, op = THRESHOLD_GATES[key]
            actual = _get_path(report_dict, path)
            outcome.results.append(_threshold_result(key, actual, op, expected))
        elif key in REGRESSION_GATES:
            path, direction = REGRESSION_GATES[key]
            outcome.results.append(
                _regression_result(
                    key, report_dict, path, direction, expected, baseline
                )
            )
        elif isinstance(expected, dict) and "path" in expected:
            outcome.results.append(_explicit_result(key, report_dict, expected))
        else:
            outcome.results.append(
                GateResult(
                    name=key,
                    passed=False,
                    actual=None,
                    expected=expected,
                    message=f"Unknown gate: {key}",
                    kind="unknown",
                )
            )
    return outcome


def _significant_regression_result(
    report_dict: dict[str, Any],
    spec: Any,
    *,
    baseline: dict[str, Any] | None,
    baseline_dir: str | Path | None,
    current_dir: str | Path | None,
) -> GateResult | None:
    alpha = 0.05
    target_metrics: set[str] | None = None
    if isinstance(spec, bool):
        if not spec:
            return None
    elif isinstance(spec, dict):
        if not spec.get("enabled", True):
            return None
        alpha = float(spec.get("alpha", 0.05))
        if isinstance(spec.get("metrics"), list):
            target_metrics = {str(m) for m in spec["metrics"]}
    elif isinstance(spec, list):
        target_metrics = {str(m) for m in spec}
        if not target_metrics:
            return None
    elif not spec:
        return None

    from vision_trust.reporting.compare import compare_reports, compare_runs

    if baseline_dir is not None and current_dir is not None:
        comparison = compare_runs(baseline_dir, current_dir)
    elif baseline is not None:
        comparison = compare_reports(baseline, report_dict)
    else:
        return GateResult(
            name="fail_on_significant_regression",
            passed=False,
            actual=None,
            expected=spec,
            message="fail_on_significant_regression: no baseline provided",
            kind="regression",
        )

    regressed: list[str] = []
    for d in comparison.deltas:
        if target_metrics is not None and d.metric not in target_metrics:
            continue
        if d.improved is False and d.significant is True:
            if d.p_value is None or d.p_value < alpha:
                p_txt = f", p={d.p_value:.4f}" if d.p_value is not None else ""
                regressed.append(f"{d.metric} ({d.delta:+.4f}{p_txt})")

    passed = len(regressed) == 0
    return GateResult(
        name="fail_on_significant_regression",
        passed=passed,
        actual=len(regressed),
        expected=0,
        message=(
            "no statistically significant regressions detected"
            if passed
            else f"significant regression on: {', '.join(regressed)}"
        ),
        kind="regression",
    )


def _threshold_result(name: str, actual: Any, op: str, expected: Any) -> GateResult:
    passed = _compare(actual, op, expected)
    return GateResult(
        name=name,
        passed=passed,
        actual=actual,
        expected=expected,
        message=f"{name}: actual={actual} expected {op} {expected}",
        kind="threshold",
    )


def _regression_result(
    name: str,
    report: dict[str, Any],
    path: str,
    direction: str,
    tolerance: Any,
    baseline: dict[str, Any] | None,
) -> GateResult:
    if baseline is None:
        return GateResult(
            name=name,
            passed=False,
            actual=None,
            expected=tolerance,
            message=f"{name}: no baseline provided for regression gate",
            kind="regression",
        )
    current = _get_path(report, path)
    previous = _get_path(baseline, path)
    if current is None or previous is None:
        return GateResult(
            name=name,
            passed=False,
            actual=current,
            expected=previous,
            message=f"{name}: missing value (current={current}, baseline={previous})",
            kind="regression",
        )
    try:
        delta = float(current) - float(previous)
        limit = abs(float(tolerance))
    except (TypeError, ValueError):
        return GateResult(
            name=name,
            passed=False,
            actual=current,
            expected=previous,
            message=f"{name}: non-numeric value",
            kind="regression",
        )

    if direction == "up":
        passed = delta <= limit
        verdict = "deteriorated by" if delta > limit else "changed by"
    else:
        passed = (-delta) <= limit
        verdict = "deteriorated by" if (-delta) > limit else "changed by"

    return GateResult(
        name=name,
        passed=passed,
        actual=current,
        expected=previous,
        message=(
            f"{name}: {verdict} {abs(delta):.4f} "
            f"(current={current}, baseline={previous}, tolerance={limit})"
        ),
        kind="regression",
    )


def _required_sections(report: dict[str, Any], required: Any) -> list[GateResult]:
    if isinstance(required, str):
        required = [required]
    sections = report.get("sections", {}) or {}
    results: list[GateResult] = []
    for section in required:
        present = section in sections
        results.append(
            GateResult(
                name=f"required_section:{section}",
                passed=present,
                actual=present,
                expected=True,
                message=(
                    f"required section '{section}': "
                    f"{'present' if present else 'missing'}"
                ),
                kind="required",
            )
        )
    return results


def _explicit_result(
    name: str, report: dict[str, Any], spec: dict[str, Any]
) -> GateResult:
    path = str(spec["path"])
    op = str(spec.get("op", ">="))
    expected = spec["value"]
    actual = _get_path(report, path)
    return GateResult(
        name=name,
        passed=_compare(actual, op, expected),
        actual=actual,
        expected=expected,
        message=f"{name}: actual={actual} expected {op} {expected}",
        kind="threshold",
    )


def _compare(actual: Any, op: str, expected: Any) -> bool:
    if actual is None:
        return False
    try:
        actual_f = float(actual)
        expected_f = float(expected)
    except (TypeError, ValueError):
        return False
    if op == ">=":
        return actual_f >= expected_f
    if op == "<=":
        return actual_f <= expected_f
    if op == ">":
        return actual_f > expected_f
    if op == "<":
        return actual_f < expected_f
    if op == "==":
        return actual_f == expected_f
    return False


def load_gate_policy(path: str | Path) -> dict[str, Any]:
    """Load a gate policy YAML file."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Gate policy YAML must be a mapping")
    return data
