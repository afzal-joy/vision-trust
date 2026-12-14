"""Run-to-run comparison for vision-trust."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Metrics compared by default, with how to read a change.
COMPARABLE_METRICS: dict[str, tuple[str, str]] = {
    "accuracy": ("summary.accuracy", "higher_is_better"),
    "ece": ("sections.calibration.ece", "lower_is_better"),
    "mce": ("sections.calibration.mce", "lower_is_better"),
    "brier": ("sections.calibration.brier", "lower_is_better"),
    "nll": ("sections.calibration.nll", "lower_is_better"),
    "adaptive_ece": ("sections.calibration.adaptive_ece", "lower_is_better"),
    "mean_corruption_accuracy": (
        "summary.mean_corruption_accuracy",
        "higher_is_better",
    ),
    "ood_auroc_msp": ("sections.ood.msp.auroc", "higher_is_better"),
    "ood_auroc_energy": ("sections.ood.energy.auroc", "higher_is_better"),
    "ood_auroc_mahalanobis": ("sections.ood.mahalanobis.auroc", "higher_is_better"),
    "ood_auroc_knn": ("sections.ood.knn.auroc", "higher_is_better"),
    "ood_auroc_max_logit": ("sections.ood.max_logit.auroc", "higher_is_better"),
    "ood_auroc_feature_norm": ("sections.ood.feature_norm.auroc", "higher_is_better"),
    "abstention_coverage": ("summary.abstention_coverage", "higher_is_better"),
    "abstention_selective_risk": (
        "summary.abstention_selective_risk",
        "lower_is_better",
    ),
    "conformal_coverage": ("summary.conformal_coverage", "higher_is_better"),
    "conformal_avg_set_size": ("summary.conformal_avg_set_size", "lower_is_better"),
    # Detection
    "map": ("summary.map", "higher_is_better"),
    "map50": ("summary.map50", "higher_is_better"),
    "d_ece": ("summary.d_ece", "lower_is_better"),
    "mean_corruption_map": ("summary.mean_corruption_map", "higher_is_better"),
    # Segmentation
    "miou": ("summary.miou", "higher_is_better"),
    "dice": ("summary.dice", "higher_is_better"),
    "pixel_accuracy": ("summary.pixel_accuracy", "higher_is_better"),
    "pixel_ece": ("summary.pixel_ece", "lower_is_better"),
    "mean_corruption_miou": ("summary.mean_corruption_miou", "higher_is_better"),
}


@dataclass
class MetricDelta:
    """Difference between two runs for a single metric."""

    metric: str
    baseline: float | None
    current: float | None
    delta: float | None
    direction: str
    improved: bool | None
    significant: bool | None = None
    p_value: float | None = None
    significance_method: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "baseline": self.baseline,
            "current": self.current,
            "delta": self.delta,
            "direction": self.direction,
            "improved": self.improved,
            "significant": self.significant,
            "p_value": self.p_value,
            "significance_method": self.significance_method,
        }

    def verdict(self) -> str:
        """Human-readable verdict combining direction and significance."""
        if self.improved is None:
            return "unchanged"
        if self.significant is False:
            return "no significant difference"
        return "improved" if self.improved else "worse"


@dataclass
class RunComparison:
    """Comparison of two vision-trust runs."""

    baseline_run: str
    current_run: str
    deltas: list[MetricDelta] = field(default_factory=list)
    same_dataset: bool | None = None
    same_model: bool | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_run": self.baseline_run,
            "current_run": self.current_run,
            "same_dataset": self.same_dataset,
            "same_model": self.same_model,
            "warnings": self.warnings,
            "metrics": [delta.to_dict() for delta in self.deltas],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def to_text(self) -> str:
        """Plain-text table for terminals."""
        lines = [
            f"baseline: {self.baseline_run}",
            f"current:  {self.current_run}",
        ]
        for warning in self.warnings:
            lines.append(f"WARNING: {warning}")
        lines.append("")
        lines.append(
            f"{'metric':<32}{'baseline':>12}{'current':>12}{'delta':>12}  "
            f"{'verdict':<26}"
        )
        for delta in self.deltas:
            lines.append(
                f"{delta.metric:<32}"
                f"{_fmt(delta.baseline):>12}"
                f"{_fmt(delta.current):>12}"
                f"{_fmt(delta.delta):>12}  "
                f"{delta.verdict():<26}"
            )
        if any(d.significant is not None for d in self.deltas):
            lines.append("")
            lines.append(
                "note: significance is judged by non-overlapping 95% intervals; "
                "absence of significance is not evidence of equivalence"
            )
        return "\n".join(lines)


def _known(value: Any) -> Any:
    """Return the value unless it is a placeholder fingerprint."""
    if value in (None, "", "unknown"):
        return None
    return value


# Report metric path -> estimates path (the section holding its MetricEstimate).
_ESTIMATE_PATHS: dict[str, str] = {
    "summary.accuracy": "sections.calibration.estimates.accuracy",
    "sections.calibration.ece": "sections.calibration.estimates.ece",
    "summary.map": "sections.detection.estimates.map",
    "summary.miou": "sections.segmentation.estimates.miou",
}


def _get_ci(report: dict[str, Any], metric_path: str) -> tuple[float, float] | None:
    """Look up the confidence interval for a metric, if one was recorded."""
    estimate_path = _ESTIMATE_PATHS.get(metric_path)
    if estimate_path is None:
        return None
    estimate = _get_path(report, estimate_path)
    if not isinstance(estimate, dict):
        return None
    low = estimate.get("ci_low")
    high = estimate.get("ci_high")
    if low is None or high is None:
        return None
    return float(low), float(high)


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def _get_path(data: dict[str, Any], path: str) -> Any:
    cur: Any = data
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def load_report(run_path: str | Path) -> dict[str, Any]:
    """Load and schema-migrate report.json from a run directory or file."""
    from vision_trust.storage.migration import migrate_report

    path = Path(run_path)
    if path.is_dir():
        path = path / "report.json"
    if not path.exists():
        raise FileNotFoundError(f"report.json not found: {path}")
    found: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return migrate_report(found)


def compare_reports(
    baseline: dict[str, Any],
    current: dict[str, Any],
) -> RunComparison:
    """Compare two report dicts."""
    comparison = RunComparison(
        baseline_run=str(baseline.get("manifest", {}).get("run_id", "baseline")),
        current_run=str(current.get("manifest", {}).get("run_id", "current")),
    )

    baseline_manifest = baseline.get("manifest", {}) or {}
    current_manifest = current.get("manifest", {}) or {}

    baseline_dataset = _known(baseline_manifest.get("dataset_fingerprint"))
    current_dataset = _known(current_manifest.get("dataset_fingerprint"))
    if baseline_dataset and current_dataset:
        comparison.same_dataset = baseline_dataset == current_dataset
        if not comparison.same_dataset:
            comparison.warnings.append(
                "runs used different datasets; metric deltas may not be comparable"
            )
    elif not baseline_dataset or not current_dataset:
        comparison.warnings.append(
            "at least one run is missing a dataset fingerprint; "
            "dataset identity is unverified"
        )

    baseline_model = _known(baseline_manifest.get("model_fingerprint"))
    current_model = _known(current_manifest.get("model_fingerprint"))
    if baseline_model and current_model:
        comparison.same_model = baseline_model == current_model
        if not comparison.same_model:
            if comparison.same_dataset is True:
                comparison.warnings.append(
                    "runs used different models on the same dataset"
                )
            else:
                comparison.warnings.append(
                    "runs used different models; metric deltas reflect both model "
                    "and data"
                )
    elif not baseline_model or not current_model:
        comparison.warnings.append(
            "at least one run is missing a model fingerprint; "
            "model identity is unverified"
        )

    for metric, (path, direction) in COMPARABLE_METRICS.items():
        previous = _get_path(baseline, path)
        latest = _get_path(current, path)
        if previous is None and latest is None:
            continue
        delta: float | None = None
        improved: bool | None = None
        if previous is not None and latest is not None:
            try:
                delta = float(latest) - float(previous)
                if abs(delta) < 1e-12:
                    improved = None
                else:
                    improved = (
                        delta > 0 if direction == "higher_is_better" else delta < 0
                    )
            except (TypeError, ValueError):
                delta = None

        significant: bool | None = None
        p_value: float | None = None
        significance_method: str | None = None
        # Overlap-based significance: if both intervals are present on the same
        # sample set and do not overlap, the difference is very likely real.
        baseline_ci = _get_ci(baseline, path)
        current_ci = _get_ci(current, path)
        if baseline_ci and current_ci:
            low_a, high_a = baseline_ci
            low_b, high_b = current_ci
            separated = high_a < low_b or high_b < low_a
            significant = bool(separated)
            significance_method = "interval_non_overlap"

        comparison.deltas.append(
            MetricDelta(
                metric=metric,
                baseline=previous,
                current=latest,
                delta=delta,
                direction=direction,
                improved=improved,
                significant=significant,
                p_value=p_value,
                significance_method=significance_method,
            )
        )
    return comparison


def _load_classification_records(
    run_dir: Path,
) -> dict[str, dict[str, Any]] | None:
    pred_file = run_dir / "predictions" / "classification_predictions.jsonl"
    if not pred_file.exists():
        return None
    by_id: dict[str, dict[str, Any]] = {}
    for line in pred_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = row.get("sample_id")
        target = row.get("target")
        pred_label = row.get("pred_label")
        if sample_id is None or target is None or pred_label is None:
            continue
        if int(target) < 0:
            continue
        probs = row.get("probs")
        target_i = int(target)
        entry: dict[str, Any] = {"correct": int(pred_label) == target_i}
        if isinstance(probs, list) and 0 <= target_i < len(probs):
            p_arr = np.asarray(probs, dtype=float)
            one_hot = np.zeros_like(p_arr)
            one_hot[target_i] = 1.0
            entry["brier"] = float(np.sum((p_arr - one_hot) ** 2))
            entry["nll"] = float(-np.log(max(float(p_arr[target_i]), 1e-12)))
        by_id[str(sample_id)] = entry
    return by_id or None


def compare_runs(baseline_run: str | Path, current_run: str | Path) -> RunComparison:
    """Load and compare two run directories."""
    base_dir = Path(baseline_run)
    curr_dir = Path(current_run)
    comparison = compare_reports(load_report(base_dir), load_report(curr_dir))
    if comparison.same_dataset is True and base_dir.is_dir() and curr_dir.is_dir():
        base_rec = _load_classification_records(base_dir)
        curr_rec = _load_classification_records(curr_dir)
        if base_rec and curr_rec:
            common = sorted(set(base_rec) & set(curr_rec))
            if common:
                from vision_trust.metrics.uncertainty import (
                    mcnemar_test,
                    paired_bootstrap_test,
                )

                a = np.array([base_rec[sid]["correct"] for sid in common], dtype=bool)
                b = np.array([curr_rec[sid]["correct"] for sid in common], dtype=bool)
                sig = mcnemar_test(a, b, metric="accuracy")
                for delta in comparison.deltas:
                    if delta.metric == "accuracy":
                        delta.p_value = sig.p_value
                        delta.significant = sig.significant
                        delta.significance_method = sig.method
                        break

                for metric_name in ("brier", "nll"):
                    if all(
                        metric_name in base_rec[sid] and metric_name in curr_rec[sid]
                        for sid in common
                    ):
                        va = np.array(
                            [base_rec[sid][metric_name] for sid in common], dtype=float
                        )
                        vb = np.array(
                            [curr_rec[sid][metric_name] for sid in common], dtype=float
                        )
                        bs = paired_bootstrap_test(va, vb, metric=metric_name, seed=0)
                        for delta in comparison.deltas:
                            if delta.metric == metric_name:
                                delta.p_value = bs.p_value
                                delta.significant = bs.significant
                                delta.significance_method = bs.method
                                break
    return comparison


def comparison_to_markdown(
    comparison: RunComparison,
    *,
    gate_outcome: Any = None,
    drift: dict[str, Any] | None = None,
) -> str:
    """Render a compact Markdown Trust Diff table for pull requests."""
    lines: list[str] = [
        "### `vision-trust` Trust Diff",
        "",
        f"- **Baseline:** `{comparison.baseline_run}`",
        f"- **Candidate:** `{comparison.current_run}`",
    ]
    if gate_outcome is not None:
        passed = bool(getattr(gate_outcome, "passed", False))
        badge = "PASS" if passed else "FAIL"
        lines.append(f"- **CI Gate Verdict:** **{badge}**")
    if comparison.warnings:
        lines.append("")
        for w in comparison.warnings:
            lines.append(f"> Warning: {w}")

    lines.extend(
        [
            "",
            "| Metric | Baseline | Candidate | Delta | p-value | Verdict |",
            "| :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for d in comparison.deltas:
        p_str = f"{d.p_value:.4f}" if d.p_value is not None else "—"
        delta_str = f"{d.delta:+.4f}" if d.delta is not None else "n/a"
        lines.append(
            f"| `{d.metric}` | {_fmt(d.baseline)} | {_fmt(d.current)} | "
            f"{delta_str} | {p_str} | {d.verdict()} |"
        )

    if drift and isinstance(drift.get("summary"), dict):
        s = drift["summary"]
        lines.extend(
            [
                "",
                "#### Drift Summary",
                "| Signal | Value |",
                "| :--- | ---: |",
            ]
        )
        for key in ("confidence_drift", "prediction_drift", "embedding_drift"):
            val = s.get(key)
            lines.append(
                f"| `{key}` | {float(val):.4f} |"
                if isinstance(val, (int, float))
                else f"| `{key}` | n/a |"
            )

    if gate_outcome is not None and getattr(gate_outcome, "results", None):
        lines.extend(
            [
                "",
                "#### Gate Checks",
                "| Gate | Status | Detail |",
                "| :--- | :--- | :--- |",
            ]
        )
        for res in gate_outcome.results:
            st = "PASS" if getattr(res, "passed", False) else "FAIL"
            msg = getattr(res, "message", "")
            lines.append(f"| `{getattr(res, 'name', '')}` | {st} | {msg} |")
    return "\n".join(lines) + "\n"


def comparison_to_html(comparison: RunComparison) -> str:
    """Render a comparison as a small self-contained HTML page."""
    rows = "".join(
        f"<tr><td>{html.escape(delta.metric)}</td>"
        f"<td>{html.escape(_fmt(delta.baseline))}</td>"
        f"<td>{html.escape(_fmt(delta.current))}</td>"
        f"<td>{html.escape(_fmt(delta.delta))}</td>"
        f"<td>{html.escape(delta.verdict())}</td></tr>"
        for delta in comparison.deltas
    )
    warnings = "".join(f"<li>{html.escape(w)}</li>" for w in comparison.warnings)
    return f"""<!doctype html>
<html><head><meta charset='utf-8'><title>vision-trust comparison</title>
<style>
body {{ font-family: sans-serif; margin: 2rem; }}
table {{ border-collapse: collapse; }}
th, td {{ border: 1px solid #ddd; padding: 0.4rem 0.8rem; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
</style></head>
<body>
<h1>Run comparison</h1>
<p><b>baseline:</b> {html.escape(comparison.baseline_run)}<br>
<b>current:</b> {html.escape(comparison.current_run)}</p>
<ul>{warnings}</ul>
<table>
<thead><tr><th>metric</th><th>baseline</th><th>current</th><th>delta</th>
<th>verdict</th></tr></thead>
<tbody>{rows}</tbody>
</table>
</body></html>"""


def save_comparison(
    comparison: RunComparison,
    json_path: str | Path | None = None,
    html_path: str | Path | None = None,
    markdown_path: str | Path | None = None,
    *,
    gate_outcome: Any = None,
    drift: dict[str, Any] | None = None,
) -> list[Path]:
    """Save a comparison as JSON, HTML, and/or Markdown. Returns written paths."""
    written: list[Path] = []
    if json_path is not None:
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(comparison.to_json(), encoding="utf-8")
        written.append(path)
    if html_path is not None:
        path = Path(html_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(comparison_to_html(comparison), encoding="utf-8")
        written.append(path)
    if markdown_path is not None:
        path = Path(markdown_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            comparison_to_markdown(comparison, gate_outcome=gate_outcome, drift=drift),
            encoding="utf-8",
        )
        written.append(path)
    return written


def load_baseline(path: str | Path) -> dict[str, Any]:
    """Load and schema-migrate a baseline report from a run dir, JSON, or YAML."""
    from vision_trust.storage.migration import migrate_report

    file_path = Path(path)
    if file_path.is_dir():
        file_path = file_path / "report.json"
    if not file_path.exists():
        raise FileNotFoundError(f"baseline not found: {file_path}")
    text = file_path.read_text(encoding="utf-8")
    if file_path.suffix in {".yaml", ".yml"}:
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("baseline must be a mapping")
    return migrate_report(data)
