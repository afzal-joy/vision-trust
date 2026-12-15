"""Tests for run-to-run comparison."""

from __future__ import annotations

import json
from pathlib import Path

from vision_trust.reporting.compare import (
    compare_reports,
    compare_runs,
    save_comparison,
)


def _report(
    run_id: str,
    accuracy: float,
    ece: float,
    dataset_fp: str = "same",
    model_fp: str = "modelA",
) -> dict:
    return {
        "manifest": {
            "run_id": run_id,
            "dataset_fingerprint": dataset_fp,
            "model_fingerprint": model_fp,
        },
        "sections": {"calibration": {"ece": ece}},
        "summary": {"accuracy": accuracy},
    }


def test_comparison_detects_improvement() -> None:
    baseline = _report("r1", accuracy=0.80, ece=0.10)
    current = _report("r2", accuracy=0.85, ece=0.06)
    comparison = compare_reports(baseline, current)
    by_name = {d.metric: d for d in comparison.deltas}
    assert by_name["accuracy"].improved is True
    assert by_name["ece"].improved is True
    assert comparison.warnings == []


def test_comparison_detects_regression() -> None:
    baseline = _report("r1", accuracy=0.90, ece=0.05)
    current = _report("r2", accuracy=0.70, ece=0.20)
    comparison = compare_reports(baseline, current)
    by_name = {d.metric: d for d in comparison.deltas}
    assert by_name["accuracy"].improved is False
    assert by_name["ece"].improved is False


def test_comparison_warns_on_different_dataset() -> None:
    baseline = _report("r1", accuracy=0.9, ece=0.05, dataset_fp="a")
    current = _report("r2", accuracy=0.9, ece=0.05, dataset_fp="b")
    comparison = compare_reports(baseline, current)
    assert comparison.same_dataset is False
    assert any("different datasets" in w for w in comparison.warnings)


def test_comparison_warns_on_different_model() -> None:
    baseline = _report("r1", accuracy=0.9, ece=0.05, model_fp="m1")
    current = _report("r2", accuracy=0.9, ece=0.05, model_fp="m2")
    comparison = compare_reports(baseline, current)
    assert comparison.same_model is False
    assert any("different models" in w for w in comparison.warnings)


def test_compare_runs_from_directories(tmp_path: Path) -> None:
    for name, payload in [
        ("run_a", _report("run_a", 0.8, 0.10)),
        ("run_b", _report("run_b", 0.9, 0.04)),
    ]:
        run_dir = tmp_path / name
        run_dir.mkdir()
        (run_dir / "report.json").write_text(json.dumps(payload), encoding="utf-8")

    comparison = compare_runs(tmp_path / "run_a", tmp_path / "run_b")
    assert comparison.baseline_run == "run_a"
    assert comparison.current_run == "run_b"

    written = save_comparison(
        comparison,
        json_path=tmp_path / "cmp.json",
        html_path=tmp_path / "cmp.html",
    )
    assert len(written) == 2
    assert (tmp_path / "cmp.json").exists()
    assert (tmp_path / "cmp.html").exists()

    data = json.loads((tmp_path / "cmp.json").read_text(encoding="utf-8"))
    assert data["metrics"]


def test_comparison_text_renders() -> None:
    comparison = compare_reports(_report("r1", 0.8, 0.1), _report("r2", 0.9, 0.05))
    text = comparison.to_text()
    assert "accuracy" in text
    assert "improved" in text


def test_missing_fingerprint_warns_but_does_not_claim_difference() -> None:
    baseline = _report("r1", accuracy=0.9, ece=0.05)
    baseline["manifest"].pop("dataset_fingerprint")
    current = _report("r2", accuracy=0.9, ece=0.05)
    comparison = compare_reports(baseline, current)
    assert comparison.same_dataset is None
    assert any("unverified" in warning for warning in comparison.warnings)
    assert not any("different datasets" in warning for warning in comparison.warnings)


def test_zero_delta_is_reported_as_unchanged() -> None:
    comparison = compare_reports(_report("r1", 0.9, 0.05), _report("r2", 0.9, 0.05))
    by_name = {delta.metric: delta for delta in comparison.deltas}
    assert by_name["accuracy"].improved is None
    assert "unchanged" in comparison.to_text()


def test_load_baseline_accepts_run_directory(tmp_path: Path) -> None:
    from vision_trust.reporting.compare import load_baseline

    run_dir = tmp_path / "run_a"
    run_dir.mkdir()
    (run_dir / "report.json").write_text(
        json.dumps(_report("run_a", 0.8, 0.1)), encoding="utf-8"
    )
    data = load_baseline(run_dir)
    assert data["manifest"]["run_id"] == "run_a"


def _report_with_ci(run_id: str, accuracy: float, low: float, high: float) -> dict:
    return {
        "manifest": {
            "run_id": run_id,
            "dataset_fingerprint": "same",
            "model_fingerprint": "same",
        },
        "sections": {
            "calibration": {
                "ece": 0.05,
                "estimates": {
                    "accuracy": {
                        "value": accuracy,
                        "n": 200,
                        "ci_low": low,
                        "ci_high": high,
                        "method": "wilson",
                    }
                },
            }
        },
        "summary": {"accuracy": accuracy},
    }


def test_comparison_marks_non_overlapping_intervals_significant() -> None:
    baseline = _report_with_ci("r1", 0.80, 0.74, 0.85)
    current = _report_with_ci("r2", 0.92, 0.88, 0.95)
    comparison = compare_reports(baseline, current)
    by_name = {d.metric: d for d in comparison.deltas}
    accuracy = by_name["accuracy"]
    assert accuracy.significant is True
    assert accuracy.significance_method == "interval_non_overlap"
    assert accuracy.verdict() == "improved"


def test_comparison_marks_overlapping_intervals_not_significant() -> None:
    baseline = _report_with_ci("r1", 0.80, 0.74, 0.86)
    current = _report_with_ci("r2", 0.83, 0.77, 0.88)
    comparison = compare_reports(baseline, current)
    by_name = {d.metric: d for d in comparison.deltas}
    assert by_name["accuracy"].significant is False
    assert by_name["accuracy"].verdict() == "no significant difference"


def test_comparison_without_intervals_reports_unavailable_significance() -> None:
    comparison = compare_reports(_report("r1", 0.8, 0.1), _report("r2", 0.9, 0.05))
    by_name = {d.metric: d for d in comparison.deltas}
    assert by_name["accuracy"].significant is None
    assert by_name["accuracy"].significance_method is None
