"""Tests for the trust report API."""

from __future__ import annotations

from vision_trust.core.protocol import DatasetSplitProtocol, EvaluationProtocol
from vision_trust.core.types import TaskType
from vision_trust.reporting.report import TrustReport
from vision_trust.storage.run_store import RunManifest


def _report() -> TrustReport:
    manifest = RunManifest(run_id="r1", created_at="now", task=TaskType.CLASSIFICATION)
    protocol = EvaluationProtocol(
        id_dataset=DatasetSplitProtocol(root="data", size=100, fingerprint="abc123"),
        calibration_fit={"source": "id_dataset", "size": 50},
        calibration_eval={"source": "id_dataset", "size": 50},
    )
    return TrustReport(
        manifest=manifest,
        sections={"calibration": {"ece": 0.02}},
        summary_data={"accuracy": 0.9, "ece": 0.02},
        protocol=protocol,
    )


def test_report_summary_and_gate() -> None:
    report = _report()
    assert report.summary()["accuracy"] == 0.9
    outcome = report.gate({"gates": {"min_accuracy": 0.75, "max_ece": 0.05}})
    assert outcome.passed is True


def test_report_gate_reports_failure() -> None:
    outcome = _report().gate({"gates": {"min_accuracy": 0.95}})
    assert outcome.passed is False
    assert outcome.failures[0].name == "min_accuracy"


def test_report_serializes_protocol() -> None:
    data = _report().to_dict()
    assert data["protocol"]["id_dataset"]["fingerprint"] == "abc123"
    assert data["protocol"]["seed"] == 42


def test_report_html_contains_sections() -> None:
    html = _report().to_html()
    assert "Summary" in html
    assert "Calibration" in html
    assert "Provenance" in html
