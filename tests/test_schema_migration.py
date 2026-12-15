"""Tests for v1->v2 schema migration, release files, and CI matrix."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from vision_trust.cli import main as cli_main
from vision_trust.core.schema_version import SCHEMA_VERSION
from vision_trust.reporting.compare import compare_runs
from vision_trust.storage.migration import is_supported_schema, migrate_report


def test_schema_v1_to_v2_migration_and_cli_compat(tmp_path: Path) -> None:
    assert is_supported_schema(1) is True
    assert is_supported_schema(SCHEMA_VERSION) is True
    assert is_supported_schema(99) is False

    v1_payload: dict[str, Any] = {
        "manifest": {
            "schema_version": 1,
            "run_id": "legacy-v1-run",
            "created_at": "2025-01-01T00:00:00Z",
            "task": "detection",
            "model_name": "LegacyDetector",
            "adapter": "torch_detector",
            "model_fingerprint": "m1",
            "framework": "pytorch",
            "device": "cpu",
            "dataset_name": "coco",
            "split": "val",
            "dataset_fingerprint": "ds-fp",
            "size": 10,
            "config_hash": "cfg-0",
            "seed": 42,
        },
        "sections": {"detection": {"map": 0.72}},
        "summary": {"box_map": 0.72, "map50": 0.90},
    }

    migrated = migrate_report(v1_payload)
    assert migrated["manifest"]["schema_version"] == 2
    assert migrated["manifest"]["environment"]["migrated_from_schema"] == "1"
    assert migrated["summary"]["map"] == pytest.approx(0.72)
    assert migrated["protocol"]["id_dataset"]["fingerprint"] == "ds-fp"
    # Original payload is untouched (pure copy).
    assert v1_payload["manifest"]["schema_version"] == 1

    # Idempotent on v2 reports
    migrated_twice = migrate_report(migrated)
    assert migrated_twice["manifest"]["schema_version"] == 2

    # End-to-end compatibility through compare_runs and CLI report/protocol
    r1 = tmp_path / "r1"
    r2 = tmp_path / "r2"
    r1.mkdir()
    r2.mkdir()
    (r1 / "report.json").write_text(json.dumps(v1_payload), encoding="utf-8")
    v2_cur = migrate_report(v1_payload)
    v2_cur["manifest"]["run_id"] = "v2-run"
    v2_cur["summary"]["map"] = 0.78
    (r2 / "report.json").write_text(json.dumps(v2_cur), encoding="utf-8")

    comp = compare_runs(r1, r2)
    map_delta = next(d for d in comp.deltas if d.metric == "map")
    assert map_delta.delta == pytest.approx(0.06)
    assert (
        cli_main(["report", "--run", str(r1), "--html", str(tmp_path / "out.html")])
        == 0
    )
    assert (tmp_path / "out.html").exists()

    with pytest.raises(ValueError, match="Unsupported report schema_version"):
        migrate_report({"manifest": {"schema_version": 999}})


def test_release_files_and_ci_matrix() -> None:
    for doc_file in (
        "LICENSE",
        "CHANGELOG.md",
        "pyproject.toml",
        ".github/workflows/ci.yml",
    ):
        assert Path(doc_file).exists(), f"Missing release file: {doc_file}"

    ci = yaml.safe_load(Path(".github/workflows/ci.yml").read_text(encoding="utf-8"))
    jobs = ci["jobs"]
    assert "test-base-only" in jobs
    assert jobs["test"]["strategy"]["matrix"]["python-version"] == [
        "3.11",
        "3.12",
        "3.13",
    ]
