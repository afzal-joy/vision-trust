"""CLI-level tests for task templates and task routing."""

from __future__ import annotations

import yaml

from vision_trust.cli import main
from vision_trust.config import EvaluationConfig


def _init(tmp_path, template: str) -> EvaluationConfig:
    code = main(["init", "--out", str(tmp_path), "--template", template])
    assert code == 0
    data = yaml.safe_load((tmp_path / "trust.yaml").read_text(encoding="utf-8"))
    return EvaluationConfig.model_validate(data)


def test_classification_template_is_valid(tmp_path) -> None:
    config = _init(tmp_path, "classification")
    assert config.task.value == "classification"
    assert config.model.adapter == "torch_classifier"
    assert "grad_cam" in config.suite.attribution


def test_detection_template_is_valid(tmp_path) -> None:
    config = _init(tmp_path, "detection")
    assert config.task.value == "detection"
    assert config.model.adapter == "torch_detector"
    assert config.suite.robustness


def test_segmentation_template_is_valid(tmp_path) -> None:
    config = _init(tmp_path, "segmentation")
    assert config.task.value == "segmentation"
    assert config.model.adapter == "torch_segmentation"
    assert config.model.num_classes == 21


def test_detection_evaluate_without_annotations_fails_cleanly(tmp_path, capsys) -> None:
    _init(tmp_path, "detection")
    code = main(
        [
            "evaluate",
            "--config",
            str(tmp_path / "trust.yaml"),
            "--output-dir",
            str(tmp_path / "runs"),
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "requires --annotations" in captured.err


def test_segmentation_evaluate_without_dirs_fails_cleanly(tmp_path, capsys) -> None:
    _init(tmp_path, "segmentation")
    code = main(
        [
            "evaluate",
            "--config",
            str(tmp_path / "trust.yaml"),
            "--output-dir",
            str(tmp_path / "runs"),
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "requires --images-dir" in captured.err
