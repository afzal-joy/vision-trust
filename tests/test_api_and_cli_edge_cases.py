"""Regression tests for API, presets, adapters, config, plugins, and CLI fixes."""

from __future__ import annotations

import builtins
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from pydantic import ValidationError
from torch import nn
from torch.utils.data import DataLoader

import vision_trust
from vision_trust.adapters.callable_adapter import (
    CallableClassifierAdapter,
    CallableDetectorAdapter,
    CallableSegmentationAdapter,
)
from vision_trust.adapters.hf_adapter import (
    HuggingFaceClassifierAdapter,
    HuggingFaceDetectorAdapter,
    HuggingFaceSegmentationAdapter,
)
from vision_trust.adapters.torchvision_adapters import TorchvisionSegmentationAdapter
from vision_trust.api import SUITE_PRESETS, _normalize_samples, _resolve_adapter
from vision_trust.builtins import register_builtins
from vision_trust.cli import main
from vision_trust.config import (
    CalibrationConfig,
    DatasetConfig,
    EvaluationConfig,
    RuntimeConfig,
    SuiteConfig,
)
from vision_trust.core.errors import ConfigError
from vision_trust.core.types import (
    ClassificationInput,
    DetectionInput,
    SegmentationInput,
    TaskType,
)
from vision_trust.data.image_folder import load_image_folder
from vision_trust.methods.geometric import GEOMETRIC_NAMES
from vision_trust.methods.robustness import CORRUPTIONS
from vision_trust.registry import _COMPONENTS, discover_plugins, get_component
from vision_trust.runner.model_loader import load_model_from_config


def _rgb(size: tuple[int, int] = (24, 24)) -> Image.Image:
    return Image.new("RGB", size, (100, 120, 140))


def test_suite_presets_use_valid_corruptions_and_geometric_names() -> None:
    for preset_name, task_map in SUITE_PRESETS.items():
        for task_name, cfg in task_map.items():
            for corr in cfg.get("robustness", []):
                assert corr in CORRUPTIONS, (
                    f"{preset_name}/{task_name} has unknown corruption {corr!r}"
                )
            for geo in cfg.get("geometric", []):
                assert geo in GEOMETRIC_NAMES, (
                    f"{preset_name}/{task_name} has unknown geometric {geo!r}"
                )


def test_api_device_auto_passthrough_and_config_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_devices: list[str] = []

    def _fake_resolve_device(dev: str) -> str:
        seen_devices.append(dev)
        return "cpu"

    monkeypatch.setattr("vision_trust.runner.base.resolve_device", _fake_resolve_device)
    model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))
    _resolve_adapter(
        model,
        TaskType.CLASSIFICATION,
        device="auto",
        transform=lambda img: torch.zeros((3, 8, 8)),
        class_names=None,
        target_layer=None,
    )
    assert seen_devices == ["auto"]

    base_cfg = EvaluationConfig(
        task=TaskType.CLASSIFICATION,
        suite=SuiteConfig(**SUITE_PRESETS["ci_smoke"]["classification"]),
        runtime=RuntimeConfig(output_dir=str(tmp_path / "orig"), seed=1, device="cpu"),
    )
    samples = [
        (
            _rgb((16, 16)),
            i % 2,
        )
        for i in range(6)
    ]
    override_dir = tmp_path / "override"
    rep = vision_trust.evaluate(
        lambda _img: [1.0, 0.2],
        samples,
        task="classification",
        config=base_cfg,
        output_dir=override_dir,
        seed=99,
        budget="moderate",
        batch_size=3,
        class_names=["neg", "pos"],
        target_layer="layer0",
        suite="quick",
    )
    assert (override_dir / rep.manifest.run_id / "report.json").exists()
    assert rep.manifest.seed == 99
    # Caller's config must not be mutated.
    assert base_cfg.runtime.output_dir == str(tmp_path / "orig")
    assert base_cfg.runtime.seed == 1
    assert base_cfg.dataset.batch_size == 32
    assert base_cfg.model.class_names is None


def test_list_collated_detection_dataloader_and_unlabeled_dir_rejection(
    tmp_path: Path,
) -> None:
    raw_items = [
        (
            _rgb((24, 24)),
            {
                "boxes": np.array([[2.0, 2.0, 12.0, 12.0]]),
                "labels": np.array([1]),
            },
        )
        for _ in range(3)
    ]
    loader = DataLoader(raw_items, batch_size=2, collate_fn=lambda b: b)

    rep = vision_trust.evaluate(
        lambda _img: {
            "boxes": np.array([[2.0, 2.0, 12.0, 12.0]]),
            "scores": np.array([0.9]),
            "labels": np.array([1]),
        },
        loader,
        task="detection",
        suite="ci_smoke",
        category_names={1: "obj"},
        output_dir=tmp_path / "det_loader",
    )
    assert rep.summary()["n_samples"] == 3
    assert rep.summary()["map"] >= 0.99

    img_dir = tmp_path / "unlabeled_imgs"
    img_dir.mkdir()
    _rgb((24, 24)).save(img_dir / "a.png")

    with pytest.raises(ValueError, match="annotations_path"):
        _normalize_samples(img_dir, TaskType.DETECTION)
    with pytest.raises(ValueError, match="masks_dir"):
        _normalize_samples(img_dir, TaskType.SEGMENTATION)

    ood_det, _, _ = _normalize_samples(img_dir, TaskType.DETECTION, for_ood=True)
    ood_seg, _, _ = _normalize_samples(img_dir, TaskType.SEGMENTATION, for_ood=True)
    assert len(ood_det) == 1 and isinstance(ood_det[0], DetectionInput)
    assert len(ood_seg) == 1 and isinstance(ood_seg[0], SegmentationInput)


def test_config_field_constraints_and_empty_image_folder(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        CalibrationConfig(fit_split=0.0)
    with pytest.raises(ValidationError):
        CalibrationConfig(fit_split=1.0)
    with pytest.raises(ValidationError):
        CalibrationConfig(n_bins=0)
    with pytest.raises(ValidationError):
        DatasetConfig(batch_size=0)
    with pytest.raises(ValidationError):
        RuntimeConfig(ci_level=1.0)
    with pytest.raises(ValidationError):
        RuntimeConfig(bootstrap_resamples=0)
    with pytest.raises(ValidationError):
        SuiteConfig(abstention_threshold=1.5)
    with pytest.raises(ValidationError):
        SuiteConfig(failure_gallery_k=-1)

    (tmp_path / "cls_a").mkdir()
    with pytest.raises(ValueError, match="No images found"):
        load_image_folder(tmp_path)


def test_callable_adapters_reject_nan_and_inf() -> None:
    clf_nan = CallableClassifierAdapter(lambda _i: [float("nan"), 1.0])
    with pytest.raises(ValueError, match="non-finite"):
        clf_nan.predict([ClassificationInput("a.png", _rgb(), 0)])

    clf_inf = CallableClassifierAdapter(
        lambda _i: {"probs": [float("inf"), 0.5]}, is_logits=False
    )
    with pytest.raises(ValueError, match="non-finite"):
        clf_inf.predict([ClassificationInput("a.png", _rgb(), 0)])

    det_nan = CallableDetectorAdapter(
        lambda _i: {
            "boxes": np.array([[0.0, 0.0, float("nan"), 10.0]]),
            "scores": np.array([0.9]),
            "labels": np.array([1]),
        }
    )
    with pytest.raises(ValueError, match="non-finite"):
        det_nan.predict([DetectionInput("b.png", _rgb())])

    seg_nan = CallableSegmentationAdapter(
        lambda _i: np.full((2, 8, 8), float("nan"), dtype=np.float32)
    )
    with pytest.raises(ValueError, match="non-finite"):
        seg_nan.predict([SegmentationInput("c.png", _rgb((8, 8)))])


def test_hf_adapter_processor_none_and_string_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = nn.Linear(4, 2)
    fake_proc = SimpleNamespace(name="proc")
    fake_transformers = SimpleNamespace(
        AutoModelForImageClassification=SimpleNamespace(
            from_pretrained=lambda _mid: fake_model
        ),
        AutoModelForObjectDetection=SimpleNamespace(
            from_pretrained=lambda _mid: fake_model
        ),
        AutoModelForSemanticSegmentation=SimpleNamespace(
            from_pretrained=lambda _mid: fake_model
        ),
        AutoImageProcessor=SimpleNamespace(from_pretrained=lambda _mid: fake_proc),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    with pytest.raises(ValueError, match="processor is required"):
        HuggingFaceClassifierAdapter(nn.Identity(), processor=None)
    with pytest.raises(ValueError, match="processor is required"):
        HuggingFaceDetectorAdapter(nn.Identity(), processor=None)
    with pytest.raises(ValueError, match="processor is required"):
        HuggingFaceSegmentationAdapter(nn.Identity(), processor=None)

    clf_ad = HuggingFaceClassifierAdapter("org/fake-vit")
    assert clf_ad.model is fake_model and clf_ad.processor is fake_proc
    det_ad = HuggingFaceDetectorAdapter("org/fake-detr")
    assert det_ad.model is fake_model and det_ad.processor is fake_proc
    seg_ad = HuggingFaceSegmentationAdapter("org/fake-segformer")
    assert seg_ad.model is fake_model and seg_ad.processor is fake_proc

    # When transformers is blocked, string model must fail with ImportError.
    real_import = builtins.__import__

    def _block_hf(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "transformers" or name.startswith("transformers."):
            raise ImportError("blocked transformers")
        return real_import(name, *args, **kwargs)

    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setattr(builtins, "__import__", _block_hf)
    with pytest.raises(ImportError, match="hf"):
        HuggingFaceClassifierAdapter("org/fake-vit")


def test_torchvision_segmentation_binary_wrapper_name() -> None:
    class _FakeLRASPP(nn.Module):
        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            b, _, h, w = x.shape
            return {"out": torch.zeros((b, 21, h, w))}

    adapter = TorchvisionSegmentationAdapter(
        _FakeLRASPP(), max_side=32, foreground_class_id=15
    )
    assert type(adapter.model).__name__ == "_FakeLRASPPBinary"


def test_plugin_signature_handling_and_builtins_preserve_plugins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snap = dict(_COMPONENTS)
    try:
        _COMPONENTS.clear()

        def _builder_with_required_arg(model: Any) -> CallableClassifierAdapter:
            return CallableClassifierAdapter(model)

        ep_direct = SimpleNamespace(
            name="direct_callable_adapter",
            load=lambda: _builder_with_required_arg,
        )
        ep_override = SimpleNamespace(
            name="torch_classifier",
            load=lambda: {
                "name": "torch_classifier",
                "builder": _builder_with_required_arg,
                "task": "classification",
                "description": "Plugin override",
            },
        )

        class _EPs:
            def select(self, group: str) -> list[Any]:
                if group == "vision_trust.adapters":
                    return [ep_direct, ep_override]
                return []

        monkeypatch.setattr(
            "vision_trust.registry.importlib_metadata.entry_points",
            lambda: _EPs(),
        )
        found = discover_plugins(
            groups=["vision_trust.adapters"], on_conflict="replace"
        )
        assert len(found) == 2

        direct_comp = get_component(
            "adapter", TaskType.CLASSIFICATION, "direct_callable_adapter"
        )
        assert direct_comp.builder is _builder_with_required_arg

        # Idempotent register_builtins() must not overwrite plugin:* entries.
        register_builtins()
        overridden = get_component(
            "adapter", TaskType.CLASSIFICATION, "torch_classifier"
        )
        assert overridden.source == "plugin:torch_classifier"
        assert overridden.builder is _builder_with_required_arg
    finally:
        _COMPONENTS.clear()
        _COMPONENTS.update(snap)


def test_model_loader_rejects_missing_builder_for_det_seg_and_cli_adapter_resolution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    det_cfg = EvaluationConfig(task=TaskType.DETECTION)
    with pytest.raises(ConfigError, match="model.builder is required"):
        load_model_from_config(det_cfg)

    seg_cfg = EvaluationConfig(task=TaskType.SEGMENTATION)
    with pytest.raises(ConfigError, match="model.builder is required"):
        load_model_from_config(seg_cfg)

    # Classification without builder still loads default resnet18.
    cls_cfg = EvaluationConfig(task=TaskType.CLASSIFICATION)
    assert isinstance(load_model_from_config(cls_cfg), nn.Module)

    # CLI rejects unknown adapter name cleanly with non-zero exit code.
    bad_cfg_path = tmp_path / "bad_adapter.yaml"
    bad_cfg = EvaluationConfig(task=TaskType.CLASSIFICATION)
    bad_cfg.model.adapter = "nonexistent_adapter_xyz"
    bad_cfg_path.write_text(
        yaml.safe_dump(bad_cfg.model_dump(mode="json")), encoding="utf-8"
    )
    rc = main(["evaluate", "--config", str(bad_cfg_path)])
    assert rc == 1
    assert "nonexistent_adapter_xyz" in capsys.readouterr().err

    # CLI resolves non-default builtin adapter (callable_classifier) end-to-end.
    data_dir = tmp_path / "cls_data"
    for cls_name in ("a", "b"):
        (data_dir / cls_name).mkdir(parents=True)
        for idx in range(3):
            _rgb((16, 16)).save(data_dir / cls_name / f"{idx}.png")

    helper_mod = tmp_path / "cli_helper_mod.py"
    helper_mod.write_text(
        "def make_fn(num_classes=2):\n    return lambda _img: [1.5, 0.2]\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(tmp_path))
    try:
        good_cfg_path = tmp_path / "callable_cli.yaml"
        good_cfg = EvaluationConfig(
            task=TaskType.CLASSIFICATION,
            suite=SuiteConfig(**SUITE_PRESETS["ci_smoke"]["classification"]),
            dataset=DatasetConfig(
                kind="image_folder", root=str(data_dir), batch_size=2
            ),
            runtime=RuntimeConfig(
                output_dir=str(tmp_path / "cli_runs"),
                device="cpu",
                bootstrap_resamples=5,
            ),
        )
        good_cfg.model.adapter = "callable_classifier"
        good_cfg.model.builder = "cli_helper_mod:make_fn"
        good_cfg.suite.attribution = []
        good_cfg_path.write_text(
            yaml.safe_dump(good_cfg.model_dump(mode="json")), encoding="utf-8"
        )
        rc_ok = main(["evaluate", "--config", str(good_cfg_path)])
        assert rc_ok == 0
    finally:
        sys.path.remove(str(tmp_path))
