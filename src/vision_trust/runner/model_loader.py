"""Model loading helpers for CLI/config-driven evaluation."""

from __future__ import annotations

import importlib
from typing import Any

from vision_trust.config import EvaluationConfig
from vision_trust.core.errors import ConfigError
from vision_trust.core.types import TaskType


def load_model_from_config(config: EvaluationConfig) -> Any:
    """Load a model for evaluation.

    Priority:
    1. `model.builder`: import path `pkg.mod:function` or `pkg.mod:Class`.
    2. Fallback: tiny torchvision resnet18 for classification smoke/default usage.
       Detection and segmentation require an explicit `model.builder`.
    """
    if config.model.builder:
        return _load_builder(config.model.builder, config)
    if config.task in (TaskType.DETECTION, TaskType.SEGMENTATION):
        raise ConfigError(
            f"model.builder is required for task={config.task.value!r} "
            "(no default model is available for detection/segmentation)"
        )
    return _default_torchvision_model(config)


def _load_builder(path: str, config: EvaluationConfig) -> Any:
    if ":" not in path:
        raise ValueError(
            "model.builder must be in 'module:function' or 'module:Class' format"
        )
    module_name, attr = path.split(":", 1)
    module = importlib.import_module(module_name)
    obj = getattr(module, attr)

    n_classes = _num_classes(config)
    if isinstance(obj, type):
        try:
            model = obj(num_classes=n_classes)
        except TypeError:
            model = obj()
    elif callable(obj):
        try:
            model = obj(config=config, num_classes=n_classes)
        except TypeError:
            try:
                model = obj(num_classes=n_classes)
            except TypeError:
                model = obj()
    else:
        raise TypeError(f"Builder {path!r} is not callable/class")

    if config.model.checkpoint:
        _load_checkpoint(model, config.model.checkpoint)
    return model


def _num_classes(config: EvaluationConfig) -> int:
    if config.model.num_classes is not None:
        return config.model.num_classes
    if config.model.class_names:
        return len(config.model.class_names)
    return 2


def _load_checkpoint(model: Any, checkpoint: str) -> None:
    import torch

    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            f"Could not safely load checkpoint with weights_only=True: {checkpoint}"
        ) from exc
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict):
        try:
            model.load_state_dict(state)
            return
        except Exception:
            pass
    if hasattr(model, "load_state_dict"):
        model.load_state_dict(state)
        return
    raise ValueError(f"Unsupported checkpoint format: {checkpoint}")


def _default_torchvision_model(config: EvaluationConfig) -> Any:
    from torch import nn
    from torchvision import models  # type: ignore[import-untyped]

    n_classes = _num_classes(config)
    model = models.resnet18(weights=None)
    in_features = int(model.fc.in_features)
    model.fc = nn.Linear(in_features, n_classes)
    if config.model.checkpoint:
        _load_checkpoint(model, config.model.checkpoint)
    return model
