"""Tests for the vision-trust core modules."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from vision_trust.config import EvaluationConfig
from vision_trust.core.schema_version import SCHEMA_VERSION
from vision_trust.core.seeds import set_seed
from vision_trust.core.types import TaskType
from vision_trust.registry import (
    get_component,
    list_components,
    register_component,
)
from vision_trust.storage import RunManifest, create_run_manifest


def test_evaluation_config_defaults() -> None:
    config = EvaluationConfig()

    assert config.schema_version == SCHEMA_VERSION
    assert config.task is TaskType.CLASSIFICATION
    assert config.runtime.seed == 42
    assert config.suite.attribution == []


def test_evaluation_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        EvaluationConfig.model_validate({"unknown_field": 1})


def test_run_manifest_creates_versioned_run() -> None:
    manifest = create_run_manifest(config_hash_value="abc123", seed=7, device="cpu")

    assert isinstance(manifest, RunManifest)
    assert manifest.schema_version == SCHEMA_VERSION
    assert manifest.config_hash == "abc123"
    assert manifest.seed == 7
    assert manifest.device == "cpu"
    assert manifest.task is TaskType.CLASSIFICATION


def test_registry_get_and_list() -> None:
    register_component(
        "adapter", TaskType.CLASSIFICATION, lambda: object(), name="test_adapter"
    )

    component = get_component("adapter", TaskType.CLASSIFICATION, name="test_adapter")
    assert component.kind == "adapter"
    assert component.name == "test_adapter"
    assert component.task is TaskType.CLASSIFICATION
    assert component in list_components("adapter")


def test_set_seed_does_not_raise() -> None:
    set_seed(42)
