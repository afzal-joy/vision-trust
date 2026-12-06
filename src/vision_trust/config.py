"""Pydantic configuration models for vision-trust evaluations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from vision_trust.core.schema_version import SCHEMA_VERSION
from vision_trust.core.types import TaskType


class RuntimeConfig(BaseModel):
    """Runtime execution settings for a trust evaluation."""

    seed: int = 42
    device: str = "auto"
    num_workers: int = 0
    output_dir: str = "runs"
    save_artifacts: Literal["none", "summary", "standard", "full"] = "standard"
    save_predictions: bool = True
    max_samples_per_method: int | None = None
    bootstrap_resamples: int = Field(default=200, ge=1)
    ci_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    budget: Literal["cheap", "moderate", "expensive"] = "expensive"

    model_config = ConfigDict(extra="forbid")


class SuiteConfig(BaseModel):
    """Method selection for a trust evaluation suite."""

    attribution: list[str] = Field(default_factory=list)
    calibration: list[str] = Field(default_factory=list)
    ood: list[str] = Field(default_factory=list)
    robustness: list[str] = Field(default_factory=list)
    geometric: list[str] = Field(default_factory=list)
    abstention: bool = False
    abstention_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    slice_keys: list[str] = Field(default_factory=list)
    failure_gallery_k: int = Field(default=8, ge=0)

    model_config = ConfigDict(extra="forbid")


class ModelConfig(BaseModel):
    """Model adapter and checkpoint metadata."""

    adapter: str = "torch_classifier"
    builder: str | None = None
    checkpoint: str | None = None
    class_names: list[str] | None = None
    num_classes: int | None = None
    target_layer: str | None = None
    embedding_hook: str | None = None

    model_config = ConfigDict(extra="forbid")


class DatasetConfig(BaseModel):
    """Dataset source metadata."""

    kind: str = "image_folder"
    root: str = "data"
    batch_size: int = Field(default=32, ge=1)
    resize: int | None = None
    normalize: Literal["none", "imagenet", "cifar10"] | None = None

    model_config = ConfigDict(extra="forbid")


class CalibrationConfig(BaseModel):
    """Calibration evaluation settings."""

    fit_split: float = Field(default=0.5, gt=0.0, lt=1.0)
    n_bins: int = Field(default=15, ge=1)

    model_config = ConfigDict(extra="forbid")


class EvaluationConfig(BaseModel):
    """Top-level evaluation configuration."""

    schema_version: int = SCHEMA_VERSION
    task: TaskType = TaskType.CLASSIFICATION
    model: ModelConfig = Field(default_factory=ModelConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    ood_dataset: DatasetConfig | None = None
    suite: SuiteConfig = Field(default_factory=SuiteConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    model_config = ConfigDict(extra="forbid")
