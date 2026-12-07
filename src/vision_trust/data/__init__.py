"""Dataset helpers for vision-trust.

Torch-specific helpers are imported lazily so the base package works without torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vision_trust.data.image_folder import load_image_folder

if TYPE_CHECKING:
    from vision_trust.data.datasets import (
        TorchClassificationDataset,
        build_label_map,
        make_classification_loader,
    )

__all__ = [
    "TorchClassificationDataset",
    "build_label_map",
    "load_image_folder",
    "make_classification_loader",
]


def __getattr__(name: str) -> Any:
    if name in {
        "TorchClassificationDataset",
        "build_label_map",
        "make_classification_loader",
    }:
        from vision_trust.data import datasets

        return getattr(datasets, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
