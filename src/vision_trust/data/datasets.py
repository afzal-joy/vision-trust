"""Torch dataset and dataloader helpers for classification."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from torch.utils.data import DataLoader, Dataset

from vision_trust.core.types import ClassificationInput


def build_label_map(class_names: Sequence[str]) -> dict[str, int]:
    """Create a stable class-name to integer-label mapping."""
    return {name: idx for idx, name in enumerate(class_names)}


class TorchClassificationDataset(Dataset[tuple[Any, int]]):
    """Minimal torch Dataset over ClassificationInput samples."""

    def __init__(
        self,
        samples: Sequence[ClassificationInput],
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        item = self.samples[index]
        image = item.image
        if self.transform is not None:
            image = self.transform(image)
        return image, int(item.target) if item.target is not None else -1


def make_classification_loader(
    dataset: Dataset[tuple[Any, int]],
    *,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader[tuple[Any, int]]:
    """Create a DataLoader for a classification dataset."""
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if num_workers < 0:
        raise ValueError("num_workers must be >= 0")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )
