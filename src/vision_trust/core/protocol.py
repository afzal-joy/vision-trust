"""Evaluation protocol: an explicit declaration of what a run measured.

A report is only valid if it records the protocol used, so that any number can be
traced back to the data and seed that produced it.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class DatasetSplitProtocol:
    """One dataset split participating in an evaluation."""

    root: str
    split: str = "all"
    size: int = 0
    fingerprint: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluationProtocol:
    """Full declaration of the evaluation protocol for a run."""

    id_dataset: DatasetSplitProtocol
    ood_dataset: DatasetSplitProtocol | None = None
    calibration_fit: dict[str, Any] = field(default_factory=dict)
    calibration_eval: dict[str, Any] = field(default_factory=dict)
    seed: int = 42
    repeat: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.ood_dataset is None:
            data["ood_dataset"] = None
        return data

    def is_complete(self) -> bool:
        """A protocol is complete when both calibration splits are declared."""
        if not self.calibration_fit or not self.calibration_eval:
            return False
        if self.id_dataset.fingerprint == "unknown":
            return False
        return True


def file_fingerprint(path: str | Path) -> str:
    """Stable fingerprint for a single file based on size and content hash."""
    path = Path(path)
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hashlib.sha256(
        f"{path.stat().st_size}:".encode() + hasher.digest()
    ).hexdigest()


def dataset_fingerprint(samples: list[Any]) -> str:
    """Fingerprint a dataset from its sample ids in order.

    Uses sample identifiers (relative paths), which are stable across runs and
    do not require re-reading image bytes.
    """
    hasher = hashlib.sha256()
    for sample in samples:
        sample_id = getattr(sample, "sample_id", str(sample))
        hasher.update(str(sample_id).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()
