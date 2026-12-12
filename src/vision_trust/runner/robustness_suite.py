"""Task-aware robustness evaluation shared by all task runners."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from typing import Any

from vision_trust.methods.robustness import CORRUPTIONS, apply_corruption


def sample_corruption_seed(
    base_seed: int, corruption: str, severity: int, sample_id: str | int
) -> int:
    """Derive a deterministic per-sample seed so every image gets distinct noise."""
    payload = f"{base_seed}:{corruption}:{severity}:{sample_id}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little")


def corrupt_images(
    images: Sequence[Any],
    corruption: str,
    severity: int,
    seed: int,
    sample_ids: Sequence[str] | None = None,
) -> list[Any]:
    """Apply one corruption to every image at one severity."""
    if corruption not in CORRUPTIONS:
        raise KeyError(f"Unknown corruption: {corruption}")
    return [
        apply_corruption(
            image,
            corruption,
            severity,
            seed=sample_corruption_seed(
                seed,
                corruption,
                severity,
                sample_ids[idx] if sample_ids is not None else idx,
            ),
        )
        for idx, image in enumerate(images)
    ]


def severity_sweep(
    evaluate_at_severity: Callable[[str, int], float],
    corruptions: Sequence[str],
    severities: Sequence[int] = (1, 2, 3, 4, 5),
) -> dict[str, dict[int, float]]:
    """Run a metric function across corruptions and severities.

    Args:
        evaluate_at_severity: called as `(corruption, severity)` and returns a
            scalar metric (e.g. accuracy, mAP, mIoU).
        corruptions: corruption names to sweep.

    Returns:
        `{corruption: {severity: metric}}`.
    """
    results: dict[str, dict[int, float]] = {}
    for corruption in corruptions:
        if corruption not in CORRUPTIONS:
            continue
        results[corruption] = {}
        for severity in severities:
            results[corruption][int(severity)] = float(
                evaluate_at_severity(corruption, int(severity))
            )
    return results


def aggregate_corruption_metrics(
    clean_metric: float,
    per_corruption: dict[str, dict[int, float]],
) -> dict[str, float]:
    """Aggregate a corruption sweep into mean and relative-drop metrics."""
    values = [
        value for severities in per_corruption.values() for value in severities.values()
    ]
    mean = float(sum(values) / len(values)) if values else 0.0
    abs_drop = float(clean_metric) - mean
    rel_drop = float(abs_drop / clean_metric) if clean_metric > 0 else 0.0
    return {
        "clean_metric": float(clean_metric),
        "mean_corrupted_metric": mean,
        "absolute_drop": abs_drop,
        "relative_drop": abs_drop,
        "relative_drop_ratio": rel_drop,
    }
