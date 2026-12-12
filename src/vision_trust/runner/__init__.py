"""Evaluation runners for vision-trust.

Task evaluators are imported lazily so the base package works without torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vision_trust.runner.evaluator import TrustEvaluator

if TYPE_CHECKING:
    from vision_trust.runner.detection import DetectionEvaluator
    from vision_trust.runner.segmentation import SegmentationEvaluator

__all__ = ["DetectionEvaluator", "SegmentationEvaluator", "TrustEvaluator"]

_LAZY = {
    "DetectionEvaluator": "detection",
    "SegmentationEvaluator": "segmentation",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = __import__(f"vision_trust.runner.{module_name}", fromlist=[name])
    return getattr(module, name)
