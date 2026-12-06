"""Task capability declarations and support matrix for vision-trust.

Every metric or method declares which tasks it can serve. Requesting a capability
for an unsupported task must raise `UnsupportedForTask` rather than returning a
plausible-looking number.
"""

from __future__ import annotations

from vision_trust.core.errors import UnsupportedForTask
from vision_trust.core.types import TaskType

CAPABILITY_SUPPORT: dict[str, dict[TaskType, str]] = {
    # accuracy-style
    "accuracy": {TaskType.CLASSIFICATION: "supported"},
    "map": {
        TaskType.DETECTION: "supported",
    },
    "miou": {
        TaskType.SEGMENTATION: "supported",
    },
    # calibration
    "ece": {
        TaskType.CLASSIFICATION: "supported",
        TaskType.DETECTION: "per-score only",
        TaskType.SEGMENTATION: "per-pixel confidence only",
    },
    "temperature_scaling": {
        TaskType.CLASSIFICATION: "supported",
        TaskType.DETECTION: "logits only",
        TaskType.SEGMENTATION: "logits only",
    },
    # ood
    "msp": {
        TaskType.CLASSIFICATION: "supported",
        TaskType.DETECTION: "max box score",
        TaskType.SEGMENTATION: "pixel max softmax",
    },
    "energy": {
        TaskType.CLASSIFICATION: "supported",
        TaskType.DETECTION: "logits only",
        TaskType.SEGMENTATION: "logits only",
    },
    "entropy": {
        TaskType.SEGMENTATION: "pixel softmax entropy",
    },
    "mahalanobis": {TaskType.CLASSIFICATION: "supported"},
    # abstention
    "abstention": {
        TaskType.CLASSIFICATION: "supported",
        TaskType.DETECTION: "box score threshold",
        TaskType.SEGMENTATION: "pixel confidence threshold",
    },
    # detection
    "detection": {TaskType.DETECTION: "supported"},
    "segmentation": {TaskType.SEGMENTATION: "supported"},
    # robustness
    "corruption": {
        TaskType.CLASSIFICATION: "supported",
        TaskType.DETECTION: "supported",
        TaskType.SEGMENTATION: "supported",
    },
    # attribution
    "saliency": {TaskType.CLASSIFICATION: "supported"},
    "guided_backprop": {TaskType.CLASSIFICATION: "supported"},
    "integrated_gradients": {TaskType.CLASSIFICATION: "supported"},
    "grad_cam": {TaskType.CLASSIFICATION: "supported"},
    "grad_cam_pp": {TaskType.CLASSIFICATION: "supported"},
    "score_cam": {TaskType.CLASSIFICATION: "supported"},
    "occlusion": {TaskType.CLASSIFICATION: "supported"},
    "token_grad_cam": {TaskType.CLASSIFICATION: "supported"},
    "attention_rollout": {TaskType.CLASSIFICATION: "supported"},
    "batched_occlusion": {TaskType.CLASSIFICATION: "supported"},
    "box_attribution": {TaskType.DETECTION: "supported"},
    "box_grad_cam": {TaskType.DETECTION: "supported"},
    "box_occlusion": {TaskType.DETECTION: "supported"},
    "d_rise": {TaskType.DETECTION: "supported"},
    "mask_attribution": {TaskType.SEGMENTATION: "supported"},
    "mask_grad_cam": {TaskType.SEGMENTATION: "supported"},
    "mask_guided_grad_cam": {TaskType.SEGMENTATION: "supported"},
    "mask_occlusion": {TaskType.SEGMENTATION: "supported"},
    # calibration additions
    "isotonic": {TaskType.CLASSIFICATION: "supported"},
    "conformal": {TaskType.CLASSIFICATION: "supported"},
    "adaptive_ece": {TaskType.CLASSIFICATION: "supported"},
    "classwise_ece": {TaskType.CLASSIFICATION: "supported"},
    "ace": {TaskType.CLASSIFICATION: "supported"},
    # ood additions
    "max_logit": {
        TaskType.CLASSIFICATION: "supported",
        TaskType.DETECTION: "logits only",
        TaskType.SEGMENTATION: "logits only",
    },
    "knn": {TaskType.CLASSIFICATION: "supported"},
    "odin": {TaskType.CLASSIFICATION: "supported"},
    "feature_norm": {TaskType.CLASSIFICATION: "supported"},
    # robustness families
    "geometric": {
        TaskType.CLASSIFICATION: "supported",
        TaskType.DETECTION: "supported",
        TaskType.SEGMENTATION: "supported",
    },
    "adversarial": {TaskType.CLASSIFICATION: "opt-in defensive"},
}


def supports(capability: str, task: TaskType) -> bool:
    """Return True if the capability supports the given task."""
    return task in CAPABILITY_SUPPORT.get(capability, {})


def require_support(capability: str, task: TaskType) -> None:
    """Raise UnsupportedForTask if the capability does not support the task."""
    if not supports(capability, task):
        raise UnsupportedForTask(capability, task)
