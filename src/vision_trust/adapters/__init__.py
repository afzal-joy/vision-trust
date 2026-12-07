"""Model adapters for vision-trust.

Torch adapters are imported lazily so the base package works without torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vision_trust.adapters.base import (
    ClassifierAdapter,
    DetectorAdapter,
    SegmentationAdapter,
)

if TYPE_CHECKING:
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
    from vision_trust.adapters.onnx_adapter import (
        ONNXClassifierAdapter,
        ONNXDetectorAdapter,
        ONNXSegmentationAdapter,
    )
    from vision_trust.adapters.timm_adapter import TimmClassifierAdapter
    from vision_trust.adapters.torch_classifier import TorchClassifierAdapter
    from vision_trust.adapters.torch_detector import TorchDetectorAdapter
    from vision_trust.adapters.torch_segmentation import TorchSegmentationAdapter
    from vision_trust.adapters.torchvision_adapters import (
        TorchvisionClassifierAdapter,
        TorchvisionDetectorAdapter,
        TorchvisionSegmentationAdapter,
    )
    from vision_trust.adapters.ultralytics_adapter import UltralyticsDetectorAdapter

__all__ = [
    "CallableClassifierAdapter",
    "CallableDetectorAdapter",
    "CallableSegmentationAdapter",
    "ClassifierAdapter",
    "DetectorAdapter",
    "HuggingFaceClassifierAdapter",
    "HuggingFaceDetectorAdapter",
    "HuggingFaceSegmentationAdapter",
    "ONNXClassifierAdapter",
    "ONNXDetectorAdapter",
    "ONNXSegmentationAdapter",
    "SegmentationAdapter",
    "TimmClassifierAdapter",
    "TorchClassifierAdapter",
    "TorchDetectorAdapter",
    "TorchSegmentationAdapter",
    "TorchvisionClassifierAdapter",
    "TorchvisionDetectorAdapter",
    "TorchvisionSegmentationAdapter",
    "UltralyticsDetectorAdapter",
]

_LAZY = {
    "CallableClassifierAdapter": "callable_adapter",
    "CallableDetectorAdapter": "callable_adapter",
    "CallableSegmentationAdapter": "callable_adapter",
    "HuggingFaceClassifierAdapter": "hf_adapter",
    "HuggingFaceDetectorAdapter": "hf_adapter",
    "HuggingFaceSegmentationAdapter": "hf_adapter",
    "ONNXClassifierAdapter": "onnx_adapter",
    "ONNXDetectorAdapter": "onnx_adapter",
    "ONNXSegmentationAdapter": "onnx_adapter",
    "TimmClassifierAdapter": "timm_adapter",
    "TorchClassifierAdapter": "torch_classifier",
    "TorchDetectorAdapter": "torch_detector",
    "TorchSegmentationAdapter": "torch_segmentation",
    "TorchvisionClassifierAdapter": "torchvision_adapters",
    "TorchvisionDetectorAdapter": "torchvision_adapters",
    "TorchvisionSegmentationAdapter": "torchvision_adapters",
    "UltralyticsDetectorAdapter": "ultralytics_adapter",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = __import__(f"vision_trust.adapters.{module_name}", fromlist=[name])
    return getattr(module, name)
