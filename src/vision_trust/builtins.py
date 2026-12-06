"""Built-in component registration with costs and references."""

from __future__ import annotations

from typing import Any

from vision_trust.core.types import TaskType
from vision_trust.registry import list_components, register_component


def _lazy_builder(module_path: str, symbol: str) -> Any:
    """Return a lazy factory that imports torch-dependent classes only when called."""

    def _build(*args: Any, **kwargs: Any) -> Any:
        import importlib

        module = importlib.import_module(module_path)
        target = getattr(module, symbol)
        return target(*args, **kwargs)

    _build.__name__ = symbol
    return _build


def register_builtins() -> None:
    """Register all built-in adapters and methods.

    Uses lazy factories for torch-dependent components so `register_builtins()`
    and `vision-trust components list` work cleanly on a base-only install
    without PyTorch installed.
    """
    entries: list[tuple[str, str, TaskType, Any, str, str, bool]] = [
        # kind, name, task, builder, cost, reference, experimental
        (
            "adapter",
            "torch_classifier",
            TaskType.CLASSIFICATION,
            _lazy_builder(
                "vision_trust.adapters.torch_classifier", "TorchClassifierAdapter"
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "torch_detector",
            TaskType.DETECTION,
            _lazy_builder(
                "vision_trust.adapters.torch_detector", "TorchDetectorAdapter"
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "torch_segmentation",
            TaskType.SEGMENTATION,
            _lazy_builder(
                "vision_trust.adapters.torch_segmentation", "TorchSegmentationAdapter"
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "callable_classifier",
            TaskType.CLASSIFICATION,
            _lazy_builder(
                "vision_trust.adapters.callable_adapter", "CallableClassifierAdapter"
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "callable_detector",
            TaskType.DETECTION,
            _lazy_builder(
                "vision_trust.adapters.callable_adapter", "CallableDetectorAdapter"
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "callable_segmentation",
            TaskType.SEGMENTATION,
            _lazy_builder(
                "vision_trust.adapters.callable_adapter",
                "CallableSegmentationAdapter",
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "torchvision_classifier",
            TaskType.CLASSIFICATION,
            _lazy_builder(
                "vision_trust.adapters.torchvision_adapters",
                "TorchvisionClassifierAdapter",
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "torchvision_detector",
            TaskType.DETECTION,
            _lazy_builder(
                "vision_trust.adapters.torchvision_adapters",
                "TorchvisionDetectorAdapter",
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "torchvision_segmentation",
            TaskType.SEGMENTATION,
            _lazy_builder(
                "vision_trust.adapters.torchvision_adapters",
                "TorchvisionSegmentationAdapter",
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "timm_classifier",
            TaskType.CLASSIFICATION,
            _lazy_builder(
                "vision_trust.adapters.timm_adapter", "TimmClassifierAdapter"
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "hf_classifier",
            TaskType.CLASSIFICATION,
            _lazy_builder(
                "vision_trust.adapters.hf_adapter", "HuggingFaceClassifierAdapter"
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "hf_detector",
            TaskType.DETECTION,
            _lazy_builder(
                "vision_trust.adapters.hf_adapter", "HuggingFaceDetectorAdapter"
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "hf_segmentation",
            TaskType.SEGMENTATION,
            _lazy_builder(
                "vision_trust.adapters.hf_adapter", "HuggingFaceSegmentationAdapter"
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "ultralytics_detector",
            TaskType.DETECTION,
            _lazy_builder(
                "vision_trust.adapters.ultralytics_adapter",
                "UltralyticsDetectorAdapter",
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "onnx_classifier",
            TaskType.CLASSIFICATION,
            _lazy_builder(
                "vision_trust.adapters.onnx_adapter", "ONNXClassifierAdapter"
            ),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "onnx_detector",
            TaskType.DETECTION,
            _lazy_builder("vision_trust.adapters.onnx_adapter", "ONNXDetectorAdapter"),
            "cheap",
            "",
            False,
        ),
        (
            "adapter",
            "onnx_segmentation",
            TaskType.SEGMENTATION,
            _lazy_builder(
                "vision_trust.adapters.onnx_adapter", "ONNXSegmentationAdapter"
            ),
            "cheap",
            "",
            False,
        ),
        (
            "attribution",
            "saliency",
            TaskType.CLASSIFICATION,
            _lazy_builder("vision_trust.methods.attribution", "SaliencyAttribution"),
            "cheap",
            "Simonyan et al., Deep Inside Convolutional Networks (2014)",
            False,
        ),
        (
            "attribution",
            "integrated_gradients",
            TaskType.CLASSIFICATION,
            _lazy_builder(
                "vision_trust.methods.attribution", "IntegratedGradientsAttribution"
            ),
            "moderate",
            "Sundararajan et al., Axiomatic Attribution for Deep Networks (2017)",
            False,
        ),
        (
            "attribution",
            "grad_cam",
            TaskType.CLASSIFICATION,
            _lazy_builder("vision_trust.methods.attribution", "GradCAMAttribution"),
            "cheap",
            "Selvaraju et al., Grad-CAM (2017)",
            False,
        ),
        (
            "attribution",
            "grad_cam_pp",
            TaskType.CLASSIFICATION,
            _lazy_builder(
                "vision_trust.methods.attribution", "GradCAMPlusPlusAttribution"
            ),
            "moderate",
            "Chattopadhyay et al., Grad-CAM++ (2018)",
            False,
        ),
        (
            "attribution",
            "guided_backprop",
            TaskType.CLASSIFICATION,
            _lazy_builder(
                "vision_trust.methods.attribution", "GuidedBackpropAttribution"
            ),
            "cheap",
            "Springenberg et al., Striving for Simplicity (2015)",
            False,
        ),
        (
            "attribution",
            "occlusion",
            TaskType.CLASSIFICATION,
            _lazy_builder("vision_trust.methods.attribution", "OcclusionAttribution"),
            "expensive",
            "Zeiler & Fergus, Visualizing and Understanding CNNs (2014)",
            False,
        ),
        (
            "attribution",
            "score_cam",
            TaskType.CLASSIFICATION,
            _lazy_builder("vision_trust.methods.attribution", "ScoreCAMAttribution"),
            "expensive",
            "Wang et al., Score-CAM (2020)",
            False,
        ),
        (
            "attribution",
            "token_grad_cam",
            TaskType.CLASSIFICATION,
            _lazy_builder(
                "vision_trust.methods.transformer_attribution",
                "TokenGradCAMAttribution",
            ),
            "cheap",
            "ViT/Swin token-grid Grad-CAM",
            False,
        ),
        (
            "attribution",
            "attention_rollout",
            TaskType.CLASSIFICATION,
            _lazy_builder(
                "vision_trust.methods.transformer_attribution",
                "AttentionRolloutAttribution",
            ),
            "cheap",
            "Abnar & Zuidema, Attention Rollout (ACL 2020)",
            False,
        ),
        (
            "attribution",
            "batched_occlusion",
            TaskType.CLASSIFICATION,
            _lazy_builder(
                "vision_trust.methods.transformer_attribution",
                "BatchedOcclusionAttribution",
            ),
            "moderate",
            "Batched occlusion sensitivity (Zeiler & Fergus)",
            False,
        ),
        (
            "calibration",
            "temperature_scaling",
            TaskType.CLASSIFICATION,
            _lazy_builder("vision_trust.methods.calibration", "TemperatureScaler"),
            "cheap",
            "Guo et al., On Calibration of Modern Neural Networks (2017)",
            False,
        ),
        (
            "calibration",
            "isotonic",
            TaskType.CLASSIFICATION,
            _lazy_builder("vision_trust.methods.calibration", "IsotonicCalibrator"),
            "cheap",
            "Zadrozny & Elkan, Transforming Classifier Scores (2002)",
            False,
        ),
        (
            "calibration",
            "conformal",
            TaskType.CLASSIFICATION,
            _lazy_builder("vision_trust.methods.conformal", "SplitConformalClassifier"),
            "cheap",
            "Angelopoulos & Bates, Conformal Prediction (2021)",
            False,
        ),
        (
            "ood",
            "mahalanobis",
            TaskType.CLASSIFICATION,
            _lazy_builder("vision_trust.methods.ood", "fit_mahalanobis"),
            "moderate",
            "Lee et al., A Simple Unified Framework for OOD Detection (2018)",
            False,
        ),
        (
            "ood",
            "knn",
            TaskType.CLASSIFICATION,
            _lazy_builder("vision_trust.methods.ood", "KNNDetector"),
            "cheap",
            "Sun et al., OOD Detection with Deep Nearest Neighbors (2022)",
            False,
        ),
        (
            "attribution",
            "box_grad_cam",
            TaskType.DETECTION,
            _lazy_builder("vision_trust.methods.region_attribution", "BoxGradCAM"),
            "moderate",
            "Selvaraju et al., Grad-CAM (2017), adapted per detection",
            False,
        ),
        (
            "attribution",
            "box_occlusion",
            TaskType.DETECTION,
            _lazy_builder(
                "vision_trust.methods.region_attribution", "BoxOcclusionAttribution"
            ),
            "expensive",
            "Zeiler & Fergus, Visualizing and Understanding CNNs (2014)",
            False,
        ),
        (
            "attribution",
            "d_rise",
            TaskType.DETECTION,
            _lazy_builder(
                "vision_trust.methods.transformer_attribution",
                "DRISEBoxAttribution",
            ),
            "expensive",
            "Petsiuk et al., D-RISE (CVPR 2021)",
            False,
        ),
        (
            "attribution",
            "mask_guided_grad_cam",
            TaskType.SEGMENTATION,
            _lazy_builder(
                "vision_trust.methods.region_attribution", "MaskGuidedGradCAM"
            ),
            "moderate",
            "Grad-CAM (2017) x Seg-Grad-CAM (Vinogradova, AAAI 2020)",
            False,
        ),
        (
            "attribution",
            "mask_grad_cam",
            TaskType.SEGMENTATION,
            _lazy_builder("vision_trust.methods.region_attribution", "MaskGradCAM"),
            "moderate",
            "Selvaraju et al., Grad-CAM (2017), adapted per class region",
            False,
        ),
        (
            "attribution",
            "mask_occlusion",
            TaskType.SEGMENTATION,
            _lazy_builder(
                "vision_trust.methods.region_attribution", "MaskOcclusionAttribution"
            ),
            "expensive",
            "Zeiler & Fergus, Visualizing and Understanding CNNs (2014)",
            False,
        ),
    ]

    existing_plugins = {
        (c.kind, c.name, c.task)
        for c in list_components()
        if c.source.startswith("plugin:")
    }
    for kind, name, task, builder, cost, reference, experimental in entries:
        if (kind, name, task) in existing_plugins:
            continue
        register_component(
            kind,
            task,
            builder,
            name=name,
            source="builtin",
            cost=cost,
            reference=reference,
            experimental=experimental,
        )
