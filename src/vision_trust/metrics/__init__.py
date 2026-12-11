"""Metrics for vision-trust."""

from vision_trust.metrics.drift import (
    DriftReport,
    compute_confidence_drift,
    compute_embedding_drift,
    compute_prediction_drift,
    compute_run_drift,
    compute_slice_drift,
)
from vision_trust.metrics.instance_segmentation import (
    InstanceSegmentationMetrics,
    compute_instance_mask_boundary_metrics,
    compute_instance_segmentation_metrics,
    compute_mask_calibration,
    mask_iou,
)
from vision_trust.metrics.slices import (
    compute_classification_slices,
    compute_detection_slices,
    compute_segmentation_slices,
)
from vision_trust.metrics.uncertainty import (
    MetricEstimate,
    SignificanceResult,
    bootstrap_estimate,
    mcnemar_test,
    minimum_detectable_difference,
    paired_bootstrap_test,
    proportion_estimate,
    samples_needed,
    wilson_interval,
)

__all__ = [
    "DriftReport",
    "InstanceSegmentationMetrics",
    "MetricEstimate",
    "SignificanceResult",
    "bootstrap_estimate",
    "compute_classification_slices",
    "compute_confidence_drift",
    "compute_detection_slices",
    "compute_embedding_drift",
    "compute_instance_mask_boundary_metrics",
    "compute_instance_segmentation_metrics",
    "compute_mask_calibration",
    "compute_prediction_drift",
    "compute_run_drift",
    "compute_segmentation_slices",
    "compute_slice_drift",
    "mask_iou",
    "mcnemar_test",
    "minimum_detectable_difference",
    "paired_bootstrap_test",
    "proportion_estimate",
    "samples_needed",
    "wilson_interval",
]
