"""Detection evaluation runner for vision-trust."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vision_trust.adapters.base import DetectorAdapter
from vision_trust.config import EvaluationConfig
from vision_trust.core.capabilities import require_support
from vision_trust.core.cost import within_budget
from vision_trust.core.protocol import (
    DatasetSplitProtocol,
    EvaluationProtocol,
    dataset_fingerprint,
)
from vision_trust.core.seeds import set_seed
from vision_trust.core.types import DetectionInput, DetectionPrediction
from vision_trust.data._image_io import list_image_paths, open_sample_image
from vision_trust.data.coco_detection import load_coco_detection
from vision_trust.methods.geometric import (
    GEOMETRIC_NAMES,
    _apply_geometric_boxes_with_mask,
    apply_geometric,
    apply_geometric_mask,
)
from vision_trust.metrics.detection import box_iou, compute_detection_metrics
from vision_trust.metrics.detection_trust import (
    DetectionScoreCalibrator,
    compute_detection_abstention,
    compute_detection_calibration,
    compute_detection_ood,
)
from vision_trust.metrics.faithfulness import energy_in_region, pointing_game
from vision_trust.metrics.instance_segmentation import (
    compute_instance_mask_boundary_metrics,
    compute_instance_segmentation_metrics,
    compute_mask_calibration,
    match_instance_predictions_to_gt,
)
from vision_trust.metrics.slices import compute_detection_slices
from vision_trust.metrics.uncertainty import bootstrap_estimate
from vision_trust.reporting.artifacts import (
    save_detection_overlay,
    save_detection_predictions,
)
from vision_trust.reporting.plots import (
    save_corruption_plot,
    save_ood_histogram,
    save_per_class_bar,
    save_reliability_diagram,
    save_score_histogram,
)
from vision_trust.reporting.report import TrustReport
from vision_trust.runner.base import RunContext, resolve_device
from vision_trust.runner.classification import run_detection_inference
from vision_trust.runner.robustness_suite import (
    aggregate_corruption_metrics,
    corrupt_images,
)

_BOX_ATTR_COST: dict[str, str] = {
    "box_grad_cam": "moderate",
    "box_occlusion": "expensive",
    "d_rise": "expensive",
}


class DetectionEvaluator:
    """Run a detection trust evaluation and produce a report."""

    def __init__(self, config: EvaluationConfig) -> None:
        self.config = config

    def evaluate(
        self,
        *,
        adapter: DetectorAdapter,
        annotations_path: str | Path | None = None,
        images_dir: str | Path | None = None,
        categories: list[str] | None = None,
        samples: Sequence[DetectionInput] | None = None,
        category_names: dict[int, str] | None = None,
        ood_samples: Sequence[DetectionInput] | None = None,
    ) -> TrustReport:
        if not isinstance(adapter, DetectorAdapter):
            raise TypeError("DetectionEvaluator requires a DetectorAdapter")

        cfg = self.config
        if cfg.task.value != "detection":
            raise ValueError("DetectionEvaluator requires config.task == 'detection'")
        set_seed(cfg.runtime.seed)
        for capability in cfg.suite.calibration + cfg.suite.ood:
            require_support(capability, cfg.task)
        if cfg.suite.robustness:
            require_support("corruption", cfg.task)
        if cfg.suite.geometric:
            require_support("geometric", cfg.task)
        if cfg.suite.attribution:
            require_support("box_attribution", cfg.task)
        if cfg.suite.abstention:
            require_support("abstention", cfg.task)

        if samples is not None:
            loaded_samples = list(samples)
            if not loaded_samples:
                raise ValueError("DetectionEvaluator received empty samples")
            if category_names is None:
                inferred = sorted(
                    {
                        int(lbl)
                        for s in loaded_samples
                        if s.labels is not None
                        for lbl in s.labels
                    }
                )
                category_names = {cid: str(cid) for cid in inferred}
            dataset_label = cfg.dataset.root or "in_memory"
        elif annotations_path is not None and images_dir is not None:
            loaded_samples, category_names = load_coco_detection(
                annotations_path, images_dir, categories=categories, lazy=True
            )
            dataset_label = str(images_dir)
        else:
            raise ValueError(
                "DetectionEvaluator requires either (annotations_path, images_dir) "
                "or samples"
            )

        samples_list = loaded_samples
        if all(s.boxes is None for s in samples_list):
            raise ValueError(
                "DetectionEvaluator requires ground-truth boxes on at least one sample"
            )
        predictions = run_detection_inference(
            adapter, samples_list, batch_size=cfg.dataset.batch_size
        )

        clean = compute_detection_metrics(
            [(p.boxes, p.scores, p.labels) for p in predictions],
            [
                (
                    s.boxes if s.boxes is not None else np.zeros((0, 4)),
                    s.labels if s.labels is not None else np.zeros(0, dtype=int),
                )
                for s in samples_list
            ],
        )

        fingerprint = dataset_fingerprint(samples_list)
        model_obj = getattr(adapter, "model", None)
        device = str(getattr(adapter, "device", resolve_device(cfg.runtime.device)))
        ctx = RunContext.create(
            config=cfg,
            device=device,
            model=model_obj,
            adapter_name=adapter.name,
            dataset_name=dataset_label,
            size=len(samples_list),
            dataset_fingerprint_value=fingerprint,
        )

        detection_section = clean.to_dict()
        detection_section["class_names"] = {
            str(k): v for k, v in category_names.items()
        }
        named_ap = {
            category_names.get(int(cls), str(cls)): ap
            for cls, ap in clean.per_class_ap.items()
        }
        detection_section["per_class_ap_named"] = dict(
            sorted(named_ap.items(), key=lambda item: item[1])
        )
        if named_ap:
            worst = min(named_ap.items(), key=lambda item: item[1])
            best = max(named_ap.items(), key=lambda item: item[1])
            detection_section["highlights"] = {
                "worst_class": {"name": worst[0], "ap": worst[1]},
                "best_class": {"name": best[0], "ap": best[1]},
            }

        pred_triples = [(p.boxes, p.scores, p.labels) for p in predictions]
        gt_pairs = [
            (
                s.boxes if s.boxes is not None else np.zeros((0, 4)),
                s.labels if s.labels is not None else np.zeros(0, dtype=int),
            )
            for s in samples_list
        ]
        map_estimate = bootstrap_estimate(
            lambda idx: (
                compute_detection_metrics(
                    [pred_triples[i] for i in idx],
                    [gt_pairs[i] for i in idx],
                ).map
            ),
            np.arange(len(samples_list)),
            n_resamples=cfg.runtime.bootstrap_resamples,
            level=cfg.runtime.ci_level,
            seed=cfg.runtime.seed,
            notes=["statistic: mAP over images"],
        )
        detection_section["estimates"] = {"map": map_estimate.to_dict()}

        ctx.sections["detection"] = detection_section
        ctx.summary["n_samples"] = len(samples_list)
        ctx.summary["n_classes"] = len(category_names)
        ctx.summary["map"] = clean.map
        ctx.summary["map50"] = clean.map50
        ctx.summary["estimates"] = {"map": map_estimate.to_dict()}
        ctx.write_metric_file("detection.json", detection_section)

        # Auto-evaluate native Instance Segmentation when both GT & predictions
        # provide pixel instance masks `[N, H, W]`.
        has_instance_masks = all(s.masks is not None for s in samples_list) and all(
            p.masks is not None for p in predictions
        )
        if has_instance_masks and samples_list:
            inst = compute_instance_segmentation_metrics(predictions, samples_list)
            mask_cal = compute_mask_calibration(
                predictions, samples_list, n_bins=cfg.calibration.n_bins
            )
            raw_thresh = getattr(adapter, "score_threshold", None)
            mask_score_thresh = (
                float(raw_thresh) if isinstance(raw_thresh, (int, float)) else 0.25
            )
            inst_boundary = compute_instance_mask_boundary_metrics(
                predictions, samples_list, score_threshold=mask_score_thresh
            )
            mask_map_est = bootstrap_estimate(
                lambda idx: (
                    compute_instance_segmentation_metrics(
                        [predictions[i] for i in idx],
                        [samples_list[i] for i in idx],
                    ).mask_map
                ),
                np.arange(len(samples_list)),
                n_resamples=cfg.runtime.bootstrap_resamples,
                level=cfg.runtime.ci_level,
                seed=cfg.runtime.seed,
                notes=["statistic: Mask mAP over images"],
            )
            inst_named_ap = {
                category_names.get(int(cls), str(cls)): ap
                for cls, ap in inst.per_class_mask_ap.items()
            }
            inst_section: dict[str, Any] = {
                **inst.to_dict(),
                "per_class_mask_ap_named": dict(
                    sorted(inst_named_ap.items(), key=lambda item: item[1])
                ),
                "mask_d_ece": mask_cal.d_ece,
                "mask_calibration": mask_cal.to_dict(),
                "boundary": inst_boundary,
                "estimates": {"mask_map": mask_map_est.to_dict()},
            }
            ctx.sections["instance_segmentation"] = inst_section
            ctx.summary["mask_map"] = inst.mask_map
            ctx.summary["mask_map50"] = inst.mask_map50
            ctx.summary["mask_map75"] = inst.mask_map75
            ctx.summary["mask_d_ece"] = mask_cal.d_ece
            ctx.summary["estimates"]["mask_map"] = mask_map_est.to_dict()
            ctx.write_metric_file("instance_segmentation.json", inst_section)

        if ctx.allow_plots:
            per_class_plot = save_per_class_bar(
                clean.per_class_ap,
                ctx.plots_dir / "per_class_ap.png",
                title="Per-class AP",
                ylabel="AP",
                class_names=category_names,
            )
            ctx.artifacts["per_class_ap"] = ctx.rel_path(per_class_plot)

            all_scores = np.concatenate(
                [np.asarray(p.scores) for p in predictions if len(p.scores)]
                or [np.zeros(0)]
            )
            if len(all_scores):
                scores_plot = save_score_histogram(
                    all_scores,
                    ctx.plots_dir / "score_distribution.png",
                    title="Detector confidence distribution",
                    threshold=getattr(adapter, "score_threshold", None),
                )
                ctx.artifacts["score_distribution"] = ctx.rel_path(scores_plot)

        if ctx.allow_predictions:
            pred_path = save_detection_predictions(
                predictions, ctx.predictions_dir / "detection_predictions.jsonl"
            )
            ctx.artifacts["predictions"] = ctx.rel_path(pred_path)

        if ctx.allow_visuals:
            overlay_dir = ctx.out_dir / "artifacts" / "detection"
            limit = cfg.runtime.max_samples_per_method or 8
            for sample, prediction in list(
                zip(samples_list, predictions, strict=False)
            )[:limit]:
                matched = (
                    match_instance_predictions_to_gt(sample, prediction)
                    if has_instance_masks
                    else _match_predictions_to_gt(sample, prediction)
                )
                overlay = save_detection_overlay(
                    open_sample_image(sample),
                    np.asarray(prediction.boxes),
                    np.asarray(prediction.labels),
                    np.asarray(prediction.scores),
                    overlay_dir / f"{_stem(prediction.sample_id)}.png",
                    class_names=category_names,
                    gt_boxes=sample.boxes,
                    gt_labels=sample.labels,
                    iou_matched=matched,
                    pred_masks=prediction.masks,
                    gt_masks=sample.masks,
                )
                ctx.artifacts[f"detection_overlay_{prediction.sample_id}"] = (
                    ctx.rel_path(overlay)
                )

            if cfg.suite.attribution:
                # Prioritize images with the most detection errors so Failure
                # Gallery cards receive paired side-by-side attribution heatmaps.
                error_ranks: list[tuple[int, int]] = []
                for idx, (s_item, p_item) in enumerate(
                    zip(samples_list, predictions, strict=False)
                ):
                    matched_flags = (
                        match_instance_predictions_to_gt(s_item, p_item)
                        if has_instance_masks
                        else _match_predictions_to_gt(s_item, p_item)
                    )
                    tp = sum(1 for m in matched_flags if m)
                    fp = len(matched_flags) - tp
                    n_gt = 0 if s_item.boxes is None else len(s_item.boxes)
                    fn = max(0, n_gt - tp)
                    error_ranks.append((-(fp + fn), idx))
                error_ranks.sort()
                ordered_idx = [idx for _, idx in error_ranks]
                attribution_records = _run_box_attribution(
                    adapter=adapter,
                    samples=[samples_list[i] for i in ordered_idx],
                    predictions=[predictions[i] for i in ordered_idx],
                    methods=list(cfg.suite.attribution),
                    out_dir=ctx.attr_dir,
                    limit=limit,
                    budget=cfg.runtime.budget,
                    target_layer=cfg.model.target_layer,
                    save_arrays=ctx.allow_raw_arrays,
                    class_names=category_names,
                )
                ctx.sections["attribution"] = attribution_records
                ctx.write_metric_file("attribution.json", attribution_records)
                for record in attribution_records["records"]:
                    key = (
                        f"box_attribution_{record['method']}_{record['sample_id']}_"
                        f"{record['region_id'].replace(':', '_')}"
                    )
                    ctx.artifacts[key] = ctx.rel_path(Path(record["overlay"]))

        if cfg.suite.robustness:
            robustness: dict[str, Any] = {}
            for corruption in cfg.suite.robustness:
                robustness[corruption] = {}
                for severity in (1, 2, 3, 4, 5):
                    raw_imgs = [open_sample_image(s) for s in samples_list]
                    corrupted_imgs = corrupt_images(
                        raw_imgs,
                        corruption,
                        severity,
                        cfg.runtime.seed,
                        sample_ids=[s.sample_id for s in samples_list],
                    )
                    corr_inputs = [
                        DetectionInput(
                            sample_id=sample.sample_id,
                            image=corrupted,
                            boxes=sample.boxes,
                            labels=sample.labels,
                            masks=sample.masks,
                            metadata=sample.metadata,
                        )
                        for sample, corrupted in zip(
                            samples_list, corrupted_imgs, strict=True
                        )
                    ]
                    corr_preds = run_detection_inference(
                        adapter, corr_inputs, batch_size=cfg.dataset.batch_size
                    )
                    corr_metrics = compute_detection_metrics(
                        [(p.boxes, p.scores, p.labels) for p in corr_preds],
                        [
                            (
                                s.boxes if s.boxes is not None else np.zeros((0, 4)),
                                s.labels
                                if s.labels is not None
                                else np.zeros(0, dtype=int),
                            )
                            for s in corr_inputs
                        ],
                    )
                    robustness[corruption][severity] = corr_metrics.map
            aggregate = aggregate_corruption_metrics(clean.map, robustness)
            rob_section = {
                "metric": "map",
                "by_corruption": robustness,
                **aggregate,
            }
            ctx.sections["robustness"] = rob_section
            ctx.summary["mean_corruption_map"] = aggregate["mean_corrupted_metric"]
            ctx.write_metric_file("robustness.json", rob_section)
            if ctx.allow_plots:
                corr_plot = save_corruption_plot(
                    robustness,
                    ctx.plots_dir / "corruption_map.png",
                    title="Corruption mAP",
                    ylabel="mAP",
                )
                ctx.artifacts["corruption_map"] = ctx.rel_path(corr_plot)

        if cfg.suite.geometric:
            geometric: dict[str, Any] = {}
            for geo_name in cfg.suite.geometric:
                if geo_name not in GEOMETRIC_NAMES:
                    raise KeyError(f"Unknown geometric perturbation: {geo_name}")
                geometric[geo_name] = {}
                severities = (1,) if geo_name == "flip" else (1, 2, 3, 4, 5)
                for severity in severities:
                    geo_inputs: list[DetectionInput] = []
                    for sample in samples_list:
                        pil_img = open_sample_image(sample)
                        w, h = pil_img.size
                        geo_img = apply_geometric(pil_img, geo_name, severity)
                        geo_boxes = sample.boxes
                        geo_labels = sample.labels
                        geo_masks = sample.masks
                        if sample.boxes is not None:
                            geo_boxes, keep = _apply_geometric_boxes_with_mask(
                                sample.boxes, w, h, geo_name, severity
                            )
                            if sample.labels is not None:
                                geo_labels = np.asarray(sample.labels)[keep]
                            if sample.masks is not None:
                                transformed_masks = apply_geometric_mask(
                                    sample.masks, geo_name, severity, fill_value=0
                                )
                                geo_masks = transformed_masks[keep]
                        elif sample.masks is not None:
                            geo_masks = apply_geometric_mask(
                                sample.masks, geo_name, severity, fill_value=0
                            )
                        geo_inputs.append(
                            DetectionInput(
                                sample_id=sample.sample_id,
                                image=geo_img,
                                boxes=geo_boxes,
                                labels=geo_labels,
                                masks=geo_masks,
                                metadata=sample.metadata,
                            )
                        )
                    geo_preds = run_detection_inference(
                        adapter, geo_inputs, batch_size=cfg.dataset.batch_size
                    )
                    geo_metrics = compute_detection_metrics(
                        [(p.boxes, p.scores, p.labels) for p in geo_preds],
                        [
                            (
                                s.boxes if s.boxes is not None else np.zeros((0, 4)),
                                s.labels
                                if s.labels is not None
                                else np.zeros(0, dtype=int),
                            )
                            for s in geo_inputs
                        ],
                    )
                    geometric[geo_name][severity] = geo_metrics.map
            geo_agg = aggregate_corruption_metrics(clean.map, geometric)
            geo_section = {
                "metric": "map",
                "by_perturbation": geometric,
                **geo_agg,
            }
            ctx.sections["geometric"] = geo_section
            ctx.write_metric_file("geometric.json", geo_section)

        cal_fit_proto: dict[str, Any] = {}
        cal_eval_proto: dict[str, Any] = {}
        ood_proto: DatasetSplitProtocol | None = None

        # Detection calibration (D-ECE + optional Platt score scaling)
        if cfg.suite.calibration and len(samples_list) > 0:
            n_total = len(samples_list)
            if "temperature_scaling" in cfg.suite.calibration and n_total >= 2:
                perm = np.random.default_rng(cfg.runtime.seed).permutation(n_total)
                split_n = max(
                    1, min(int(n_total * cfg.calibration.fit_split), n_total - 1)
                )
                fit_idx, eval_idx = perm[:split_n], perm[split_n:]
                fit_preds = [predictions[int(i)] for i in fit_idx]
                fit_gts = [samples_list[int(i)] for i in fit_idx]
                eval_preds = [predictions[int(i)] for i in eval_idx]
                eval_gts = [samples_list[int(i)] for i in eval_idx]
                cal_fit_proto = {
                    "source": "id_dataset",
                    "selection": "random_split",
                    "size": int(len(fit_idx)),
                    "seed": cfg.runtime.seed,
                }
                cal_eval_proto = {
                    "source": "id_dataset",
                    "selection": "random_split",
                    "size": int(len(eval_idx)),
                    "seed": cfg.runtime.seed,
                }
            else:
                fit_preds, fit_gts = [], []
                eval_preds, eval_gts = predictions, samples_list

            d_cal = compute_detection_calibration(
                eval_preds, eval_gts, n_bins=cfg.calibration.n_bins
            )
            cal_section: dict[str, Any] = {
                **d_cal.to_dict(),
                "ece": d_cal.d_ece,
                "reliability_bins": {
                    "counts": d_cal.bin_counts,
                    "confidences": d_cal.bin_confidences,
                    "accuracies": d_cal.bin_accuracies,
                },
            }
            if "temperature_scaling" in cfg.suite.calibration and fit_preds:
                calibrator = DetectionScoreCalibrator()
                scale, bias = calibrator.fit(fit_preds, fit_gts)
                scaled_eval = calibrator.transform_predictions(eval_preds)
                after_cal = compute_detection_calibration(
                    scaled_eval, eval_gts, n_bins=cfg.calibration.n_bins
                )
                cal_section["temperature_scaling"] = {
                    "scale": scale,
                    "bias": bias,
                    "fit_size": len(fit_preds),
                    "eval_size": len(eval_preds),
                    "before_d_ece": d_cal.d_ece,
                    "after_d_ece": after_cal.d_ece,
                    "after_brier": after_cal.brier,
                }
            ctx.sections["calibration"] = cal_section
            ctx.summary["d_ece"] = d_cal.d_ece
            ctx.write_metric_file("calibration.json", cal_section)
            if ctx.allow_plots:
                rel_path = save_reliability_diagram(
                    cal_section["reliability_bins"],
                    ctx.plots_dir / "reliability_diagram.png",
                    title="Detection Reliability Diagram (IoU>=0.5)",
                )
                ctx.artifacts["reliability_diagram"] = ctx.rel_path(rel_path)

        # Detection abstention (confidence operating-point curve)
        if cfg.suite.abstention and len(samples_list) > 0:
            abs_section = compute_detection_abstention(
                predictions, samples_list, threshold=cfg.suite.abstention_threshold
            )
            ctx.sections["abstention"] = abs_section
            ctx.summary["abstention_precision"] = abs_section["precision"]
            ctx.summary["abstention_recall"] = abs_section["recall"]
            ctx.summary["abstention_coverage"] = abs_section["coverage"]
            ctx.write_metric_file("abstention.json", abs_section)

        # Detection OOD
        if cfg.suite.ood and (ood_samples is not None or cfg.ood_dataset is not None):
            if ood_samples is not None:
                ood_inputs = list(ood_samples)
                ood_root_label = "in_memory"
            else:
                assert cfg.ood_dataset is not None
                ood_paths = list_image_paths(cfg.ood_dataset.root)
                ood_inputs = [
                    DetectionInput(
                        sample_id=p.name,
                        image=None,
                        metadata={"path": str(p)},
                    )
                    for p in ood_paths
                ]
                ood_root_label = cfg.ood_dataset.root
            ood_fp = dataset_fingerprint(ood_inputs)
            ood_proto = DatasetSplitProtocol(
                root=ood_root_label,
                split="all",
                size=len(ood_inputs),
                fingerprint=ood_fp,
            )
            ood_preds = run_detection_inference(
                adapter,
                ood_inputs,
                batch_size=(
                    cfg.ood_dataset.batch_size
                    if cfg.ood_dataset is not None
                    else cfg.dataset.batch_size
                ),
            )
            ood_metrics = compute_detection_ood(
                predictions, ood_preds, fp_threshold=cfg.suite.abstention_threshold
            )
            ood_section: dict[str, Any] = {"msp": ood_metrics}
            ctx.sections["ood"] = ood_section
            ctx.write_metric_file("ood.json", ood_section)
            if ctx.allow_plots:
                id_s = np.array(
                    [
                        float(p.scores.max()) if len(p.scores) else 0.0
                        for p in predictions
                    ]
                )
                ood_s = np.array(
                    [float(p.scores.max()) if len(p.scores) else 0.0 for p in ood_preds]
                )
                plot_p = save_ood_histogram(
                    id_s,
                    ood_s,
                    ctx.plots_dir / "ood_scores_detection.png",
                    "Detection Max-Box-Score OOD",
                )
                ctx.artifacts["ood_scores_detection"] = ctx.rel_path(plot_p)

        # Slice & failure analysis (detection: COCO size buckets + TIDE error taxonomy)
        if len(samples_list) > 0:
            raw_thresh = getattr(adapter, "score_threshold", None)
            score_thresh = (
                float(raw_thresh) if isinstance(raw_thresh, (int, float)) else 0.25
            )
            slices_section = compute_detection_slices(
                predictions,
                samples_list,
                class_names=category_names,
                score_threshold=score_thresh,
                slice_keys=cfg.suite.slice_keys,
                top_k_failures=cfg.suite.failure_gallery_k,
                ci_level=cfg.runtime.ci_level,
            )
            failure_gallery: list[dict[str, Any]] = []
            if ctx.allow_visuals and slices_section.get("worst_samples"):
                for rank, item_info in enumerate(slices_section["worst_samples"]):
                    idx = int(item_info["index"])
                    sample_item = samples_list[idx]
                    pred_item = predictions[idx]
                    matched = (
                        match_instance_predictions_to_gt(sample_item, pred_item)
                        if has_instance_masks
                        else _match_predictions_to_gt(sample_item, pred_item)
                    )
                    card_path = (
                        ctx.failures_dir
                        / f"failure_{rank:02d}_{_stem(sample_item.sample_id)}.png"
                    )
                    save_detection_overlay(
                        open_sample_image(sample_item),
                        np.asarray(pred_item.boxes),
                        np.asarray(pred_item.labels),
                        np.asarray(pred_item.scores),
                        card_path,
                        class_names=category_names,
                        gt_boxes=sample_item.boxes,
                        gt_labels=sample_item.labels,
                        iou_matched=matched,
                        pred_masks=pred_item.masks,
                        gt_masks=sample_item.masks,
                    )
                    rel = ctx.rel_path(card_path)
                    ctx.artifacts[f"failure_{rank:02d}_{sample_item.sample_id}"] = rel
                    failure_gallery.append({**item_info, "image_path": rel})
            slices_section["failure_gallery"] = failure_gallery
            ctx.sections["slices"] = slices_section
            ctx.write_metric_file("slices.json", slices_section)
            ctx.summary["tide_dominant_error"] = slices_section["error_taxonomy"][
                "dominant_error"
            ]
            small_bucket = slices_section["size_buckets"].get("small", {})
            if small_bucket.get("n_gt", 0) > 0:
                ctx.summary["small_object_ap50"] = float(small_bucket["ap50"])

        protocol = EvaluationProtocol(
            id_dataset=DatasetSplitProtocol(
                root=dataset_label,
                split="all",
                size=len(samples_list),
                fingerprint=fingerprint,
            ),
            ood_dataset=ood_proto,
            calibration_fit=cal_fit_proto,
            calibration_eval=cal_eval_proto,
            seed=cfg.runtime.seed,
        )
        return ctx.finalize(protocol=protocol)


def _match_predictions_to_gt(
    sample: DetectionInput,
    prediction: DetectionPrediction,
    iou_threshold: float = 0.5,
) -> np.ndarray:
    """Return boolean array marking which predicted boxes match a same-class GT box."""
    n_pred = len(prediction.boxes)
    matched = np.zeros(n_pred, dtype=bool)
    if n_pred == 0 or sample.boxes is None or len(sample.boxes) == 0:
        return matched
    gt_boxes = np.asarray(sample.boxes, dtype=float)
    gt_labels = (
        np.asarray(sample.labels)
        if sample.labels is not None
        else np.zeros(len(gt_boxes), dtype=int)
    )
    used = np.zeros(len(gt_boxes), dtype=bool)
    order = np.argsort(-np.asarray(prediction.scores, dtype=float), kind="stable")
    for idx in order:
        pred_label = int(prediction.labels[idx])
        candidates = np.where((gt_labels == pred_label) & (~used))[0]
        if len(candidates) == 0:
            continue
        ious = box_iou(
            np.asarray(prediction.boxes[idx], dtype=float), gt_boxes[candidates]
        )
        best_local = int(np.argmax(ious))
        if float(ious[best_local]) >= iou_threshold:
            matched[idx] = True
            used[candidates[best_local]] = True
    return matched


def _stem(value: str) -> str:
    """Filesystem-safe sample id without a trailing image extension."""
    stem = Path(value).stem
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in stem)


def _run_box_attribution(
    *,
    adapter: Any,
    samples: list[DetectionInput],
    predictions: list[Any],
    methods: list[str],
    out_dir: Path,
    limit: int,
    budget: str = "expensive",
    target_layer: str | None = None,
    save_arrays: bool = True,
    class_names: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Explain the top-scoring detection in each image."""
    from vision_trust.reporting.artifacts import save_region_attribution_artifacts

    available_torch_methods = ("box_grad_cam", "box_occlusion")

    records: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    errors: dict[str, str] = {}

    model_obj = getattr(adapter, "model", None)
    prepare_fn = getattr(adapter, "_prepare", None)
    has_torch_internals = model_obj is not None and callable(prepare_fn)

    for method_name in methods:
        cost = _BOX_ATTR_COST.get(method_name, "expensive")
        if not within_budget(cost, budget):
            skipped[method_name] = f"cost exceeds budget '{budget}'"
            continue

        if method_name == "d_rise":
            from vision_trust.methods.transformer_attribution import DRISEBoxAttribution

            drise = DRISEBoxAttribution()
            d_results = []
            d_images = []
            d_boxes = []
            for sample, prediction in list(zip(samples, predictions, strict=False))[
                :limit
            ]:
                if len(prediction.scores) == 0:
                    continue
                target_box = np.asarray(prediction.boxes[0], dtype=float)
                target_lbl = int(prediction.labels[0])
                try:
                    res = drise.explain_adapter(
                        adapter,
                        sample,
                        box_index=0,
                        target_box=target_box,
                        target_label=target_lbl,
                    )
                except Exception as exc:  # noqa: BLE001
                    errors[method_name] = f"{type(exc).__name__}: {exc}"
                    break
                d_results.append(res)
                d_images.append(open_sample_image(sample))
                d_boxes.append(target_box)
            if d_results:
                saved = save_region_attribution_artifacts(
                    d_results,
                    d_images,
                    out_dir / method_name,
                    region_boxes=d_boxes,
                    save_arrays=save_arrays,
                )
                for record, res, t_box in zip(saved, d_results, d_boxes, strict=True):
                    if class_names and record.get("region_id", "").startswith("box:"):
                        record["note"] = "top-scoring detection in this image"
                    record["energy_in_box"] = energy_in_region(
                        res.attribution, box=t_box
                    )
                    record["pointing_game_hit"] = pointing_game(
                        res.attribution, box=t_box
                    )
                records.extend(saved)
            continue

        if not has_torch_internals:
            skipped[method_name] = (
                "adapter does not expose a PyTorch model and _prepare()"
            )
            continue

        from vision_trust.methods.region_attribution import (
            BoxGradCAM,
            BoxOcclusionAttribution,
        )

        builders: dict[str, Any] = {
            "box_grad_cam": lambda: BoxGradCAM(target_layer=target_layer),
            "box_occlusion": lambda: BoxOcclusionAttribution(patch_size=32, stride=16),
        }
        builder = builders.get(method_name)
        if builder is None:
            skipped[method_name] = (
                "not a box-attribution method for detection; "
                f"available: {', '.join(sorted([*available_torch_methods, 'd_rise']))}"
            )
            continue

        method_results = []
        method_images = []
        method_boxes = []
        method_model_boxes = []
        for sample, prediction in list(zip(samples, predictions, strict=False))[:limit]:
            if len(prediction.scores) == 0:
                continue
            pil_img = open_sample_image(sample)
            assert prepare_fn is not None
            batch = prepare_fn(sample).unsqueeze(0)
            target_box = np.asarray(prediction.boxes[0], dtype=float)
            box_transform = _original_to_model_scale(
                pil_img, batch.shape[-2], batch.shape[-1]
            )
            try:
                result = builder().explain(
                    model_obj,
                    batch,
                    0,
                    sample.sample_id,
                    target_box=target_box,
                    box_transform=box_transform,
                )
            except Exception as exc:  # noqa: BLE001 - record, never crash a run
                errors[method_name] = f"{type(exc).__name__}: {exc}"
                break
            mapped = (
                box_transform(target_box) if box_transform is not None else target_box
            )
            method_results.append(result)
            method_images.append(pil_img)
            method_boxes.append(target_box)
            method_model_boxes.append(mapped)

        if method_results:
            saved = save_region_attribution_artifacts(
                method_results,
                method_images,
                out_dir / method_name,
                region_boxes=method_boxes,
                save_arrays=save_arrays,
            )
            for record, res, m_box in zip(
                saved, method_results, method_model_boxes, strict=True
            ):
                if class_names and record.get("region_id", "").startswith("box:"):
                    record["note"] = "top-scoring detection in this image"
                record["energy_in_box"] = energy_in_region(res.attribution, box=m_box)
                record["pointing_game_hit"] = pointing_game(res.attribution, box=m_box)
            records.extend(saved)

    section: dict[str, Any] = {"records": records, "n": len(records)}
    if records:
        section["faithfulness"] = {
            "mean_energy_in_box": float(np.mean([r["energy_in_box"] for r in records])),
            "pointing_game_accuracy": float(
                np.mean([float(r["pointing_game_hit"]) for r in records])
            ),
            "n": len(records),
        }
    if skipped:
        section["skipped"] = skipped
    if errors:
        section["errors"] = errors
    return section


def _original_to_model_scale(image: Any, model_height: int, model_width: int) -> Any:
    """Return a function mapping original-image boxes into model input space."""
    size = getattr(image, "size", None)
    if not (isinstance(size, tuple) and len(size) == 2):
        return None
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        return None
    scale_x = model_width / width
    scale_y = model_height / height

    def transform(box: np.ndarray) -> np.ndarray:
        scaled = np.asarray(box, dtype=float).copy()[:4]
        scaled[[0, 2]] *= scale_x
        scaled[[1, 3]] *= scale_y
        return scaled

    return transform
