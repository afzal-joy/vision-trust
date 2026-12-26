"""Segmentation evaluation runner for vision-trust."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vision_trust.adapters.base import SegmentationAdapter
from vision_trust.config import EvaluationConfig
from vision_trust.core.capabilities import require_support
from vision_trust.core.cost import within_budget
from vision_trust.core.protocol import (
    DatasetSplitProtocol,
    EvaluationProtocol,
    dataset_fingerprint,
)
from vision_trust.core.seeds import set_seed
from vision_trust.core.types import SegmentationInput
from vision_trust.data._image_io import list_image_paths, open_sample_image
from vision_trust.data.segmentation_folder import load_segmentation_folder
from vision_trust.methods.geometric import (
    GEOMETRIC_NAMES,
    apply_geometric,
    apply_geometric_mask,
)
from vision_trust.metrics.faithfulness import energy_in_region, pointing_game
from vision_trust.metrics.segmentation import compute_segmentation_metrics
from vision_trust.metrics.segmentation_trust import (
    StreamingPixelCalibrationAccumulator,
    compute_segmentation_abstention,
    compute_segmentation_ood,
    fit_pixel_temperature,
    pixel_uncertainty_map,
)
from vision_trust.metrics.slices import compute_segmentation_slices
from vision_trust.metrics.uncertainty import bootstrap_estimate
from vision_trust.reporting.artifacts import (
    overlay_heatmap,
    save_segmentation_overlay,
    save_segmentation_predictions,
)
from vision_trust.reporting.plots import (
    save_corruption_plot,
    save_ood_histogram,
    save_per_class_bar,
    save_reliability_diagram,
)
from vision_trust.reporting.report import TrustReport
from vision_trust.runner.base import RunContext, resolve_device
from vision_trust.runner.classification import run_segmentation_inference
from vision_trust.runner.robustness_suite import (
    aggregate_corruption_metrics,
    corrupt_images,
)

_MASK_ATTR_COST: dict[str, str] = {
    "mask_guided_grad_cam": "moderate",
    "mask_grad_cam": "moderate",
    "mask_occlusion": "expensive",
}


class SegmentationEvaluator:
    """Run a semantic-segmentation trust evaluation and produce a report."""

    def __init__(self, config: EvaluationConfig) -> None:
        self.config = config

    def evaluate(
        self,
        *,
        adapter: SegmentationAdapter,
        images_dir: str | Path | None = None,
        masks_dir: str | Path | None = None,
        samples: Sequence[SegmentationInput] | None = None,
        ood_samples: Sequence[SegmentationInput] | None = None,
    ) -> TrustReport:
        if not isinstance(adapter, SegmentationAdapter):
            raise TypeError("SegmentationEvaluator requires a SegmentationAdapter")

        cfg = self.config
        if cfg.task.value != "segmentation":
            raise ValueError(
                "SegmentationEvaluator requires config.task == 'segmentation'"
            )
        set_seed(cfg.runtime.seed)
        for capability in cfg.suite.calibration + cfg.suite.ood:
            require_support(capability, cfg.task)
        if cfg.suite.robustness:
            require_support("corruption", cfg.task)
        if cfg.suite.geometric:
            require_support("geometric", cfg.task)
        if cfg.suite.attribution:
            require_support("mask_attribution", cfg.task)
        if cfg.suite.abstention:
            require_support("abstention", cfg.task)

        if samples is not None:
            loaded_samples = list(samples)
            if not loaded_samples:
                raise ValueError("SegmentationEvaluator received empty samples")
            dataset_label = cfg.dataset.root or "in_memory"
        elif images_dir is not None and masks_dir is not None:
            loaded_samples = load_segmentation_folder(images_dir, masks_dir, lazy=True)
            dataset_label = str(images_dir)
        else:
            raise ValueError(
                "SegmentationEvaluator requires either (images_dir, masks_dir) "
                "or samples"
            )
        samples_list = loaded_samples
        if any(s.mask is None for s in samples_list):
            raise ValueError(
                "SegmentationEvaluator requires ground-truth masks on all samples"
            )
        predictions = run_segmentation_inference(
            adapter, samples_list, batch_size=cfg.dataset.batch_size
        )
        _check_mask_shapes(samples_list, predictions)

        clean = _metrics(samples_list, predictions)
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

        seg_masks = [np.asarray(s.mask) for s in samples_list]
        pred_masks = [p.semantic_mask for p in predictions]
        ignore_index = samples_list[0].ignore_index if samples_list else 255
        miou_estimate = bootstrap_estimate(
            lambda idx: (
                compute_segmentation_metrics(
                    [pred_masks[i] for i in idx],
                    [seg_masks[i] for i in idx],
                    ignore_index=ignore_index,
                ).miou
            ),
            np.arange(len(samples_list)),
            n_resamples=cfg.runtime.bootstrap_resamples,
            level=cfg.runtime.ci_level,
            seed=cfg.runtime.seed,
            notes=["statistic: mIoU over images"],
        )
        seg_class_names = (
            {i: name for i, name in enumerate(cfg.model.class_names)}
            if cfg.model.class_names
            else None
        )
        segmentation_section = clean.to_dict()
        segmentation_section["estimates"] = {"miou": miou_estimate.to_dict()}
        if seg_class_names and clean.per_class_iou:
            named_iou = {
                seg_class_names.get(int(cls), str(cls)): iou
                for cls, iou in clean.per_class_iou.items()
            }
            segmentation_section["per_class_iou_named"] = dict(
                sorted(named_iou.items(), key=lambda item: item[1])
            )
        if clean.per_class_iou:
            worst_cls = min(clean.per_class_iou.items(), key=lambda item: item[1])
            best_cls = max(clean.per_class_iou.items(), key=lambda item: item[1])
            w_label: Any = (
                seg_class_names.get(int(worst_cls[0]), str(worst_cls[0]))
                if seg_class_names
                else worst_cls[0]
            )
            b_label: Any = (
                seg_class_names.get(int(best_cls[0]), str(best_cls[0]))
                if seg_class_names
                else best_cls[0]
            )
            segmentation_section["highlights"] = {
                "worst_class": {"class": w_label, "iou": worst_cls[1]},
                "best_class": {"class": b_label, "iou": best_cls[1]},
                "n_classes_scored": len(clean.per_class_iou),
            }

        ctx.sections["segmentation"] = segmentation_section
        ctx.summary["n_samples"] = len(samples_list)
        ctx.summary["n_pixels"] = clean.n_pixels
        ctx.summary["miou"] = clean.miou
        ctx.summary["dice"] = clean.dice
        ctx.summary["pixel_accuracy"] = clean.pixel_accuracy
        ctx.summary["estimates"] = {"miou": miou_estimate.to_dict()}
        ctx.write_metric_file("segmentation.json", segmentation_section)

        if ctx.allow_plots:
            iou_plot = save_per_class_bar(
                clean.per_class_iou,
                ctx.plots_dir / "per_class_iou.png",
                title="Per-class IoU",
                ylabel="IoU",
                class_names=seg_class_names,
                highlight_below=clean.miou,
            )
            ctx.artifacts["per_class_iou"] = ctx.rel_path(iou_plot)

        if ctx.allow_predictions:
            mask_dir = save_segmentation_predictions(
                predictions, ctx.predictions_dir / "masks"
            )
            ctx.artifacts["predicted_masks"] = ctx.rel_path(mask_dir)

        if ctx.allow_visuals:
            overlay_dir = ctx.out_dir / "artifacts" / "segmentation"
            limit = cfg.runtime.max_samples_per_method or 8
            for sample, prediction in list(
                zip(samples_list, predictions, strict=False)
            )[:limit]:
                overlay = save_segmentation_overlay(
                    open_sample_image(sample),
                    prediction.semantic_mask,
                    overlay_dir / f"{_stem(prediction.sample_id)}.png",
                    target=sample.mask,
                    ignore_index=ignore_index,
                )
                ctx.artifacts[f"segmentation_overlay_{prediction.sample_id}"] = (
                    ctx.rel_path(overlay)
                )

            if cfg.suite.attribution:
                # Prioritize images with highest pixel error rate so Failure
                # Gallery cards receive paired side-by-side attribution heatmaps.
                seg_ranks: list[tuple[float, int]] = []
                for idx, (s_item, p_item) in enumerate(
                    zip(samples_list, predictions, strict=False)
                ):
                    err = 0.0
                    if s_item.mask is not None:
                        g_m = np.asarray(s_item.mask)
                        p_m = np.asarray(p_item.semantic_mask)
                        if g_m.shape == p_m.shape:
                            valid = g_m != ignore_index
                            if valid.any():
                                err = float((p_m[valid] != g_m[valid]).mean())
                    seg_ranks.append((-err, idx))
                seg_ranks.sort()
                ordered_idx = [idx for _, idx in seg_ranks]
                attribution_section = _run_mask_attribution(
                    adapter=adapter,
                    samples=[samples_list[i] for i in ordered_idx],
                    predictions=[predictions[i] for i in ordered_idx],
                    methods=list(cfg.suite.attribution),
                    out_dir=ctx.attr_dir,
                    limit=limit,
                    budget=cfg.runtime.budget,
                    target_layer=cfg.model.target_layer,
                    save_arrays=ctx.allow_raw_arrays,
                )
                ctx.sections["attribution"] = attribution_section
                ctx.write_metric_file("attribution.json", attribution_section)
                for record in attribution_section["records"]:
                    key = (
                        f"mask_attribution_{record['method']}_{record['sample_id']}_"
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
                        SegmentationInput(
                            sample_id=sample.sample_id,
                            image=corrupted,
                            mask=sample.mask,
                            ignore_index=sample.ignore_index,
                            metadata=sample.metadata,
                        )
                        for sample, corrupted in zip(
                            samples_list, corrupted_imgs, strict=True
                        )
                    ]
                    corr_preds = run_segmentation_inference(
                        adapter, corr_inputs, batch_size=cfg.dataset.batch_size
                    )
                    _check_mask_shapes(corr_inputs, corr_preds)
                    robustness[corruption][severity] = _metrics(
                        corr_inputs, corr_preds
                    ).miou
            aggregate = aggregate_corruption_metrics(clean.miou, robustness)
            rob_section = {
                "metric": "miou",
                "by_corruption": robustness,
                **aggregate,
            }
            ctx.sections["robustness"] = rob_section
            ctx.summary["mean_corruption_miou"] = aggregate["mean_corrupted_metric"]
            ctx.write_metric_file("robustness.json", rob_section)
            if ctx.allow_plots:
                corr_plot = save_corruption_plot(
                    robustness,
                    ctx.plots_dir / "corruption_miou.png",
                    title="Corruption mIoU",
                    ylabel="mIoU",
                )
                ctx.artifacts["corruption_miou"] = ctx.rel_path(corr_plot)

        if cfg.suite.geometric:
            geometric: dict[str, Any] = {}
            for geo_name in cfg.suite.geometric:
                if geo_name not in GEOMETRIC_NAMES:
                    raise KeyError(f"Unknown geometric perturbation: {geo_name}")
                geometric[geo_name] = {}
                severities = (1,) if geo_name == "flip" else (1, 2, 3, 4, 5)
                for severity in severities:
                    geo_inputs = [
                        SegmentationInput(
                            sample_id=sample.sample_id,
                            image=apply_geometric(
                                open_sample_image(sample), geo_name, severity
                            ),
                            mask=(
                                apply_geometric_mask(
                                    np.asarray(sample.mask),
                                    geo_name,
                                    severity,
                                    fill_value=sample.ignore_index,
                                )
                                if sample.mask is not None
                                else None
                            ),
                            ignore_index=sample.ignore_index,
                            metadata=sample.metadata,
                        )
                        for sample in samples_list
                    ]
                    geo_preds = run_segmentation_inference(
                        adapter, geo_inputs, batch_size=cfg.dataset.batch_size
                    )
                    _check_mask_shapes(geo_inputs, geo_preds)
                    geometric[geo_name][severity] = _metrics(geo_inputs, geo_preds).miou
            geo_agg = aggregate_corruption_metrics(clean.miou, geometric)
            geo_section = {
                "metric": "miou",
                "by_perturbation": geometric,
                **geo_agg,
            }
            ctx.sections["geometric"] = geo_section
            ctx.write_metric_file("geometric.json", geo_section)

        cal_fit_proto: dict[str, Any] = {}
        cal_eval_proto: dict[str, Any] = {}
        ood_proto: DatasetSplitProtocol | None = None

        # Streaming pixel-level calibration + optional pixel temperature scaling
        if cfg.suite.calibration and len(samples_list) > 0:
            n_total = len(samples_list)
            has_logits = any(p.semantic_logits is not None for p in predictions)
            if (
                "temperature_scaling" in cfg.suite.calibration
                and has_logits
                and n_total >= 2
            ):
                perm = np.random.default_rng(cfg.runtime.seed).permutation(n_total)
                split_n = max(
                    1, min(int(n_total * cfg.calibration.fit_split), n_total - 1)
                )
                fit_idx, eval_idx = perm[:split_n], perm[split_n:]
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
                fit_idx = np.zeros(0, dtype=int)
                eval_idx = np.arange(n_total)

            acc = StreamingPixelCalibrationAccumulator(
                n_bins=cfg.calibration.n_bins, ignore_index=ignore_index
            )
            for idx in eval_idx:
                p = predictions[int(idx)]
                s = samples_list[int(idx)]
                if s.mask is None:
                    continue
                if p.pixel_confidence is None and p.semantic_logits is None:
                    continue
                acc.update(
                    p.semantic_mask,
                    s.mask,
                    pixel_confidence=p.pixel_confidence,
                    semantic_logits=p.semantic_logits,
                )
            p_cal = acc.compute()
            cal_section: dict[str, Any] = {
                **p_cal.to_dict(),
                "ece": p_cal.pixel_ece,
                "reliability_bins": {
                    "counts": p_cal.bin_counts,
                    "confidences": p_cal.bin_confidences,
                    "accuracies": p_cal.bin_accuracies,
                },
            }
            if (
                "temperature_scaling" in cfg.suite.calibration
                and has_logits
                and len(fit_idx) > 0
            ):
                fit_preds = [predictions[int(i)] for i in fit_idx]
                fit_masks = [
                    np.asarray(samples_list[int(i)].mask)
                    for i in fit_idx
                    if samples_list[int(i)].mask is not None
                ]
                temp = fit_pixel_temperature(
                    fit_preds,
                    fit_masks,
                    ignore_index=ignore_index,
                    seed=cfg.runtime.seed,
                )
                scaled_acc = StreamingPixelCalibrationAccumulator(
                    n_bins=cfg.calibration.n_bins, ignore_index=ignore_index
                )
                for idx in eval_idx:
                    p = predictions[int(idx)]
                    s = samples_list[int(idx)]
                    if s.mask is None or p.semantic_logits is None:
                        continue
                    scaled_acc.update(
                        p.semantic_mask,
                        s.mask,
                        semantic_logits=p.semantic_logits,
                        temperature=temp,
                    )
                after_cal = scaled_acc.compute()
                cal_section["temperature_scaling"] = {
                    "temperature": temp,
                    "fit_size": int(len(fit_idx)),
                    "eval_size": int(len(eval_idx)),
                    "before_pixel_ece": p_cal.pixel_ece,
                    "after_pixel_ece": after_cal.pixel_ece,
                    "after_pixel_nll": after_cal.pixel_nll,
                }
            ctx.sections["calibration"] = cal_section
            ctx.summary["pixel_ece"] = p_cal.pixel_ece
            ctx.write_metric_file("calibration.json", cal_section)
            if ctx.allow_plots and p_cal.n_pixels > 0:
                rel_path = save_reliability_diagram(
                    cal_section["reliability_bins"],
                    ctx.plots_dir / "reliability_diagram.png",
                    title="Segmentation Pixel Reliability Diagram",
                )
                ctx.artifacts["reliability_diagram"] = ctx.rel_path(rel_path)

        # Segmentation abstention (pixel confidence thresholding)
        if cfg.suite.abstention and len(samples_list) > 0:
            abs_section = compute_segmentation_abstention(
                predictions,
                samples_list,
                threshold=cfg.suite.abstention_threshold,
                ignore_index=ignore_index,
            )
            ctx.sections["abstention"] = abs_section
            ctx.summary["abstention_coverage"] = abs_section["coverage"]
            ctx.summary["abstention_selective_miou"] = abs_section["selective_miou"]
            ctx.write_metric_file("abstention.json", abs_section)

        # Segmentation OOD / anomaly scoring + pixel uncertainty heatmaps
        if cfg.suite.ood and (ood_samples is not None or cfg.ood_dataset is not None):
            if ood_samples is not None:
                ood_inputs = list(ood_samples)
                ood_root_label = "in_memory"
                ood_bs = cfg.dataset.batch_size
            else:
                assert cfg.ood_dataset is not None
                ood_paths = list_image_paths(cfg.ood_dataset.root)
                ood_inputs = [
                    SegmentationInput(
                        sample_id=p.name,
                        image=None,
                        mask=None,
                        ignore_index=ignore_index,
                        metadata={"image_path": str(p)},
                    )
                    for p in ood_paths
                ]
                ood_root_label = cfg.ood_dataset.root
                ood_bs = cfg.ood_dataset.batch_size
            ood_fp = dataset_fingerprint(ood_inputs)
            ood_proto = DatasetSplitProtocol(
                root=ood_root_label,
                split="all",
                size=len(ood_inputs),
                fingerprint=ood_fp,
            )
            ood_preds = run_segmentation_inference(
                adapter, ood_inputs, batch_size=ood_bs
            )
            ood_section: dict[str, Any] = {}
            for method_name in cfg.suite.ood:
                if method_name not in ("msp", "energy", "max_logit", "entropy"):
                    ood_section[method_name] = {
                        "skipped": True,
                        "reason": f"unsupported segmentation OOD method: {method_name}",
                    }
                    continue
                try:
                    ood_res = compute_segmentation_ood(
                        predictions,
                        ood_preds,
                        method=method_name,  # type: ignore[arg-type]
                    )
                    ood_section[method_name] = ood_res
                    if ctx.allow_plots:
                        id_s = np.array(
                            [
                                float(
                                    pixel_uncertainty_map(
                                        p.semantic_logits,
                                        method=method_name,  # type: ignore[arg-type]
                                    ).mean()
                                )
                                if p.semantic_logits is not None
                                else float(np.asarray(p.pixel_confidence).mean())
                                for p in predictions
                            ]
                        )
                        ood_s = np.array(
                            [
                                float(
                                    pixel_uncertainty_map(
                                        p.semantic_logits,
                                        method=method_name,  # type: ignore[arg-type]
                                    ).mean()
                                )
                                if p.semantic_logits is not None
                                else float(np.asarray(p.pixel_confidence).mean())
                                for p in ood_preds
                            ]
                        )
                        plot_p = save_ood_histogram(
                            id_s,
                            ood_s,
                            ctx.plots_dir / f"ood_scores_{method_name}.png",
                            f"Segmentation {method_name.upper()} OOD",
                        )
                        ctx.artifacts[f"ood_scores_{method_name}"] = ctx.rel_path(
                            plot_p
                        )
                except Exception as exc:  # noqa: BLE001
                    ood_section[method_name] = {
                        "skipped": True,
                        "reason": str(exc),
                    }
            if ctx.allow_visuals:
                unc_dir = ctx.out_dir / "artifacts" / "uncertainty"
                unc_dir.mkdir(parents=True, exist_ok=True)
                for sample_in, pred_out in list(
                    zip(ood_inputs, ood_preds, strict=False)
                )[: min(4, len(ood_inputs))]:
                    if pred_out.semantic_logits is not None:
                        unc_map = -pixel_uncertainty_map(
                            pred_out.semantic_logits, method="entropy"
                        )
                    elif pred_out.pixel_confidence is not None:
                        unc_map = 1.0 - np.asarray(pred_out.pixel_confidence)
                    else:
                        continue
                    ov = overlay_heatmap(open_sample_image(sample_in), unc_map)
                    out_p = unc_dir / f"{_stem(sample_in.sample_id)}_uncertainty.png"
                    ov.save(out_p)
                    ctx.artifacts[f"uncertainty_ood_{sample_in.sample_id}"] = (
                        ctx.rel_path(out_p)
                    )
            ctx.sections["ood"] = ood_section
            ctx.write_metric_file("ood.json", ood_section)

        # Slice & failure analysis (segmentation: per-class + boundary vs interior)
        if len(samples_list) > 0:
            slices_section = compute_segmentation_slices(
                predictions,
                samples_list,
                class_names=seg_class_names,
                ignore_index=ignore_index,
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
                    card_path = (
                        ctx.failures_dir
                        / f"failure_{rank:02d}_{_stem(sample_item.sample_id)}.png"
                    )
                    save_segmentation_overlay(
                        open_sample_image(sample_item),
                        pred_item.semantic_mask,
                        card_path,
                        target=sample_item.mask,
                        ignore_index=ignore_index,
                    )
                    rel = ctx.rel_path(card_path)
                    ctx.artifacts[f"failure_{rank:02d}_{sample_item.sample_id}"] = rel
                    failure_gallery.append({**item_info, "image_path": rel})
            slices_section["failure_gallery"] = failure_gallery
            ctx.sections["slices"] = slices_section
            ctx.write_metric_file("slices.json", slices_section)
            bvi = slices_section["boundary_vs_interior"]
            ctx.summary["boundary_miou"] = float(bvi["boundary_miou"])
            ctx.summary["interior_miou"] = float(bvi["interior_miou"])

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


def _stem(value: str) -> str:
    """Filesystem-safe sample id without a trailing image extension."""
    stem = Path(value).stem
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in stem)


def _check_mask_shapes(
    samples: list[SegmentationInput], predictions: list[Any]
) -> None:
    for sample, prediction in zip(samples, predictions, strict=True):
        if sample.mask is None:
            raise ValueError(f"Sample {sample.sample_id} has no target mask")
        if prediction.semantic_mask.shape != sample.mask.shape:
            raise ValueError(
                f"Predicted mask shape {prediction.semantic_mask.shape} does not "
                f"match target {sample.mask.shape} for {sample.sample_id}"
            )


def _metrics(samples: list[SegmentationInput], predictions: list[Any]) -> Any:
    ignore_index = samples[0].ignore_index if samples else 255
    return compute_segmentation_metrics(
        [prediction.semantic_mask for prediction in predictions],
        [np.asarray(sample.mask) for sample in samples],
        ignore_index=ignore_index,
    )


def _run_mask_attribution(
    *,
    adapter: Any,
    samples: list[SegmentationInput],
    predictions: list[Any],
    methods: list[str],
    out_dir: Path,
    limit: int,
    budget: str = "expensive",
    target_layer: str | None = None,
    save_arrays: bool = True,
) -> dict[str, Any]:
    """Explain the foreground class region of each predicted mask."""
    from vision_trust.reporting.artifacts import save_region_attribution_artifacts

    records: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    errors: dict[str, str] = {}

    model_obj = getattr(adapter, "model", None)
    prepare_fn = getattr(adapter, "_prepare", None)
    if model_obj is None or not callable(prepare_fn):
        for m in methods:
            skipped[m] = "adapter does not expose a PyTorch model and _prepare()"
        return {"records": records, "n": 0, "skipped": skipped}

    from vision_trust.methods.region_attribution import (
        MaskGradCAM,
        MaskGuidedGradCAM,
        MaskOcclusionAttribution,
    )

    builders: dict[str, Any] = {
        "mask_guided_grad_cam": lambda: MaskGuidedGradCAM(target_layer=target_layer),
        "mask_grad_cam": lambda: MaskGradCAM(target_layer=target_layer),
        "mask_occlusion": lambda: MaskOcclusionAttribution(patch_size=32, stride=16),
    }

    for method_name in methods:
        builder = builders.get(method_name)
        if builder is None:
            skipped[method_name] = (
                "not a mask-attribution method for segmentation; "
                f"available: {', '.join(sorted(builders))}"
            )
            continue
        cost = _MASK_ATTR_COST.get(method_name, "expensive")
        if not within_budget(cost, budget):
            skipped[method_name] = f"cost exceeds budget '{budget}'"
            continue

        method_results, method_images, method_regions = [], [], []
        for sample, prediction in list(zip(samples, predictions, strict=False))[:limit]:
            mask = np.asarray(prediction.semantic_mask)
            present = [int(v) for v in np.unique(mask) if int(v) != 0]
            if not present:
                continue
            counts = {v: int((mask == v).sum()) for v in present}
            class_id = max(counts, key=lambda c: counts[c])
            pil_img = open_sample_image(sample)
            batch = prepare_fn(sample).unsqueeze(0)
            try:
                result = builder().explain(model_obj, batch, class_id, sample.sample_id)
            except Exception as exc:  # noqa: BLE001 - record, never crash a run
                errors[method_name] = f"{type(exc).__name__}: {exc}"
                break
            method_results.append(result)
            method_images.append(pil_img)
            # Binary mask of ONLY the explained class so cyan outlines mark that class.
            method_regions.append((mask == class_id).astype(np.uint8))

        if method_results:
            saved = save_region_attribution_artifacts(
                method_results,
                method_images,
                out_dir / method_name,
                region_masks=method_regions,
                save_arrays=save_arrays,
            )
            for record, res, r_mask in zip(
                saved, method_results, method_regions, strict=True
            ):
                attr_map = res.attribution
                if attr_map.shape != r_mask.shape:
                    attr_pil = Image.fromarray(
                        np.asarray(attr_map, dtype=np.float32), mode="F"
                    ).resize(
                        (r_mask.shape[1], r_mask.shape[0]),
                        resample=Image.Resampling.BILINEAR,
                    )
                    attr_map = np.asarray(attr_pil, dtype=np.float32)
                record["energy_in_region"] = energy_in_region(attr_map, mask=r_mask)
                record["pointing_game_hit"] = pointing_game(attr_map, mask=r_mask)
            records.extend(saved)

    section: dict[str, Any] = {"records": records, "n": len(records)}
    scored = [r for r in records if "energy_in_region" in r]
    if scored:
        section["faithfulness"] = {
            "mean_energy_in_region": float(
                np.mean([r["energy_in_region"] for r in scored])
            ),
            "pointing_game_accuracy": float(
                np.mean([float(r["pointing_game_hit"]) for r in scored])
            ),
            "n": len(scored),
        }
    if skipped:
        section["skipped"] = skipped
    if errors:
        section["errors"] = errors
    return section
