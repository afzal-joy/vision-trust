"""High-level evaluator for classification trust evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vision_trust.adapters.base import ClassifierAdapter
from vision_trust.config import EvaluationConfig
from vision_trust.core.capabilities import require_support
from vision_trust.core.protocol import (
    DatasetSplitProtocol,
    EvaluationProtocol,
    dataset_fingerprint,
)
from vision_trust.core.seeds import set_seed
from vision_trust.core.types import ClassificationInput
from vision_trust.data._image_io import open_sample_image
from vision_trust.data.image_folder import load_image_folder
from vision_trust.methods.geometric import GEOMETRIC_NAMES, apply_geometric
from vision_trust.methods.robustness import (
    CORRUPTIONS,
    PERTURBATIONS,
    apply_corruption,
)
from vision_trust.metrics.abstention import (
    selective_prediction_curve,
    threshold_abstention,
)
from vision_trust.metrics.calibration import (
    compute_adaptive_ece,
    compute_calibration_metrics,
    compute_classwise_ece,
)
from vision_trust.metrics.ood import (
    compute_ood_metrics,
    energy_scores,
    msp_scores,
)
from vision_trust.metrics.robustness import (
    agreement_rate,
    compute_robustness_metrics,
)
from vision_trust.metrics.slices import compute_classification_slices
from vision_trust.metrics.uncertainty import (
    bootstrap_estimate,
    proportion_estimate,
)
from vision_trust.reporting.artifacts import (
    _safe_name,
    save_attribution_artifacts,
    save_classification_failure_card,
)
from vision_trust.reporting.plots import (
    save_corruption_plot,
    save_ood_histogram,
    save_reliability_diagram,
)
from vision_trust.reporting.report import TrustReport
from vision_trust.runner.base import RunContext, resolve_device
from vision_trust.runner.classification import run_classification_inference
from vision_trust.runner.robustness_suite import sample_corruption_seed

# Declared costs used for budget filtering. Expense class, not a runtime promise.
_ATTRIBUTION_COST: dict[str, str] = {
    "saliency": "cheap",
    "grad_cam": "cheap",
    "guided_backprop": "cheap",
    "token_grad_cam": "cheap",
    "attention_rollout": "cheap",
    "integrated_gradients": "moderate",
    "grad_cam_pp": "moderate",
    "batched_occlusion": "moderate",
    "occlusion": "expensive",
    "score_cam": "expensive",
}


class TrustEvaluator:
    """Run a classification trust evaluation and produce a report."""

    def __init__(self, config: EvaluationConfig) -> None:
        self.config = config

    def evaluate(
        self,
        *,
        model: Any = None,
        transform: Any = None,
        class_names: list[str] | None = None,
        target_layer: str | None = None,
        adapter: ClassifierAdapter | None = None,
        samples: Sequence[ClassificationInput] | None = None,
        ood_samples: Sequence[ClassificationInput] | None = None,
    ) -> TrustReport:
        from vision_trust.core.cost import within_budget
        from vision_trust.methods.conformal import SplitConformalClassifier
        from vision_trust.methods.ood import (
            KNNDetector,
            feature_norm_scores,
            fit_mahalanobis,
            mahalanobis_scores,
            max_logit_scores,
            odin_preprocess,
            odin_scores,
        )

        cfg = self.config
        set_seed(cfg.runtime.seed)
        for capability in cfg.suite.calibration:
            require_support(capability, cfg.task)
        for capability in cfg.suite.ood:
            require_support(capability, cfg.task)
        for capability in cfg.suite.attribution:
            require_support(capability, cfg.task)
        if cfg.suite.geometric:
            require_support("geometric", cfg.task)

        device = resolve_device(cfg.runtime.device)
        if adapter is None:
            if model is None:
                raise ValueError("Either model or adapter must be provided")
            from vision_trust.adapters.torch_classifier import TorchClassifierAdapter

            adapter = TorchClassifierAdapter(
                model=model,
                transform=transform,
                class_names=class_names or cfg.model.class_names,
                device=device,
                embedding_hook=cfg.model.embedding_hook,
            )
        elif not isinstance(adapter, ClassifierAdapter):
            raise TypeError("TrustEvaluator requires a ClassifierAdapter")

        model_obj = getattr(adapter, "model", model)
        adapter_transform = getattr(adapter, "transform", transform)
        adapter_processor = getattr(adapter, "processor", None)

        dataset = (
            list(samples)
            if samples is not None
            else load_image_folder(cfg.dataset.root, limit=None, lazy=True)
        )
        dataset_label = (
            cfg.dataset.root if samples is None else (cfg.dataset.root or "in_memory")
        )
        dataset_fp = dataset_fingerprint(dataset)
        ctx = RunContext.create(
            config=cfg,
            device=str(getattr(adapter, "device", device)),
            model=model_obj,
            adapter_name=adapter.name,
            dataset_name=dataset_label,
            size=len(dataset),
            dataset_fingerprint_value=dataset_fp,
        )

        try:
            predictions = run_classification_inference(
                adapter, dataset, batch_size=cfg.dataset.batch_size
            )
            ctx.manifest.size = len(predictions)

            probs = np.array([p.probs for p in predictions], dtype=float)
            has_logits = bool(predictions) and all(
                p.logits is not None for p in predictions
            )
            logits = (
                np.array([p.logits for p in predictions], dtype=float)
                if has_logits
                else np.empty((0, 0), dtype=float)
            )
            targets = np.array(
                [
                    int(item.target) if item.target is not None else -1
                    for item in dataset
                ],
                dtype=int,
            )
            labeled_mask = targets >= 0
            if not np.any(labeled_mask):
                raise ValueError(
                    "TrustEvaluator requires at least one labeled sample "
                    "(all targets are None or < 0)"
                )

            fit_idx, eval_idx = _stratified_split_indices(
                targets,
                cfg.calibration.fit_split,
                seed=cfg.runtime.seed,
                labeled_mask=labeled_mask,
            )

            protocol = EvaluationProtocol(
                id_dataset=DatasetSplitProtocol(
                    root=dataset_label,
                    split="all",
                    size=len(predictions),
                    fingerprint=dataset_fp,
                ),
                ood_dataset=(
                    DatasetSplitProtocol(
                        root=(
                            "in_memory"
                            if ood_samples is not None
                            else (
                                cfg.ood_dataset.root
                                if cfg.ood_dataset is not None
                                else ""
                            )
                        ),
                        split="all",
                        size=len(ood_samples) if ood_samples is not None else 0,
                        fingerprint="unknown",
                    )
                    if (ood_samples is not None or cfg.ood_dataset is not None)
                    else None
                ),
                calibration_fit={
                    "source": "id_dataset",
                    "selection": "stratified",
                    "size": int(len(fit_idx)),
                    "seed": cfg.runtime.seed,
                },
                calibration_eval={
                    "source": "id_dataset",
                    "selection": "stratified",
                    "size": int(len(eval_idx)),
                    "seed": cfg.runtime.seed,
                },
                seed=cfg.runtime.seed,
            )

            ctx.summary["n_samples"] = len(predictions)
            ctx.summary["n_classes"] = probs.shape[1] if len(probs) else 0

            if ctx.allow_predictions:
                pred_path = ctx.predictions_dir / "classification_predictions.jsonl"
                import json

                with pred_path.open("w", encoding="utf-8") as f:
                    for item, p in zip(dataset, predictions, strict=False):
                        f.write(
                            json.dumps(
                                {
                                    "sample_id": p.sample_id,
                                    "probs": p.probs,
                                    "pred_label": p.pred_label,
                                    "confidence": p.confidence,
                                    "target": item.target,
                                },
                                default=str,
                            )
                            + "\n"
                        )
                ctx.artifacts["predictions"] = ctx.rel_path(pred_path)
            elif cfg.runtime.save_predictions:
                ctx.summary["predictions_saved"] = False

            # Calibration
            cal_methods = set(cfg.suite.calibration)
            if (not cal_methods or cal_methods) and len(eval_idx) > 0:
                eval_probs = probs[eval_idx]
                eval_targets = targets[eval_idx]
                cal = compute_calibration_metrics(
                    eval_probs, eval_targets, n_bins=cfg.calibration.n_bins
                )
                eval_preds = np.argmax(eval_probs, axis=1)
                eval_correct = (eval_preds == eval_targets).astype(float)
                accuracy_estimate = proportion_estimate(
                    int(eval_correct.sum()),
                    len(eval_correct),
                    level=cfg.runtime.ci_level,
                    label="accuracy",
                )
                ece_estimate = bootstrap_estimate(
                    lambda idx: (
                        compute_calibration_metrics(
                            eval_probs[idx],
                            eval_targets[idx],
                            n_bins=cfg.calibration.n_bins,
                        ).ece
                    ),
                    np.arange(len(eval_correct)),
                    n_resamples=cfg.runtime.bootstrap_resamples,
                    level=cfg.runtime.ci_level,
                    seed=cfg.runtime.seed,
                    method="bootstrap-percentile",
                    notes=["statistic: ECE (binned calibration error)"],
                )

                cal_section: dict[str, Any] = {
                    "ece": cal.ece,
                    "mce": cal.mce,
                    "brier": cal.brier,
                    "nll": cal.nll,
                    "accuracy": cal.accuracy,
                    "avg_confidence": cal.avg_confidence,
                    "fit_size": int(len(fit_idx)),
                    "eval_size": int(len(eval_idx)),
                    "n_unlabeled_excluded": int((~labeled_mask).sum()),
                    "estimates": {
                        "accuracy": accuracy_estimate.to_dict(),
                        "ece": ece_estimate.to_dict(),
                    },
                    "reliability_bins": {
                        "counts": cal.bin_counts,
                        "confidences": cal.bin_confidences,
                        "accuracies": cal.bin_accuracies,
                    },
                }

                if "adaptive_ece" in cal_methods or "ace" in cal_methods:
                    ace_val = compute_adaptive_ece(
                        eval_probs, eval_targets, n_bins=cfg.calibration.n_bins
                    )
                    cal_section["adaptive_ece"] = ace_val
                    cal_section["ace"] = ace_val

                if "classwise_ece" in cal_methods:
                    cw = compute_classwise_ece(
                        eval_probs, eval_targets, n_bins=cfg.calibration.n_bins
                    )
                    cal_section["classwise_ece"] = {str(k): v for k, v in cw.items()}
                    cal_section["mean_classwise_ece"] = (
                        float(np.mean(list(cw.values()))) if cw else 0.0
                    )

                if (
                    "temperature_scaling" in cal_methods
                    and has_logits
                    and len(fit_idx) > 0
                ):
                    from vision_trust.methods.calibration import TemperatureScaler

                    scaler = TemperatureScaler()
                    fit = scaler.fit(logits[fit_idx], targets[fit_idx])
                    scaled_logits = scaler.transform_logits(logits[eval_idx])
                    scaled_probs = TemperatureScaler.logits_to_probs(scaled_logits)
                    scaled_cal = compute_calibration_metrics(
                        scaled_probs, eval_targets, n_bins=cfg.calibration.n_bins
                    )
                    cal_section["temperature_scaling"] = {
                        "temperature": fit.temperature,
                        "fit_split": cfg.calibration.fit_split,
                        "fit_size": int(len(fit_idx)),
                        "eval_size": int(len(eval_idx)),
                        "before_ece": cal.ece,
                        "after_ece": scaled_cal.ece,
                        "after_nll": scaled_cal.nll,
                    }

                if "isotonic" in cal_methods and len(fit_idx) > 0:
                    from vision_trust.methods.calibration import IsotonicCalibrator

                    iso = IsotonicCalibrator()
                    iso.fit(probs[fit_idx], targets[fit_idx])
                    iso_probs = iso.transform(eval_probs)
                    iso_cal = compute_calibration_metrics(
                        iso_probs, eval_targets, n_bins=cfg.calibration.n_bins
                    )
                    cal_section["isotonic"] = {
                        "fit_split": cfg.calibration.fit_split,
                        "fit_size": int(len(fit_idx)),
                        "eval_size": int(len(eval_idx)),
                        "before_ece": cal.ece,
                        "after_ece": iso_cal.ece,
                        "after_nll": iso_cal.nll,
                    }

                if "conformal" in cal_methods and len(fit_idx) > 0:
                    conformal = SplitConformalClassifier(
                        alpha=0.1, score="lac", seed=cfg.runtime.seed
                    )
                    conformal.fit(probs[fit_idx], targets[fit_idx])
                    conf_metrics = conformal.evaluate(eval_probs, eval_targets)
                    cal_section["conformal"] = conf_metrics.to_dict()
                    ctx.summary["conformal_coverage"] = conf_metrics.empirical_coverage
                    ctx.summary["conformal_avg_set_size"] = conf_metrics.avg_set_size

                ctx.sections["calibration"] = cal_section
                ctx.summary["accuracy"] = cal.accuracy
                ctx.summary["ece"] = cal.ece
                ctx.summary["estimates"] = {
                    "accuracy": accuracy_estimate.to_dict(),
                    "ece": ece_estimate.to_dict(),
                }
                if ctx.allow_plots:
                    rel_path = save_reliability_diagram(
                        cal_section["reliability_bins"],
                        ctx.plots_dir / "reliability_diagram.png",
                    )
                    ctx.artifacts["reliability_diagram"] = ctx.rel_path(rel_path)
                ctx.write_metric_file("calibration.json", cal_section)

            # OOD
            if cfg.suite.ood and (
                ood_samples is not None or cfg.ood_dataset is not None
            ):
                if ood_samples is not None:
                    ood_inputs = list(ood_samples)
                    ood_root_label = "in_memory"
                    ood_bs = cfg.dataset.batch_size
                else:
                    assert cfg.ood_dataset is not None
                    ood_inputs = load_image_folder(cfg.ood_dataset.root, lazy=True)
                    ood_root_label = cfg.ood_dataset.root
                    ood_bs = cfg.ood_dataset.batch_size
                ood_fp = dataset_fingerprint(ood_inputs)
                protocol.ood_dataset = DatasetSplitProtocol(
                    root=ood_root_label,
                    split="all",
                    size=len(ood_inputs),
                    fingerprint=ood_fp,
                )
                ood_preds = run_classification_inference(
                    adapter, ood_inputs, batch_size=ood_bs
                )
                ood_probs = np.array([p.probs for p in ood_preds], dtype=float)
                ood_has_logits = bool(ood_preds) and all(
                    p.logits is not None for p in ood_preds
                )
                ood_logits = (
                    np.array([p.logits for p in ood_preds], dtype=float)
                    if ood_has_logits
                    else np.empty((0, 0), dtype=float)
                )
                id_embeddings = [p.embedding for p in predictions]
                ood_embeddings = [p.embedding for p in ood_preds]
                has_embeddings = all(e is not None for e in id_embeddings) and all(
                    e is not None for e in ood_embeddings
                )
                id_eval_idx = eval_idx if len(eval_idx) > 0 else np.arange(len(probs))

                ood_section: dict[str, Any] = {}

                def _record_ood(
                    method_key: str,
                    id_s: np.ndarray,
                    ood_s: np.ndarray,
                    title: str,
                    extra: dict[str, Any] | None = None,
                ) -> None:
                    metrics = compute_ood_metrics(id_s, ood_s)
                    payload: dict[str, Any] = {**metrics.__dict__}
                    if extra:
                        payload.update(extra)
                    ood_section[method_key] = payload
                    if ctx.allow_plots:
                        plot_path = save_ood_histogram(
                            id_s,
                            ood_s,
                            ctx.plots_dir / f"ood_scores_{method_key}.png",
                            title,
                        )
                        ctx.artifacts[f"ood_scores_{method_key}"] = ctx.rel_path(
                            plot_path
                        )

                if "msp" in cfg.suite.ood:
                    _record_ood(
                        "msp",
                        msp_scores(probs[id_eval_idx]),
                        msp_scores(ood_probs),
                        "MSP OOD Scores",
                    )

                if "energy" in cfg.suite.ood:
                    if has_logits and ood_has_logits:
                        _record_ood(
                            "energy",
                            energy_scores(logits[id_eval_idx]),
                            energy_scores(ood_logits),
                            "Energy OOD Scores",
                        )
                    else:
                        ood_section["energy"] = {
                            "skipped": True,
                            "reason": "Logits not available from adapter",
                        }

                if "max_logit" in cfg.suite.ood:
                    if has_logits and ood_has_logits:
                        _record_ood(
                            "max_logit",
                            max_logit_scores(logits[id_eval_idx]),
                            max_logit_scores(ood_logits),
                            "Max-Logit OOD Scores",
                        )
                    else:
                        ood_section["max_logit"] = {
                            "skipped": True,
                            "reason": "Logits not available from adapter",
                        }

                if "feature_norm" in cfg.suite.ood:
                    if has_embeddings:
                        id_emb = np.array(id_embeddings, dtype=float)
                        ood_emb = np.array(ood_embeddings, dtype=float)
                        _record_ood(
                            "feature_norm",
                            feature_norm_scores(id_emb[id_eval_idx]),
                            feature_norm_scores(ood_emb),
                            "Feature-Norm OOD Scores",
                        )
                    else:
                        ood_section["feature_norm"] = {
                            "skipped": True,
                            "reason": (
                                "Embeddings not available from adapter/model hook"
                            ),
                        }

                if "mahalanobis" in cfg.suite.ood:
                    if has_embeddings and len(fit_idx) >= 2:
                        id_emb = np.array(id_embeddings, dtype=float)
                        ood_emb = np.array(ood_embeddings, dtype=float)
                        states = fit_mahalanobis(id_emb[fit_idx], targets[fit_idx])
                        _record_ood(
                            "mahalanobis",
                            mahalanobis_scores(id_emb[id_eval_idx], states),
                            mahalanobis_scores(ood_emb, states),
                            "Mahalanobis OOD Scores",
                            extra={
                                "fit_size": int(len(fit_idx)),
                                "eval_size": int(len(id_eval_idx)),
                            },
                        )
                    else:
                        ood_section["mahalanobis"] = {
                            "skipped": True,
                            "reason": "Embeddings or labeled fit split not available",
                        }

                if "knn" in cfg.suite.ood:
                    if has_embeddings and len(fit_idx) >= 1:
                        id_emb = np.array(id_embeddings, dtype=float)
                        ood_emb = np.array(ood_embeddings, dtype=float)
                        knn = KNNDetector(k=min(10, len(fit_idx)), normalize=True)
                        knn.fit(id_emb[fit_idx])
                        _record_ood(
                            "knn",
                            knn.score(id_emb[id_eval_idx]),
                            knn.score(ood_emb),
                            "KNN OOD Scores",
                            extra={
                                "k": knn.k,
                                "fit_size": int(len(fit_idx)),
                                "eval_size": int(len(id_eval_idx)),
                            },
                        )
                    else:
                        ood_section["knn"] = {
                            "skipped": True,
                            "reason": "Embeddings or fit split not available",
                        }

                if "odin" in cfg.suite.ood:
                    import torch
                    from torch import nn

                    if isinstance(model_obj, nn.Module):
                        eval_samples = [dataset[int(i)] for i in id_eval_idx]
                        id_odin = _batched_odin_scores(
                            model_obj,
                            adapter_transform,
                            eval_samples,
                            device=str(getattr(adapter, "device", device)),
                            batch_size=cfg.dataset.batch_size,
                            odin_fn=odin_scores,
                        )
                        ood_odin = _batched_odin_scores(
                            model_obj,
                            adapter_transform,
                            ood_inputs,
                            device=str(getattr(adapter, "device", device)),
                            batch_size=ood_bs,
                            odin_fn=odin_scores,
                        )
                        _record_ood(
                            "odin",
                            id_odin,
                            ood_odin,
                            "ODIN OOD Scores",
                            extra={"input_perturbation": True},
                        )
                    elif has_logits and ood_has_logits:
                        _record_ood(
                            "odin",
                            odin_preprocess(logits[id_eval_idx]),
                            odin_preprocess(ood_logits),
                            "ODIN (Temp-Scaled MSP) OOD Scores",
                            extra={
                                "input_perturbation": False,
                                "caveat": (
                                    "Model is not nn.Module; "
                                    "temperature-scaled MSP only"
                                ),
                            },
                        )
                    else:
                        ood_section["odin"] = {
                            "skipped": True,
                            "reason": "ODIN requires an nn.Module or logits",
                        }

                ctx.sections["ood"] = ood_section
                ctx.write_metric_file("ood.json", ood_section)

            # Abstention
            if cfg.suite.abstention and len(eval_idx) > 0:
                eval_probs = probs[eval_idx]
                eval_targets = targets[eval_idx]
                scores = msp_scores(eval_probs)
                pred_labels = np.argmax(eval_probs, axis=1)
                correct = pred_labels == eval_targets
                abstention = threshold_abstention(
                    scores=scores,
                    correct=correct,
                    threshold=cfg.suite.abstention_threshold,
                )
                curve = selective_prediction_curve(scores=scores, correct=correct)
                abstention_section = {
                    "threshold": abstention.threshold,
                    "coverage": abstention.coverage,
                    "selective_risk": abstention.selective_risk,
                    "selective_accuracy": abstention.selective_accuracy,
                    "n": int(len(eval_idx)),
                    "curve": curve,
                }
                ctx.sections["abstention"] = abstention_section
                ctx.summary["abstention_coverage"] = abstention.coverage
                ctx.summary["abstention_selective_risk"] = abstention.selective_risk
                ctx.write_metric_file("abstention.json", abstention_section)

            # Robustness (corruptions + stability)
            if cfg.suite.robustness:
                clean_correct = 0
                clean_total = 0
                for item, pred in zip(dataset, predictions, strict=False):
                    if item.target is None or int(item.target) < 0:
                        continue
                    clean_total += 1
                    clean_correct += int(pred.pred_label == item.target)
                clean_acc = clean_correct / max(clean_total, 1)

                corruption_acc: dict[str, dict[int, float]] = {}
                for corr_name in cfg.suite.robustness:
                    if corr_name not in CORRUPTIONS:
                        raise KeyError(f"Unknown corruption: {corr_name}")
                    corruption_acc[corr_name] = {}
                    for severity in [1, 2, 3, 4, 5]:
                        corr_inputs: list[ClassificationInput] = []
                        for item in dataset:
                            pil_img = open_sample_image(item)
                            corr_img = apply_corruption(
                                pil_img,
                                corr_name,
                                severity,
                                seed=sample_corruption_seed(
                                    cfg.runtime.seed,
                                    corr_name,
                                    severity,
                                    item.sample_id,
                                ),
                            )
                            corr_inputs.append(
                                ClassificationInput(
                                    sample_id=item.sample_id,
                                    image=corr_img,
                                    target=item.target,
                                    metadata=item.metadata,
                                )
                            )
                        corr_preds = run_classification_inference(
                            adapter, corr_inputs, batch_size=cfg.dataset.batch_size
                        )
                        correct_cnt = sum(
                            int(p.pred_label == i.target)
                            for p, i in zip(corr_preds, corr_inputs, strict=False)
                            if i.target is not None and int(i.target) >= 0
                        )
                        corruption_acc[corr_name][severity] = correct_cnt / max(
                            clean_total, 1
                        )
                rob = compute_robustness_metrics(clean_acc, corruption_acc)
                rob_section: dict[str, Any] = {
                    "clean_accuracy": rob.clean_accuracy,
                    "mean_corruption_accuracy": rob.mean_corruption_accuracy,
                    "relative_drop": rob.relative_drop,
                    "relative_drop_ratio": rob.relative_drop_ratio,
                    "by_corruption": rob.corrupted_accuracy,
                }

                # Stratified subset for perturbation stability checks.
                stab_indices = _stratified_sample_indices(
                    targets, limit=10, seed=cfg.runtime.seed
                )
                sample_inputs = [dataset[i] for i in stab_indices]
                clean_labels = [predictions[i].pred_label for i in stab_indices]
                stability: dict[str, float] = {}
                for name, perturb in PERTURBATIONS.items():
                    perturbed_inputs = [
                        ClassificationInput(
                            sample_id=item.sample_id,
                            image=perturb(open_sample_image(item)),
                            target=item.target,
                            metadata=item.metadata,
                        )
                        for item in sample_inputs
                    ]
                    perturbed_preds = run_classification_inference(
                        adapter,
                        perturbed_inputs,
                        batch_size=cfg.dataset.batch_size,
                    )
                    stability[name] = agreement_rate(
                        clean_labels,
                        [p.pred_label for p in perturbed_preds],
                    )
                rob_section["perturbation_stability"] = stability

                ctx.sections["robustness"] = rob_section
                ctx.summary["mean_corruption_accuracy"] = rob.mean_corruption_accuracy
                if ctx.allow_plots:
                    corr_plot = save_corruption_plot(
                        rob.corrupted_accuracy,
                        ctx.plots_dir / "corruption_accuracy.png",
                    )
                    ctx.artifacts["corruption_accuracy"] = ctx.rel_path(corr_plot)
                ctx.write_metric_file("robustness.json", rob_section)

            # Geometric perturbations
            if cfg.suite.geometric:
                clean_correct = 0
                clean_total = 0
                for item, pred in zip(dataset, predictions, strict=False):
                    if item.target is None or int(item.target) < 0:
                        continue
                    clean_total += 1
                    clean_correct += int(pred.pred_label == item.target)
                clean_acc = clean_correct / max(clean_total, 1)

                geo_acc: dict[str, dict[int, float]] = {}
                for geo_name in cfg.suite.geometric:
                    if geo_name not in GEOMETRIC_NAMES:
                        raise KeyError(f"Unknown geometric perturbation: {geo_name}")
                    geo_acc[geo_name] = {}
                    severities = [1] if geo_name == "flip" else [1, 2, 3, 4, 5]
                    for severity in severities:
                        geo_inputs = [
                            ClassificationInput(
                                sample_id=item.sample_id,
                                image=apply_geometric(
                                    open_sample_image(item), geo_name, severity
                                ),
                                target=item.target,
                                metadata=item.metadata,
                            )
                            for item in dataset
                        ]
                        geo_preds = run_classification_inference(
                            adapter, geo_inputs, batch_size=cfg.dataset.batch_size
                        )
                        correct_cnt = sum(
                            int(p.pred_label == i.target)
                            for p, i in zip(geo_preds, geo_inputs, strict=False)
                            if i.target is not None and int(i.target) >= 0
                        )
                        geo_acc[geo_name][severity] = correct_cnt / max(clean_total, 1)
                geo_rob = compute_robustness_metrics(clean_acc, geo_acc)
                geo_section: dict[str, Any] = {
                    "clean_accuracy": geo_rob.clean_accuracy,
                    "mean_geometric_accuracy": geo_rob.mean_corruption_accuracy,
                    "relative_drop": geo_rob.relative_drop,
                    "relative_drop_ratio": geo_rob.relative_drop_ratio,
                    "by_perturbation": geo_rob.corrupted_accuracy,
                }
                ctx.sections["geometric"] = geo_section
                ctx.summary["mean_geometric_accuracy"] = (
                    geo_rob.mean_corruption_accuracy
                )
                if ctx.allow_plots:
                    geo_plot = save_corruption_plot(
                        geo_rob.corrupted_accuracy,
                        ctx.plots_dir / "geometric_accuracy.png",
                        title="Geometric Perturbation Accuracy",
                    )
                    ctx.artifacts["geometric_accuracy"] = ctx.rel_path(geo_plot)
                ctx.write_metric_file("geometric.json", geo_section)

            # Slice & failure analysis (classification)
            slices_section: dict[str, Any] | None = None
            if len(predictions) > 0:
                resolved_names: dict[int, str] | list[str] | None = (
                    cfg.model.class_names
                )
                if resolved_names is None:
                    inferred_names: dict[int, str] = {}
                    for item in dataset:
                        if item.target is not None and int(item.target) >= 0:
                            cname = item.metadata.get("class_name")
                            if cname:
                                inferred_names[int(item.target)] = str(cname)
                    if inferred_names:
                        resolved_names = inferred_names

                slices_section = compute_classification_slices(
                    probs,
                    targets,
                    [item.sample_id for item in dataset],
                    class_names=resolved_names,
                    metadata=[item.metadata for item in dataset],
                    slice_keys=cfg.suite.slice_keys,
                    top_k_failures=cfg.suite.failure_gallery_k,
                    n_bins=cfg.calibration.n_bins,
                    ci_level=cfg.runtime.ci_level,
                )

            # Attribution (seed with worst failure samples, fill with stratified)
            if cfg.suite.attribution and ctx.allow_visuals:
                try:
                    import torch
                    from torch import nn

                    from vision_trust.methods.attribution import (
                        GradCAMAttribution,
                        GradCAMPlusPlusAttribution,
                        GuidedBackpropAttribution,
                        IntegratedGradientsAttribution,
                        OcclusionAttribution,
                        SaliencyAttribution,
                        ScoreCAMAttribution,
                    )
                    from vision_trust.methods.transformer_attribution import (
                        AttentionRolloutAttribution,
                        BatchedOcclusionAttribution,
                        TokenGradCAMAttribution,
                    )
                    from vision_trust.metrics.faithfulness import (
                        deletion_insertion_auc,
                    )

                    if not isinstance(model_obj, nn.Module):
                        raise TypeError("Attribution requires an nn.Module model")
                    sample_limit = cfg.runtime.max_samples_per_method or 10
                    failure_indices: list[int] = []
                    if slices_section is not None:
                        for w in slices_section.get("worst_samples", []):
                            w_idx = int(w["index"])
                            if w_idx not in failure_indices:
                                failure_indices.append(w_idx)
                    attr_indices = list(failure_indices[:sample_limit])
                    if len(attr_indices) < sample_limit:
                        stratified = _stratified_sample_indices(
                            targets, limit=sample_limit, seed=cfg.runtime.seed
                        )
                        for s_idx in stratified:
                            if s_idx not in attr_indices:
                                attr_indices.append(s_idx)
                            if len(attr_indices) >= sample_limit:
                                break
                    imgs = []
                    tgts = []
                    ids = []
                    pil_images: list[Image.Image] = []
                    for idx in attr_indices:
                        item = dataset[idx]
                        pil_img = open_sample_image(item)
                        if adapter_transform is not None:
                            img_t = adapter_transform(pil_img)
                        elif adapter_processor is not None:
                            encoded = adapter_processor(
                                images=pil_img, return_tensors="pt"
                            )
                            pv = (
                                encoded.get("pixel_values")
                                if isinstance(encoded, dict)
                                else getattr(encoded, "pixel_values", None)
                            )
                            img_t = pv[0] if pv is not None else pil_img
                        else:
                            img_t = pil_img
                        if not isinstance(img_t, torch.Tensor):
                            continue
                        imgs.append(img_t)
                        tgts.append(int(item.target) if item.target is not None else 0)
                        ids.append(item.sample_id)
                        pil_images.append(pil_img.convert("RGB"))
                    if not imgs:
                        skipped_attr = {
                            m: {
                                "skipped": True,
                                "reason": (
                                    "Adapter did not produce tensor inputs for "
                                    "attribution"
                                ),
                            }
                            for m in cfg.suite.attribution
                        }
                        ctx.sections["attribution"] = skipped_attr
                        ctx.write_metric_file("attribution.json", skipped_attr)
                    else:
                        batch = torch.stack(imgs).to(ctx.manifest.device)
                        tgt_t = torch.tensor(tgts, device=ctx.manifest.device)
                        attr_results: dict[str, Any] = {}
                        sanity_results: dict[str, Any] = {}
                        faithfulness_results: dict[str, Any] = {}
                        layer = target_layer or cfg.model.target_layer

                        builders: dict[str, Any] = {
                            "saliency": lambda: SaliencyAttribution(),
                            "integrated_gradients": lambda: (
                                IntegratedGradientsAttribution(steps=16)
                            ),
                            "guided_backprop": lambda: GuidedBackpropAttribution(),
                            "occlusion": lambda: OcclusionAttribution(
                                patch_size=max(4, batch.shape[-1] // 4),
                                stride=max(2, batch.shape[-1] // 8),
                            ),
                            "batched_occlusion": lambda: BatchedOcclusionAttribution(
                                patch_size=max(4, batch.shape[-1] // 4),
                                stride=max(2, batch.shape[-1] // 8),
                            ),
                            "token_grad_cam": lambda: TokenGradCAMAttribution(
                                target_layer=layer
                            ),
                            "attention_rollout": lambda: AttentionRolloutAttribution(),
                            "grad_cam": (
                                (lambda: GradCAMAttribution(layer)) if layer else None
                            ),
                            "grad_cam_pp": (
                                (lambda: GradCAMPlusPlusAttribution(layer))
                                if layer
                                else None
                            ),
                            "score_cam": (
                                (lambda: ScoreCAMAttribution(layer, max_channels=8))
                                if layer
                                else None
                            ),
                        }

                        for method_name in cfg.suite.attribution:
                            builder = builders.get(method_name)
                            if builder is None:
                                needs_layer = method_name in {
                                    "grad_cam",
                                    "grad_cam_pp",
                                    "score_cam",
                                }
                                attr_results[method_name] = {
                                    "skipped": True,
                                    "reason": (
                                        "no target_layer provided"
                                        if needs_layer
                                        else f"unknown attribution: {method_name}"
                                    ),
                                }
                                continue
                            cost = _ATTRIBUTION_COST.get(method_name, "expensive")
                            if not within_budget(cost, cfg.runtime.budget):
                                attr_results[method_name] = {
                                    "skipped": True,
                                    "reason": (
                                        f"cost exceeds budget '{cfg.runtime.budget}'"
                                    ),
                                }
                                continue
                            method_inst = builder()
                            try:
                                res = method_inst.explain(model_obj, batch, tgt_t, ids)
                            except Exception as exc:  # noqa: BLE001 - report, do not crash
                                attr_results[method_name] = {
                                    "error": f"{type(exc).__name__}: {exc}"
                                }
                                continue
                            records = save_attribution_artifacts(
                                res,
                                pil_images,
                                ctx.attr_dir,
                                save_arrays=ctx.allow_raw_arrays,
                            )
                            attr_results[method_name] = records
                            for record in records:
                                ctx.artifacts[
                                    f"attribution_{method_name}_{record['sample_id']}"
                                ] = ctx.rel_path(Path(record["overlay"]))

                            # Run model-randomization negative control on cheap/moderate
                            # methods directly on the requested method.
                            if cost in {"cheap", "moderate"}:
                                sanity_results[method_name] = _attribution_sanity(
                                    model_obj,
                                    batch[: min(4, len(batch))],
                                    tgt_t[: min(4, len(tgt_t))],
                                    method_inst,
                                )

                            # Compute deletion & insertion AUC faithfulness.
                            n_faith = min(4, len(batch))
                            if n_faith > 0:
                                f_batch = batch[:n_faith]
                                f_tgts = tgt_t[:n_faith]
                                f_maps = [r.attribution for r in res[:n_faith]]

                                def _score_fn(
                                    x_in: Any,
                                    _tgts: Any = f_tgts,
                                    _m: Any = model_obj,
                                ) -> np.ndarray:
                                    with torch.no_grad():
                                        raw_out = _m(x_in)
                                        if hasattr(raw_out, "logits"):
                                            raw_out = raw_out.logits
                                        elif (
                                            isinstance(raw_out, dict)
                                            and "logits" in raw_out
                                        ):
                                            raw_out = raw_out["logits"]
                                        elif isinstance(raw_out, (tuple, list)):
                                            raw_out = raw_out[0]
                                        out_probs = torch.softmax(raw_out, dim=1)
                                        s = out_probs.gather(
                                            1, _tgts.view(-1, 1)
                                        ).squeeze(1)
                                        arr: np.ndarray = s.detach().cpu().numpy()
                                        return arr

                                del_auc, ins_auc = deletion_insertion_auc(
                                    _score_fn,
                                    f_batch,
                                    f_maps,
                                    steps=8,
                                    baseline=0.0,
                                )
                                faithfulness_results[method_name] = {
                                    "method": method_name,
                                    "deletion_auc": del_auc,
                                    "insertion_auc": ins_auc,
                                    "n_samples": n_faith,
                                    "steps": 8,
                                }

                        ctx.sections["attribution"] = attr_results
                        ctx.write_metric_file("attribution.json", attr_results)
                        if faithfulness_results:
                            ctx.sections["attribution_faithfulness"] = (
                                faithfulness_results
                            )
                            ctx.write_metric_file(
                                "attribution_faithfulness.json", faithfulness_results
                            )

                        if not sanity_results:
                            sanity_results["saliency"] = _attribution_sanity(
                                model_obj,
                                batch[: min(4, len(batch))],
                                tgt_t[: min(4, len(tgt_t))],
                                SaliencyAttribution(),
                            )
                        if "saliency" in sanity_results and len(sanity_results) == 1:
                            ctx.sections["attribution_sanity"] = {
                                "model_randomization": sanity_results["saliency"]
                            }
                        else:
                            ctx.sections["attribution_sanity"] = sanity_results
                except Exception as e:  # noqa: BLE001
                    ctx.sections["attribution"] = {"error": str(e)}

            if slices_section is not None:
                # Lookup attribution overlays by sample_id (prefer CAM/IG).
                overlay_by_sample: dict[str, Path] = {}
                attr_sec = ctx.sections.get("attribution")
                if isinstance(attr_sec, dict):
                    preferred_order = [
                        "grad_cam",
                        "grad_cam_pp",
                        "score_cam",
                        "integrated_gradients",
                        "occlusion",
                        "saliency",
                        "guided_backprop",
                    ]
                    ordered_keys = [k for k in preferred_order if k in attr_sec] + [
                        k for k in attr_sec if k not in preferred_order
                    ]
                    for m_key in ordered_keys:
                        m_records = attr_sec.get(m_key)
                        if isinstance(m_records, list):
                            for rec in m_records:
                                if (
                                    isinstance(rec, dict)
                                    and rec.get("sample_id")
                                    and rec.get("overlay")
                                    and rec["sample_id"] not in overlay_by_sample
                                ):
                                    ov_path = Path(str(rec["overlay"]))
                                    if ov_path.exists():
                                        overlay_by_sample[str(rec["sample_id"])] = (
                                            ov_path
                                        )

                failure_gallery: list[dict[str, Any]] = []
                if ctx.allow_visuals and slices_section.get("worst_samples"):
                    for rank, item_info in enumerate(slices_section["worst_samples"]):
                        idx = int(item_info["index"])
                        sample_item = dataset[idx]
                        stem_id = str(Path(sample_item.sample_id).with_suffix(""))
                        safe_id = _safe_name(stem_id)
                        card_name = f"failure_{rank:02d}_{safe_id}.png"
                        card_path = ctx.failures_dir / card_name
                        ov_img: Image.Image | None = None
                        ov_p = overlay_by_sample.get(sample_item.sample_id)
                        if ov_p is not None and ov_p.exists():
                            with Image.open(ov_p) as opened_ov:
                                ov_img = opened_ov.convert("RGB")
                        save_classification_failure_card(
                            open_sample_image(sample_item),
                            card_path,
                            true_label=str(item_info["true_name"]),
                            pred_label=str(item_info["pred_name"]),
                            confidence=float(item_info["confidence"]),
                            sample_id=sample_item.sample_id,
                            attribution_overlay=ov_img,
                        )
                        rel = ctx.rel_path(card_path)
                        ctx.artifacts[f"failure_{rank:02d}_{sample_item.sample_id}"] = (
                            rel
                        )
                        failure_gallery.append(
                            {
                                **item_info,
                                "image_path": rel,
                                "has_embedded_attribution": ov_img is not None,
                            }
                        )
                slices_section["failure_gallery"] = failure_gallery
                ctx.sections["slices"] = slices_section
                ctx.write_metric_file("slices.json", slices_section)
                hl = slices_section.get("highlights") or {}
                if "worst_class" in hl:
                    ctx.summary["worst_class_accuracy"] = float(
                        hl["worst_class"]["accuracy"]
                    )
                if "high_confidence_error_rate" in hl:
                    ctx.summary["high_confidence_error_rate"] = float(
                        hl["high_confidence_error_rate"]
                    )

            return ctx.finalize(protocol=protocol)
        finally:
            close_fn = getattr(adapter, "close", None)
            if callable(close_fn):
                close_fn()


def _batched_odin_scores(
    model: Any,
    transform: Any,
    samples: list[ClassificationInput],
    *,
    device: str,
    batch_size: int,
    odin_fn: Any,
) -> np.ndarray:
    import torch

    if not samples:
        return np.zeros(0, dtype=float)
    all_scores: list[np.ndarray] = []
    for start in range(0, len(samples), max(1, batch_size)):
        chunk = samples[start : start + max(1, batch_size)]
        tensors: list[torch.Tensor] = []
        for item in chunk:
            img: Any = open_sample_image(item)
            if transform is not None:
                img = transform(img)
            if not isinstance(img, torch.Tensor):
                raise TypeError("ODIN requires tensor inputs after transform")
            tensors.append(img)
        batch = torch.stack(tensors, dim=0).to(device)
        all_scores.append(odin_fn(model, batch))
    return np.concatenate(all_scores)


def _stratified_split_indices(
    targets: np.ndarray,
    fit_split: float,
    *,
    seed: int,
    labeled_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically split indices into stratified (fit_idx, eval_idx)."""
    if labeled_mask is None:
        labeled_mask = np.ones(len(targets), dtype=bool)
    valid_idx = np.where(labeled_mask)[0]
    n_total = len(valid_idx)
    if n_total == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    if n_total == 1:
        return np.empty(0, dtype=int), valid_idx.copy()

    rng = np.random.default_rng(seed)
    fit_parts: list[int] = []
    eval_parts: list[int] = []

    classes = np.unique(targets[valid_idx])
    for cls in classes:
        cls_indices = valid_idx[targets[valid_idx] == cls].copy()
        rng.shuffle(cls_indices)
        if len(cls_indices) == 1:
            eval_parts.append(int(cls_indices[0]))
            continue
        n_fit_cls = max(1, int(round(len(cls_indices) * fit_split)))
        n_fit_cls = min(n_fit_cls, len(cls_indices) - 1)
        fit_parts.extend(int(i) for i in cls_indices[:n_fit_cls])
        eval_parts.extend(int(i) for i in cls_indices[n_fit_cls:])

    if not fit_parts or not eval_parts:
        shuffled = valid_idx.copy()
        rng.shuffle(shuffled)
        n_fit = max(1, min(int(n_total * fit_split), n_total - 1))
        return np.sort(shuffled[:n_fit]), np.sort(shuffled[n_fit:])

    return np.array(sorted(fit_parts), dtype=int), np.array(
        sorted(eval_parts), dtype=int
    )


def _stratified_sample_indices(
    targets: np.ndarray, limit: int, *, seed: int
) -> list[int]:
    """Pick up to `limit` indices spread round-robin across all classes."""
    if len(targets) == 0 or limit <= 0:
        return []
    limit = min(limit, len(targets))
    rng = np.random.default_rng(seed)
    buckets: list[list[int]] = []
    for cls in np.unique(targets):
        cls_idx = np.where(targets == cls)[0].copy()
        rng.shuffle(cls_idx)
        buckets.append([int(i) for i in cls_idx])

    selected: list[int] = []
    pos = 0
    while len(selected) < limit:
        added = False
        for bucket in buckets:
            if pos < len(bucket):
                selected.append(bucket[pos])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        pos += 1
    return sorted(selected)


def _attribution_sanity(
    model: Any,
    batch: Any,
    targets: Any,
    method: Any,
) -> dict[str, Any]:
    """Run the model-randomisation negative control for one attribution method."""
    from vision_trust.metrics.sanity import model_randomization_check

    sample_ids = [f"sanity_{i}" for i in range(len(batch))]

    def explain(candidate: Any) -> Any:
        result = method.explain(candidate, batch, targets, sample_ids)
        return np.stack([r.attribution for r in result])

    try:
        outcome = model_randomization_check(
            explain, model, method=getattr(method, "name", "attribution")
        )
        return outcome.to_dict()
    except Exception as exc:  # noqa: BLE001
        return {"skipped": True, "reason": str(exc)}


def _split_sizes(total: int, fit_split: float) -> tuple[int, int]:
    """Return (fit_size, eval_size) for a calibration split."""
    if total <= 1:
        return total, total
    fit_n = max(1, int(total * fit_split))
    fit_n = min(fit_n, max(total - 1, 1))
    return fit_n, total - fit_n
