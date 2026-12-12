"""3-line plug-and-play top-level evaluation API (`vision_trust.evaluate`)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vision_trust.adapters.base import (
    ClassifierAdapter,
    DetectorAdapter,
    SegmentationAdapter,
)
from vision_trust.config import (
    DatasetConfig,
    EvaluationConfig,
    ModelConfig,
    RuntimeConfig,
    SuiteConfig,
)
from vision_trust.core.types import (
    ClassificationInput,
    DetectionInput,
    SegmentationInput,
    TaskType,
)
from vision_trust.reporting.report import TrustReport

SUITE_PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "ci_smoke": {
        "classification": {
            "calibration": ["ece"],
            "ood": ["msp"],
            "robustness": ["gaussian_noise"],
            "attribution": ["saliency"],
            "abstention": True,
        },
        "detection": {
            "calibration": ["ece"],
            "ood": ["msp"],
            "robustness": ["gaussian_noise"],
            "attribution": [],
            "abstention": True,
        },
        "segmentation": {
            "calibration": ["ece"],
            "ood": ["msp"],
            "robustness": ["gaussian_noise"],
            "attribution": [],
            "abstention": True,
        },
    },
    "quick": {
        "classification": {
            "calibration": ["ece", "temperature_scaling", "conformal"],
            "ood": ["msp", "energy"],
            "robustness": ["gaussian_noise", "brightness"],
            "attribution": ["saliency"],
            "abstention": True,
        },
        "detection": {
            "calibration": ["ece", "temperature_scaling"],
            "ood": ["msp"],
            "robustness": ["gaussian_noise", "brightness"],
            "attribution": ["box_grad_cam"],
            "abstention": True,
        },
        "segmentation": {
            "calibration": ["ece", "temperature_scaling"],
            "ood": ["msp", "entropy"],
            "robustness": ["gaussian_noise", "brightness"],
            "attribution": ["mask_grad_cam"],
            "abstention": True,
        },
    },
    "standard": {
        "classification": {
            "calibration": ["ece", "temperature_scaling", "isotonic", "conformal"],
            "ood": ["msp", "energy", "max_logit"],
            "robustness": ["gaussian_noise", "defocus_blur", "brightness", "contrast"],
            "geometric": ["flip", "rotation"],
            "attribution": ["saliency", "integrated_gradients", "grad_cam"],
            "abstention": True,
        },
        "detection": {
            "calibration": ["ece", "temperature_scaling"],
            "ood": ["msp"],
            "robustness": ["gaussian_noise", "brightness", "contrast"],
            "geometric": ["flip"],
            "attribution": ["box_grad_cam"],
            "abstention": True,
        },
        "segmentation": {
            "calibration": ["ece", "temperature_scaling"],
            "ood": ["msp", "entropy", "energy"],
            "robustness": ["gaussian_noise", "brightness", "contrast"],
            "geometric": ["flip"],
            "attribution": ["mask_grad_cam", "mask_guided_grad_cam"],
            "abstention": True,
        },
    },
    "thorough": {
        "classification": {
            "calibration": [
                "ece",
                "adaptive_ece",
                "classwise_ece",
                "temperature_scaling",
                "isotonic",
                "conformal",
            ],
            "ood": ["msp", "energy", "max_logit", "feature_norm", "knn", "mahalanobis"],
            "robustness": [
                "gaussian_noise",
                "shot_noise",
                "defocus_blur",
                "brightness",
                "contrast",
                "jpeg_compression",
            ],
            "geometric": ["flip", "rotation", "scale", "crop"],
            "attribution": [
                "saliency",
                "integrated_gradients",
                "grad_cam",
                "grad_cam_pp",
                "occlusion",
            ],
            "abstention": True,
        },
        "detection": {
            "calibration": ["ece", "temperature_scaling"],
            "ood": ["msp"],
            "robustness": ["gaussian_noise", "defocus_blur", "brightness", "contrast"],
            "geometric": ["flip", "rotation"],
            "attribution": ["box_grad_cam", "d_rise"],
            "abstention": True,
        },
        "segmentation": {
            "calibration": ["ece", "temperature_scaling"],
            "ood": ["msp", "entropy", "energy", "max_logit"],
            "robustness": ["gaussian_noise", "defocus_blur", "brightness", "contrast"],
            "geometric": ["flip", "rotation"],
            "attribution": ["mask_grad_cam", "mask_guided_grad_cam", "mask_occlusion"],
            "abstention": True,
        },
    },
}


def _to_pil_if_tensor(img: Any) -> Any:
    """Convert CHW torch/numpy tensor images to PIL RGB when needed."""
    if isinstance(img, Image.Image):
        return img
    shape = getattr(img, "shape", None)
    if shape is not None and len(shape) == 3:
        arr = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
        if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        if np.issubdtype(arr.dtype, np.floating):
            mx = float(arr.max()) if arr.size else 1.0
            arr = np.clip(arr * (255.0 if mx <= 1.05 else 1.0), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    return img


def _is_sample_pair_batch(elem: Any) -> bool:
    """Detect list/tuple-collated batches of `(image, target)` pairs or sample dicts."""
    if not isinstance(elem, (list, tuple)) or not elem:
        return False
    return all(
        (isinstance(sub, (tuple, list)) and len(sub) == 2)
        or isinstance(
            sub, (dict, ClassificationInput, DetectionInput, SegmentationInput)
        )
        for sub in elem
    )


def _normalize_samples(
    dataset: Any,
    task: TaskType,
    *,
    limit: int | None = None,
    load_masks: bool = True,
    for_ood: bool = False,
) -> tuple[list[Any], dict[int, str] | None, str]:
    """Normalize paths, COCO specs, Datasets, DataLoaders, or iterables."""
    if dataset is None:
        raise ValueError("dataset cannot be None")

    # 1. Directory -> ImageFolder (cls) or unlabeled image dir (OOD)
    if isinstance(dataset, (str, Path)):
        p = Path(dataset)
        if task == TaskType.CLASSIFICATION:
            from vision_trust.data.image_folder import load_image_folder

            return load_image_folder(p, limit=limit, lazy=True), None, str(p)
        if not for_ood:
            if task == TaskType.DETECTION:
                raise ValueError(
                    "Detection evaluation requires labeled data as "
                    "(annotations_path, images_dir) or "
                    "{'annotations_path': ..., 'images_dir': ...}; "
                    "a bare image directory is only allowed for ood_dataset."
                )
            raise ValueError(
                "Segmentation evaluation requires labeled data as "
                "(images_dir, masks_dir) or "
                "{'images_dir': ..., 'masks_dir': ...}; "
                "a bare image directory is only allowed for ood_dataset."
            )
        from vision_trust.data._image_io import list_image_paths

        paths = list_image_paths(p)
        if limit is not None:
            paths = paths[:limit]
        if task == TaskType.DETECTION:
            return (
                [
                    DetectionInput(
                        sample_id=img_p.name, image=None, metadata={"path": str(img_p)}
                    )
                    for img_p in paths
                ],
                None,
                str(p),
            )
        return (
            [
                SegmentationInput(
                    sample_id=img_p.name,
                    image=None,
                    mask=None,
                    metadata={"image_path": str(img_p)},
                )
                for img_p in paths
            ],
            None,
            str(p),
        )

    # 2. Dict or 2-tuple dataset spec: (images_dir, annotations_path/masks_dir)
    if isinstance(dataset, dict) and (
        "images_dir" in dataset
        or "annotations_path" in dataset
        or "masks_dir" in dataset
    ):
        images_dir = dataset.get("images_dir") or dataset.get("root")
        if task == TaskType.DETECTION and "annotations_path" in dataset and images_dir:
            from vision_trust.data.coco_detection import load_coco_detection

            samples, cat_names = load_coco_detection(
                dataset["annotations_path"],
                images_dir,
                limit=limit,
                lazy=True,
                load_masks=load_masks,
            )
            return samples, cat_names, str(images_dir)
        if task == TaskType.SEGMENTATION and "masks_dir" in dataset and images_dir:
            from vision_trust.data.segmentation_folder import load_segmentation_folder

            samples_s = load_segmentation_folder(
                images_dir, dataset["masks_dir"], limit=limit, lazy=True
            )
            return samples_s, None, str(images_dir)

    if (
        isinstance(dataset, tuple)
        and len(dataset) == 2
        and isinstance(dataset[0], (str, Path))
        and isinstance(dataset[1], (str, Path))
    ):
        first, second = Path(dataset[0]), Path(dataset[1])
        if task == TaskType.DETECTION:
            ann, imgs = (first, second) if first.suffix == ".json" else (second, first)
            from vision_trust.data.coco_detection import load_coco_detection

            samples, cat_names = load_coco_detection(
                ann, imgs, limit=limit, lazy=True, load_masks=load_masks
            )
            return samples, cat_names, str(imgs)
        if task == TaskType.SEGMENTATION:
            from vision_trust.data.segmentation_folder import load_segmentation_folder

            return (
                load_segmentation_folder(first, second, limit=limit, lazy=True),
                None,
                str(first),
            )

    # 3. Sequence of already-canonical *Input items
    raw_items: list[Any]
    if (
        isinstance(dataset, list)
        and dataset
        and isinstance(
            dataset[0], (ClassificationInput, DetectionInput, SegmentationInput)
        )
    ):
        raw_items = dataset[:limit] if limit is not None else list(dataset)
        return raw_items, None, "in_memory"

    # 4. DataLoader / Dataset / HF Dataset / Iterable of (image, target) or dicts
    collected: list[Any] = []
    it: Iterable[Any] = dataset
    for idx, elem in enumerate(it):
        if limit is not None and len(collected) >= limit:
            break
        # Handle collated DataLoader batches when element is (B_imgs, B_targets)
        if (
            isinstance(elem, (tuple, list))
            and len(elem) == 2
            and hasattr(elem[0], "shape")
            and len(getattr(elem[0], "shape", ())) == 4
        ):
            imgs_b, tgts_b = elem
            b_size = int(imgs_b.shape[0])
            for bi in range(b_size):
                if limit is not None and len(collected) >= limit:
                    break
                collected.append(
                    _coerce_single_sample(
                        f"sample_{len(collected):05d}",
                        imgs_b[bi],
                        tgts_b[bi] if tgts_b is not None else None,
                        task,
                    )
                )
            continue

        if isinstance(elem, dict) and not (
            "boxes" in elem and ("image" in elem or "img" in elem)
        ):
            img_val = elem.get("image", elem.get("img", elem.get("pixel_values")))
            tgt_val = elem.get("label", elem.get("target", elem.get("mask")))
            if img_val is None:
                raise ValueError(f"Unsupported dict sample keys: {list(elem.keys())}")
            collected.append(
                _coerce_single_sample(
                    str(elem.get("sample_id", f"sample_{idx:05d}")),
                    img_val,
                    tgt_val,
                    task,
                )
            )
            continue

        if isinstance(elem, dict):
            img_val = elem.get("image", elem.get("img"))
            collected.append(
                _coerce_single_sample(
                    str(elem.get("sample_id", f"sample_{idx:05d}")),
                    img_val,
                    elem,
                    task,
                )
            )
            continue

        if _is_sample_pair_batch(elem):
            for sub in elem:
                if limit is not None and len(collected) >= limit:
                    break
                s_idx = len(collected)
                if isinstance(
                    sub, (ClassificationInput, DetectionInput, SegmentationInput)
                ):
                    collected.append(sub)
                elif isinstance(sub, dict) and not (
                    "boxes" in sub and ("image" in sub or "img" in sub)
                ):
                    img_val = sub.get("image", sub.get("img", sub.get("pixel_values")))
                    tgt_val = sub.get("label", sub.get("target", sub.get("mask")))
                    if img_val is None:
                        raise ValueError(
                            f"Unsupported dict sample keys: {list(sub.keys())}"
                        )
                    collected.append(
                        _coerce_single_sample(
                            str(sub.get("sample_id", f"sample_{s_idx:05d}")),
                            img_val,
                            tgt_val,
                            task,
                        )
                    )
                elif isinstance(sub, dict):
                    img_val = sub.get("image", sub.get("img"))
                    collected.append(
                        _coerce_single_sample(
                            str(sub.get("sample_id", f"sample_{s_idx:05d}")),
                            img_val,
                            sub,
                            task,
                        )
                    )
                else:
                    collected.append(
                        _coerce_single_sample(
                            f"sample_{s_idx:05d}", sub[0], sub[1], task
                        )
                    )
            continue

        if isinstance(elem, (tuple, list)) and len(elem) == 2:
            collected.append(
                _coerce_single_sample(f"sample_{idx:05d}", elem[0], elem[1], task)
            )
            continue

        if isinstance(elem, (ClassificationInput, DetectionInput, SegmentationInput)):
            collected.append(elem)
            continue

        collected.append(_coerce_single_sample(f"sample_{idx:05d}", elem, None, task))

    if not collected:
        raise ValueError("Dataset yielded zero samples")
    return collected, None, "in_memory"


def _coerce_single_sample(
    sample_id: str, image: Any, target: Any, task: TaskType
) -> Any:
    img = _to_pil_if_tensor(image)
    if task == TaskType.CLASSIFICATION:
        lbl = (
            int(target.item())
            if hasattr(target, "item")
            else (int(target) if target is not None else None)
        )
        return ClassificationInput(sample_id=sample_id, image=img, target=lbl)
    if task == TaskType.SEGMENTATION:
        if target is None:
            mask_arr = None
        else:
            raw_m = (
                target.detach().cpu().numpy()
                if hasattr(target, "detach")
                else np.asarray(target)
            )
            if raw_m.ndim == 3 and raw_m.shape[0] == 1:
                raw_m = raw_m[0]
            mask_arr = raw_m.astype(np.int64)
        return SegmentationInput(sample_id=sample_id, image=img, mask=mask_arr)
    # Detection / Instance Segmentation
    if target is None:
        return DetectionInput(sample_id=sample_id, image=img)
    if isinstance(target, dict):
        boxes = np.asarray(target.get("boxes", np.zeros((0, 4))), dtype=float).reshape(
            -1, 4
        )
        labels = np.asarray(
            target.get("labels", np.zeros(0, dtype=int)), dtype=int
        ).reshape(-1)
        raw_masks = target.get("masks")
        masks = np.asarray(raw_masks, dtype=bool) if raw_masks is not None else None
        return DetectionInput(
            sample_id=sample_id, image=img, boxes=boxes, labels=labels, masks=masks
        )
    if isinstance(target, (tuple, list)) and len(target) >= 2:
        boxes = np.asarray(target[0], dtype=float).reshape(-1, 4)
        labels = np.asarray(target[1], dtype=int).reshape(-1)
        masks = (
            np.asarray(target[2], dtype=bool)
            if len(target) > 2 and target[2] is not None
            else None
        )
        return DetectionInput(
            sample_id=sample_id, image=img, boxes=boxes, labels=labels, masks=masks
        )
    raise ValueError(f"Unsupported detection target format: {type(target)!r}")


def _resolve_adapter(
    model: Any,
    task: TaskType,
    *,
    device: str,
    transform: Any,
    class_names: list[str] | None,
    target_layer: str | None,
    **adapter_kwargs: Any,
) -> Any:
    if task == TaskType.CLASSIFICATION and isinstance(model, ClassifierAdapter):
        return model
    if task == TaskType.DETECTION and isinstance(model, DetectorAdapter):
        return model
    if task == TaskType.SEGMENTATION and isinstance(model, SegmentationAdapter):
        return model

    # ONNX InferenceSession
    if hasattr(model, "run") and hasattr(model, "get_inputs"):
        from vision_trust.adapters.onnx_adapter import (
            ONNXClassifierAdapter,
            ONNXDetectorAdapter,
            ONNXSegmentationAdapter,
        )

        if task == TaskType.CLASSIFICATION:
            return ONNXClassifierAdapter(
                model, class_names=class_names, **adapter_kwargs
            )
        if task == TaskType.DETECTION:
            return ONNXDetectorAdapter(model, **adapter_kwargs)
        return ONNXSegmentationAdapter(model, **adapter_kwargs)

    # Try lazy PyTorch nn.Module check only if torch is importable
    is_torch_module = False
    try:
        import torch.nn as nn

        is_torch_module = isinstance(model, nn.Module)
    except ImportError:
        is_torch_module = False

    if is_torch_module:
        from vision_trust.runner.base import resolve_device

        resolved_device = resolve_device(device)
        if task == TaskType.CLASSIFICATION:
            from vision_trust.adapters.torch_classifier import TorchClassifierAdapter

            return TorchClassifierAdapter(
                model=model,
                transform=transform,
                class_names=class_names,
                device=resolved_device,
                embedding_hook=adapter_kwargs.get("embedding_hook"),
            )
        if task == TaskType.DETECTION:
            from vision_trust.adapters.torch_detector import TorchDetectorAdapter

            return TorchDetectorAdapter(
                model=model,
                transform=transform,
                device=resolved_device,
                score_threshold=float(adapter_kwargs.get("score_threshold", 0.05)),
                max_detections=adapter_kwargs.get("max_detections"),
            )
        from vision_trust.adapters.torch_segmentation import TorchSegmentationAdapter

        return TorchSegmentationAdapter(
            model=model,
            transform=transform,
            device=resolved_device,
            num_classes=adapter_kwargs.get("num_classes"),
        )

    if callable(model):
        from vision_trust.adapters.callable_adapter import (
            CallableClassifierAdapter,
            CallableDetectorAdapter,
            CallableSegmentationAdapter,
        )

        if task == TaskType.CLASSIFICATION:
            return CallableClassifierAdapter(model, **adapter_kwargs)
        if task == TaskType.DETECTION:
            return CallableDetectorAdapter(model, **adapter_kwargs)
        return CallableSegmentationAdapter(model, **adapter_kwargs)

    raise TypeError(
        f"Cannot auto-wrap model of type {type(model)!r} for task {task.value!r}"
    )


def evaluate(
    model: Any,
    dataset: Any,
    *,
    task: str | TaskType = "classification",
    suite: str | SuiteConfig = "standard",
    ood_dataset: Any = None,
    output_dir: str | Path = "runs",
    seed: int = 42,
    device: str = "auto",
    budget: str = "expensive",
    batch_size: int = 16,
    class_names: list[str] | None = None,
    category_names: dict[int, str] | None = None,
    target_layer: str | None = None,
    transform: Any = None,
    limit: int | None = None,
    config: EvaluationConfig | None = None,
    save_html: bool = True,
    **adapter_kwargs: Any,
) -> TrustReport:
    """Run a full 4-pillar trust & robustness evaluation in one function call.

    Accepts any adapter, PyTorch `nn.Module`, ONNX `InferenceSession`, or callable
    paired with directories, COCO tuples `(annotations, images)`, PyTorch
    Datasets/DataLoaders, HuggingFace datasets, or `(image, target)` iterables.
    """
    task_enum = task if isinstance(task, TaskType) else TaskType(str(task).lower())
    if (
        config is not None
        and task == "classification"
        and config.task != TaskType.CLASSIFICATION
    ):
        task_enum = config.task

    samples_list, inferred_cat_names, ds_root = _normalize_samples(
        dataset, task_enum, limit=limit
    )
    resolved_cats = category_names or inferred_cat_names

    ood_list: list[Any] | None = None
    ood_cfg = None
    if ood_dataset is not None:
        ood_list, _, ood_root = _normalize_samples(
            ood_dataset, task_enum, limit=limit, for_ood=True
        )
        ood_cfg = DatasetConfig(kind="in_memory", root=ood_root, batch_size=batch_size)

    if isinstance(suite, SuiteConfig):
        suite_cfg = suite
    elif isinstance(suite, str):
        if suite not in SUITE_PRESETS:
            raise ValueError(
                f"Unknown suite preset {suite!r}; choose from {sorted(SUITE_PRESETS)}"
            )
        suite_cfg = SuiteConfig(**SUITE_PRESETS[suite][task_enum.value])
    else:
        raise TypeError("suite must be a preset name str or SuiteConfig")

    if config is None:
        cfg = EvaluationConfig(
            task=task_enum,
            model=ModelConfig(
                adapter="auto",
                class_names=class_names,
                target_layer=target_layer,
            ),
            dataset=DatasetConfig(kind="auto", root=ds_root, batch_size=batch_size),
            ood_dataset=ood_cfg,
            suite=suite_cfg,
            runtime=RuntimeConfig(
                output_dir=str(output_dir),
                seed=seed,
                device=device,
                budget=budget,  # type: ignore[arg-type]
            ),
        )
    else:
        cfg = config.model_copy(deep=True)
        if output_dir != "runs":
            cfg.runtime.output_dir = str(output_dir)
        if seed != 42:
            cfg.runtime.seed = seed
        if device != "auto":
            cfg.runtime.device = device
        if budget != "expensive":
            cfg.runtime.budget = budget  # type: ignore[assignment]
        if batch_size != 16:
            cfg.dataset.batch_size = batch_size
        if class_names is not None:
            cfg.model.class_names = class_names
        if target_layer is not None:
            cfg.model.target_layer = target_layer
        if suite != "standard":
            cfg.suite = suite_cfg
        if ood_cfg is not None:
            cfg.ood_dataset = ood_cfg

    adapter = _resolve_adapter(
        model,
        task_enum,
        device=cfg.runtime.device,
        transform=transform,
        class_names=cfg.model.class_names,
        target_layer=cfg.model.target_layer,
        **adapter_kwargs,
    )

    if task_enum == TaskType.CLASSIFICATION:
        from vision_trust.runner.evaluator import TrustEvaluator

        report = TrustEvaluator(cfg).evaluate(
            adapter=adapter,
            transform=transform,
            class_names=cfg.model.class_names,
            target_layer=cfg.model.target_layer,
            samples=samples_list,
            ood_samples=ood_list,
        )
    elif task_enum == TaskType.DETECTION:
        from vision_trust.runner.detection import DetectionEvaluator

        report = DetectionEvaluator(cfg).evaluate(
            adapter=adapter,
            samples=samples_list,
            category_names=resolved_cats,
            ood_samples=ood_list,
        )
    else:
        from vision_trust.runner.segmentation import SegmentationEvaluator

        report = SegmentationEvaluator(cfg).evaluate(
            adapter=adapter,
            samples=samples_list,
            ood_samples=ood_list,
        )

    if save_html:
        run_dir = Path(cfg.runtime.output_dir) / report.manifest.run_id
        if run_dir.exists() and not (run_dir / "report.html").exists():
            report.save_html(run_dir / "report.html", base_dir=run_dir)
    return report
