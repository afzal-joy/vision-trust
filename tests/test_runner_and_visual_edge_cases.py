"""Regression tests for visual, geometric, attribution, runner, and HTML fixes."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from vision_trust.adapters.base import ClassifierAdapter
from vision_trust.adapters.callable_adapter import (
    CallableClassifierAdapter,
    CallableDetectorAdapter,
    CallableSegmentationAdapter,
)
from vision_trust.config import EvaluationConfig
from vision_trust.core.protocol import DatasetSplitProtocol, EvaluationProtocol
from vision_trust.core.types import (
    ClassificationInput,
    ClassificationPrediction,
    DetectionInput,
    SegmentationInput,
    TaskType,
)
from vision_trust.methods.geometric import (
    GEOMETRIC_NAMES,
    apply_geometric_boxes,
    apply_geometric_mask,
)
from vision_trust.methods.transformer_attribution import (
    AttentionRolloutAttribution,
    DRISEBoxAttribution,
)
from vision_trust.reporting.artifacts import (
    _SEGMENT_PALETTE,
    save_detection_overlay,
)
from vision_trust.reporting.glossary import METRIC_GUIDE
from vision_trust.reporting.plots import (
    save_corruption_plot,
    save_ood_histogram,
    save_score_histogram,
)
from vision_trust.reporting.report import TrustReport, _pretty_title, _render_kpi_strip
from vision_trust.runner.detection import DetectionEvaluator
from vision_trust.runner.evaluator import TrustEvaluator, _stratified_split_indices
from vision_trust.runner.segmentation import (
    SegmentationEvaluator,
    _run_mask_attribution,
)
from vision_trust.storage.run_store import RunManifest


def test_geometric_boxes_and_masks_transform_and_filter() -> None:
    boxes = np.array(
        [
            [10.0, 20.0, 30.0, 50.0],
            [0.0, 0.0, 2.0, 2.0],  # cropped out on crop severity 5
        ],
        dtype=float,
    )
    flipped = apply_geometric_boxes(boxes[:1], 100, 80, "flip", 1)
    assert np.allclose(flipped[0], [70.0, 20.0, 90.0, 50.0])

    translated = apply_geometric_boxes(boxes[:1], 100, 80, "translate", 1)
    assert np.allclose(translated[0], [11.0, 21.0, 31.0, 51.0])

    cropped = apply_geometric_boxes(boxes, 100, 80, "crop", 5)
    assert len(cropped) == 1

    for name in GEOMETRIC_NAMES:
        out_b = apply_geometric_boxes(boxes[:1], 100, 80, name, 3)
        assert out_b.shape == (1, 4)
        assert np.all(out_b[:, 2] > out_b[:, 0])
        assert np.all(out_b[:, 3] > out_b[:, 1])

    sem_mask = np.zeros((40, 50), dtype=np.int64)
    sem_mask[10:20, 5:15] = 2
    flipped_sem = apply_geometric_mask(sem_mask, "flip", 1, fill_value=255)
    assert flipped_sem.shape == (40, 50)
    assert np.all(flipped_sem[10:20, 35:45] == 2)

    rot_sem = apply_geometric_mask(sem_mask, "rotation", 5, fill_value=255)
    assert 255 in np.unique(rot_sem)

    inst_mask = np.zeros((2, 40, 50), dtype=bool)
    inst_mask[0, 10:20, 5:15] = True
    inst_mask[1, 5:10, 10:20] = True
    flipped_inst = apply_geometric_mask(inst_mask, "flip", 1)
    assert flipped_inst.dtype == bool
    assert flipped_inst.shape == (2, 40, 50)
    assert np.all(flipped_inst[0, 10:20, 35:45])


def test_detection_and_segmentation_geometric_align_gt(tmp_path: Path) -> None:
    # Detection: equivariant detector finds the flipped/rotated bright square.
    img = Image.new("RGB", (64, 64), (0, 0, 0))
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[10:30, 8:24] = 255
    img = Image.fromarray(arr, mode="RGB")
    gt_mask = np.zeros((1, 64, 64), dtype=bool)
    gt_mask[0, 10:30, 8:24] = True
    det_sample = DetectionInput(
        sample_id="d0.png",
        image=img,
        boxes=np.array([[8.0, 10.0, 24.0, 30.0]]),
        labels=np.array([1]),
        masks=gt_mask,
    )

    def _equivariant_det(im: Image.Image) -> dict[str, np.ndarray]:
        a = np.asarray(im).mean(axis=2) > 128
        ys, xs = np.where(a)
        if len(xs) == 0:
            return {
                "boxes": np.zeros((0, 4)),
                "scores": np.zeros(0),
                "labels": np.zeros(0, dtype=int),
                "masks": np.zeros((0, 64, 64), dtype=bool),
            }
        box = np.array(
            [
                [
                    float(xs.min()),
                    float(ys.min()),
                    float(xs.max() + 1),
                    float(ys.max() + 1),
                ]
            ]
        )
        return {
            "boxes": box,
            "scores": np.array([0.95]),
            "labels": np.array([1]),
            "masks": a[None, ...],
        }

    det_cfg = EvaluationConfig.model_validate(
        {
            "task": "detection",
            "model": {"adapter": "callable_detector"},
            "suite": {"geometric": ["flip", "rotation"]},
            "runtime": {"output_dir": str(tmp_path / "det"), "device": "cpu"},
        }
    )
    det_rep = DetectionEvaluator(det_cfg).evaluate(
        adapter=CallableDetectorAdapter(_equivariant_det),
        samples=[det_sample],
        category_names={1: "sq"},
    )
    geo_det = det_rep.sections["geometric"]["by_perturbation"]
    assert geo_det["flip"][1] >= 0.99
    assert geo_det["rotation"][1] >= 0.7

    # Segmentation: equivariant segmenter tracks transformed foreground pixels.
    seg_gt = np.zeros((64, 64), dtype=np.int64)
    seg_gt[10:30, 8:24] = 1
    seg_sample = SegmentationInput(sample_id="s0.png", image=img, mask=seg_gt)

    def _equivariant_seg(im: Image.Image) -> np.ndarray:
        fg = (np.asarray(im).mean(axis=2) > 128).astype(np.float32)
        logits = np.zeros((2, 64, 64), dtype=np.float32)
        logits[0] = 1.0 - fg
        logits[1] = fg * 3.0
        return logits

    seg_cfg = EvaluationConfig.model_validate(
        {
            "task": "segmentation",
            "model": {"adapter": "callable_segmentation", "class_names": ["bg", "fg"]},
            "suite": {"geometric": ["flip", "rotation"]},
            "runtime": {"output_dir": str(tmp_path / "seg"), "device": "cpu"},
        }
    )
    seg_rep = SegmentationEvaluator(seg_cfg).evaluate(
        adapter=CallableSegmentationAdapter(_equivariant_seg),
        samples=[seg_sample],
    )
    geo_seg = seg_rep.sections["geometric"]["by_perturbation"]
    assert geo_seg["flip"][1] >= 0.99
    assert geo_seg["rotation"][1] >= 0.85


def test_hf_processor_attribution_faithfulness_and_attention_rollout(
    tmp_path: Path,
) -> None:
    # 1. Mock HF ViT model returning ImageClassifierOutput-like object with attentions
    class _FakeHFViT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                output_attentions=False, _attn_implementation="sdpa"
            )
            self.conv = nn.Conv2d(3, 4, kernel_size=4, stride=4)
            self.fc = nn.Linear(4, 2)

        def forward(
            self, pixel_values: torch.Tensor, output_attentions: bool = False
        ) -> Any:
            b = pixel_values.shape[0]
            feat = self.conv(pixel_values)  # [B, 4, 4, 4] -> 16 patches
            logits = self.fc(feat.mean(dim=(2, 3)))
            attns = None
            if (
                output_attentions
                and getattr(self.config, "_attn_implementation", "") == "eager"
            ):
                attn = torch.softmax(torch.ones((b, 2, 17, 17)), dim=-1)
                attns = (attn, attn)
            return SimpleNamespace(logits=logits, attentions=attns)

    class _FakeProcessor:
        def __call__(
            self, images: Any, return_tensors: str = "pt"
        ) -> dict[str, torch.Tensor]:
            arr = np.asarray(images.convert("RGB"), dtype=np.float32) / 255.0
            t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
            return {"pixel_values": t}

    class _FakeHFAdapter(ClassifierAdapter):
        name = "hf_classifier"

        def __init__(self, m: nn.Module, proc: Any) -> None:
            self.model = m
            self.processor = proc
            self.device = "cpu"

        def predict(
            self, inputs: Sequence[ClassificationInput] | Any
        ) -> list[ClassificationPrediction]:
            preds = []
            with torch.no_grad():
                for item in inputs:
                    enc = self.processor(images=item.image, return_tensors="pt")
                    logits = self.model(enc["pixel_values"]).logits[0]
                    probs = torch.softmax(logits, dim=0).numpy()
                    preds.append(
                        ClassificationPrediction(
                            sample_id=item.sample_id,
                            probs=probs.tolist(),
                            pred_label=int(np.argmax(probs)),
                            confidence=float(np.max(probs)),
                            logits=logits.numpy().tolist(),
                        )
                    )
            return preds

    # Test AttentionRolloutAttribution on HF output_attentions
    hf_model = _FakeHFViT().eval()
    x = torch.rand(1, 3, 16, 16)
    roll = AttentionRolloutAttribution().explain(hf_model, x, torch.tensor([0]), ["a"])
    assert roll[0].attribution.shape == (16, 16)
    assert hf_model.config.output_attentions is False
    assert hf_model.config._attn_implementation == "sdpa"

    # Test AttentionRolloutAttribution Q/K fallback when attentions is None
    class _FakeQKSelfAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_attention_heads = 2
            self.attention_head_size = 4
            self.query = nn.Linear(8, 8)
            self.key = nn.Linear(8, 8)

        def forward(self, seq: torch.Tensor) -> torch.Tensor:
            _ = self.query(seq)
            _ = self.key(seq)
            return seq

    class _FakeQKViT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch = nn.Conv2d(3, 8, kernel_size=4, stride=4)
            self.sa = _FakeQKSelfAttn()
            self.head = nn.Linear(8, 2)

        def forward(self, pixel_values: torch.Tensor) -> Any:
            patches = self.patch(pixel_values).flatten(2).transpose(1, 2)
            cls = torch.zeros((pixel_values.shape[0], 1, 8))
            seq = torch.cat([cls, patches], dim=1)
            seq = self.sa(seq)
            return SimpleNamespace(logits=self.head(seq[:, 0]), attentions=None)

    qk_res = AttentionRolloutAttribution().explain(
        _FakeQKViT().eval(), x, torch.tensor([0]), ["b"]
    )
    assert qk_res[0].attribution.shape == (16, 16)

    # Test TrustEvaluator with .processor adapter -> attribution + faithfulness
    samples = [
        ClassificationInput(
            sample_id=f"c_{i}.png",
            image=Image.new("RGB", (16, 16), (i * 30, 40, 80)),
            target=i % 2,
        )
        for i in range(4)
    ]
    cfg = EvaluationConfig.model_validate(
        {
            "task": "classification",
            "model": {"adapter": "hf_classifier", "class_names": ["c0", "c1"]},
            "suite": {"attribution": ["attention_rollout"], "calibration": ["ece"]},
            "runtime": {
                "output_dir": str(tmp_path / "hf_run"),
                "device": "cpu",
                "save_artifacts": "standard",
            },
        }
    )
    rep = TrustEvaluator(cfg).evaluate(
        adapter=_FakeHFAdapter(hf_model, _FakeProcessor()), samples=samples
    )
    assert "attention_rollout" in rep.sections["attribution"]
    assert isinstance(rep.sections["attribution"]["attention_rollout"], list)
    assert "attention_rollout" in rep.sections["attribution_faithfulness"]

    # Test skipped attribution when neither transform nor processor produces a Tensor
    class _NoTensorAdapter(ClassifierAdapter):
        name = "no_tensor"

        def __init__(self, m: nn.Module) -> None:
            self.model = m
            self.device = "cpu"

        def predict(self, inputs: Any) -> list[ClassificationPrediction]:
            return [
                ClassificationPrediction(
                    sample_id=s.sample_id,
                    probs=[0.6, 0.4],
                    pred_label=0,
                    confidence=0.6,
                )
                for s in inputs
            ]

    cfg2 = EvaluationConfig.model_validate(
        {
            "task": "classification",
            "model": {"adapter": "no_tensor"},
            "suite": {"attribution": ["saliency"], "calibration": ["ece"]},
            "runtime": {
                "output_dir": str(tmp_path / "no_tensor_run"),
                "device": "cpu",
                "save_artifacts": "standard",
            },
        }
    )
    rep2 = TrustEvaluator(cfg2).evaluate(
        adapter=_NoTensorAdapter(hf_model), samples=samples
    )
    assert rep2.sections["attribution"]["saliency"]["skipped"] is True


def test_torch_free_evaluators_and_drise(tmp_path: Path) -> None:
    code = f"""
import sys
sys.modules["torch"] = None
import numpy as np
from PIL import Image
from vision_trust.adapters.callable_adapter import (
    CallableClassifierAdapter,
    CallableDetectorAdapter,
)
from vision_trust.config import EvaluationConfig
from vision_trust.core.types import ClassificationInput, DetectionInput
from vision_trust.methods.transformer_attribution import DRISEBoxAttribution
from vision_trust.runner.detection import DetectionEvaluator
from vision_trust.runner.evaluator import TrustEvaluator

clf_samples = [
    ClassificationInput(
        f"c{{i}}.png", Image.new("RGB", (16, 16), (i * 20, 10, 10)), i % 2
    )
    for i in range(4)
]
clf_cfg = EvaluationConfig.model_validate({{
    "task": "classification",
    "model": {{"adapter": "callable_classifier"}},
    "suite": {{"calibration": ["ece"], "robustness": ["gaussian_noise"]}},
    "runtime": {{"output_dir": {str(tmp_path / "tfree_clf")!r}, "device": "cpu"}},
}})
rep_c = TrustEvaluator(clf_cfg).evaluate(
    adapter=CallableClassifierAdapter(lambda _im: [2.0, 0.5]), samples=clf_samples
)
assert "accuracy" in rep_c.summary()

det_samples = [
    DetectionInput(
        "d0.png",
        Image.new("RGB", (32, 32), (20, 20, 20)),
        boxes=np.array([[4.0, 4.0, 20.0, 20.0]]),
        labels=np.array([1]),
    )
]
det_cfg = EvaluationConfig.model_validate({{
    "task": "detection",
    "model": {{"adapter": "callable_detector"}},
    "suite": {{"calibration": ["ece"], "attribution": ["d_rise"]}},
    "runtime": {{
        "output_dir": {str(tmp_path / "tfree_det")!r},
        "device": "cpu",
        "budget": "expensive",
    }},
}})
det_ad = CallableDetectorAdapter(lambda _im: {{
    "boxes": np.array([[4.0, 4.0, 20.0, 20.0]]),
    "scores": np.array([0.9]),
    "labels": np.array([1]),
}})
rep_d = DetectionEvaluator(det_cfg).evaluate(
    adapter=det_ad, samples=det_samples, category_names={{1: "obj"}}
)
assert "map" in rep_d.summary()
"""
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr


def test_unlabeled_validation_and_single_sample_split(tmp_path: Path) -> None:
    clf_cfg = EvaluationConfig.model_validate(
        {
            "task": "classification",
            "model": {"adapter": "callable_classifier"},
            "runtime": {"output_dir": str(tmp_path / "u_clf"), "device": "cpu"},
        }
    )
    with pytest.raises(ValueError, match="labeled"):
        TrustEvaluator(clf_cfg).evaluate(
            adapter=CallableClassifierAdapter(lambda _im: [1.0, 0.0]),
            samples=[ClassificationInput("a.png", Image.new("RGB", (8, 8)), None)],
        )

    det_cfg = EvaluationConfig.model_validate(
        {
            "task": "detection",
            "model": {"adapter": "callable_detector"},
            "runtime": {"output_dir": str(tmp_path / "u_det"), "device": "cpu"},
        }
    )
    with pytest.raises(ValueError, match="boxes"):
        DetectionEvaluator(det_cfg).evaluate(
            adapter=CallableDetectorAdapter(
                lambda _im: {
                    "boxes": np.zeros((0, 4)),
                    "scores": np.zeros(0),
                    "labels": np.zeros(0, dtype=int),
                }
            ),
            samples=[DetectionInput("a.png", Image.new("RGB", (8, 8)), boxes=None)],
        )

    seg_cfg = EvaluationConfig.model_validate(
        {
            "task": "segmentation",
            "model": {"adapter": "callable_segmentation"},
            "runtime": {"output_dir": str(tmp_path / "u_seg"), "device": "cpu"},
        }
    )
    with pytest.raises(ValueError, match="masks"):
        SegmentationEvaluator(seg_cfg).evaluate(
            adapter=CallableSegmentationAdapter(lambda _im: np.zeros((2, 8, 8))),
            samples=[SegmentationInput("a.png", Image.new("RGB", (8, 8)), mask=None)],
        )

    fit_idx, eval_idx = _stratified_split_indices(
        np.array([0]), 0.5, seed=42, labeled_mask=np.array([True])
    )
    assert len(fit_idx) == 0
    assert eval_idx.tolist() == [0]


def test_multimethod_artifact_keys_and_mask_resize_and_named_iou(
    tmp_path: Path,
) -> None:
    # 1. Multi-method detection attribution keys don't overwrite
    class _TinyDet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)

        def forward(self, imgs: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
            feat = self.conv(imgs[0].unsqueeze(0))
            return [
                {
                    "boxes": torch.tensor([[4.0, 4.0, 20.0, 20.0]]),
                    "scores": feat.mean().reshape(1).sigmoid(),
                    "labels": torch.tensor([1]),
                }
            ]

    from torchvision import transforms

    from vision_trust.adapters.torch_detector import TorchDetectorAdapter

    det_cfg = EvaluationConfig.model_validate(
        {
            "task": "detection",
            "model": {"adapter": "torch_detector", "target_layer": "conv"},
            "suite": {"attribution": ["box_grad_cam", "d_rise"]},
            "runtime": {
                "output_dir": str(tmp_path / "multi_det"),
                "device": "cpu",
                "budget": "expensive",
                "save_artifacts": "standard",
            },
        }
    )
    det_rep = DetectionEvaluator(det_cfg).evaluate(
        adapter=TorchDetectorAdapter(
            _TinyDet(), transform=transforms.ToTensor(), device="cpu"
        ),
        samples=[
            DetectionInput(
                "d0.png",
                Image.new("RGB", (32, 32), (80, 80, 80)),
                boxes=np.array([[4.0, 4.0, 20.0, 20.0]]),
                labels=np.array([1]),
            )
        ],
        category_names={1: "box"},
    )
    assert "box_attribution_box_grad_cam_d0.png_box_0" in det_rep.manifest.artifacts
    assert "box_attribution_d_rise_d0.png_box_0" in det_rep.manifest.artifacts

    # 2. Segmentation: resized mask attribution faithfulness + named IoU + palette
    class _TinySeg(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 2, 3, padding=1)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            out = self.conv(x)
            boost = torch.zeros_like(out)
            boost[:, 0] = 1.0
            boost[:, 1, 8:24, 8:24] = 5.0
            return {"out": out * 0.01 + boost}

    from vision_trust.adapters.torch_segmentation import TorchSegmentationAdapter

    seg_adapter = TorchSegmentationAdapter(
        _TinySeg(), transform=transforms.ToTensor(), device="cpu"
    )
    # Simulate downscaled _prepare output (16x16) vs full-res mask (32x32)
    orig_prepare = seg_adapter._prepare
    seg_adapter._prepare = lambda s: orig_prepare(  # type: ignore[method-assign]
        SegmentationInput(
            sample_id=s.sample_id,
            image=Image.new("RGB", (16, 16), (50, 50, 50)),
            mask=s.mask,
        )
    )
    seg_mask = np.zeros((32, 32), dtype=np.int64)
    seg_mask[8:24, 8:24] = 1
    seg_sample = SegmentationInput("s0.png", Image.new("RGB", (32, 32)), mask=seg_mask)
    from vision_trust.core.types import SegmentationPrediction

    pred_mask = np.zeros((32, 32), dtype=np.int64)
    pred_mask[8:24, 8:24] = 1
    attr_sec = _run_mask_attribution(
        adapter=seg_adapter,
        samples=[seg_sample],
        predictions=[SegmentationPrediction("s0.png", semantic_mask=pred_mask)],
        methods=["mask_grad_cam"],
        out_dir=tmp_path / "seg_attr",
        limit=1,
        target_layer="conv",
    )
    assert "energy_in_region" in attr_sec["records"][0]
    assert "pointing_game_hit" in attr_sec["records"][0]

    seg_cfg = EvaluationConfig.model_validate(
        {
            "task": "segmentation",
            "model": {
                "adapter": "torch_segmentation",
                "class_names": ["background", "pedestrian"],
                "target_layer": "conv",
            },
            "suite": {"attribution": ["mask_grad_cam", "mask_guided_grad_cam"]},
            "runtime": {
                "output_dir": str(tmp_path / "seg_named"),
                "device": "cpu",
                "save_artifacts": "standard",
            },
        }
    )
    seg_rep = SegmentationEvaluator(seg_cfg).evaluate(
        adapter=TorchSegmentationAdapter(
            _TinySeg(), transform=transforms.ToTensor(), device="cpu"
        ),
        samples=[seg_sample],
    )
    assert "per_class_iou_named" in seg_rep.sections["segmentation"]
    assert "pedestrian" in seg_rep.sections["segmentation"]["per_class_iou_named"]
    assert "mask_attribution_mask_grad_cam_s0.png_class_1" in seg_rep.manifest.artifacts
    assert (
        "mask_attribution_mask_guided_grad_cam_s0.png_class_1"
        in seg_rep.manifest.artifacts
    )
    assert _SEGMENT_PALETTE[1] == (40, 180, 99)


def test_drise_defaults_and_visual_report_polish(tmp_path: Path) -> None:
    drise = DRISEBoxAttribution()
    assert drise.n_masks == 120
    assert drise.grid_size == 7
    assert drise.p_keep == pytest.approx(0.4)

    # Box label pill rendering
    ov_path = save_detection_overlay(
        Image.new("RGB", (100, 100), (200, 200, 200)),
        boxes=np.array([[10.0, 20.0, 60.0, 80.0]]),
        labels=np.array([0]),
        scores=np.array([0.92]),
        path=tmp_path / "ov.png",
        class_names={0: "person"},
    )
    assert ov_path.exists()

    # Plots
    assert save_corruption_plot({"flip": {1: 1.0}}, tmp_path / "corr.png").exists()
    assert save_ood_histogram(
        np.array([0.9, 0.95]), np.array([0.1, 0.2]), tmp_path / "ood.png"
    ).exists()
    assert save_score_histogram(
        np.array([0.25, 0.5, 0.9]), tmp_path / "scores.png", threshold=0.25
    ).exists()

    # Glossary keys
    for key in (
        "clean_metric",
        "mean_corrupted_metric",
        "absolute_drop",
        "translation",
        "resize",
        "perspective",
        "scale_crop",
    ):
        assert key in METRIC_GUIDE

    # _pretty_title & KPI truncation & overlays in HTML
    assert _pretty_title("uncertainty_ood_ood_cifar_0.png") == "Uncertainty OOD CIFAR 0"
    assert _pretty_title("ood_fp_per_image") == "OOD FP Per Image"
    assert METRIC_GUIDE["relative_drop"]["label"] == "Relative Stress Drop"
    assert METRIC_GUIDE["absolute_drop"]["label"] == "Absolute Stress Drop"
    assert (
        METRIC_GUIDE["relative_drop"]["label"] != METRIC_GUIDE["absolute_drop"]["label"]
    )
    kpi_html = _render_kpi_strip(
        {
            "clean_metric": 0.9,
            "mean_corrupted_metric": 0.8,
            "absolute_drop": 0.1,
            "ece": 0.05,
        }
    )
    assert "..." not in kpi_html or " ..." not in kpi_html

    ov_rel = "artifacts/detection/d0.png"
    (tmp_path / "artifacts" / "detection").mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(tmp_path / ov_rel)
    report = TrustReport(
        manifest=RunManifest(
            run_id="r_vis",
            created_at="now",
            task=TaskType.DETECTION,
            artifacts={"detection_overlay_d0.png": ov_rel},
        ),
        sections={
            "segmentation": {
                "per_class_iou": {0: 0.9, 1: 0.7},
                "per_class_iou_named": {"background": 0.9, "pedestrian": 0.7},
                "highlights": {
                    "worst_class": {"class": "pedestrian", "iou": 0.7},
                    "best_class": {"class": "background", "iou": 0.9},
                },
            }
        },
        summary_data={"map": 0.8},
        protocol=EvaluationProtocol(
            id_dataset=DatasetSplitProtocol(root="data", size=1, fingerprint="fp")
        ),
    )
    html_text = report.to_html(base_dir=tmp_path)
    assert "Sample Prediction Overlays" in html_text
    assert "pedestrian" in html_text
    assert "width:30%" in html_text
    assert "white-space: nowrap" in html_text


def test_hf_output_saliency_sdpa_rollout_and_seg_abstention_curve() -> None:
    # 1. HF ImageClassifierOutput unwrapping in Saliency & IntegratedGradients
    class _HFClfOutModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
            self.fc = nn.Linear(4, 2)

        def forward(self, x: torch.Tensor) -> Any:
            feat = torch.relu(self.conv(x)).mean(dim=(2, 3))
            return SimpleNamespace(logits=self.fc(feat))

    from vision_trust.methods.attribution import (
        IntegratedGradientsAttribution,
        SaliencyAttribution,
    )

    m = _HFClfOutModel().eval()
    x = torch.rand(2, 3, 16, 16)
    tgts = torch.tensor([0, 1])
    sal = SaliencyAttribution().explain(m, x, tgts, ["a", "b"])
    ig = IntegratedGradientsAttribution(steps=4).explain(m, x, tgts, ["a", "b"])
    assert sal[0].attribution.shape == (16, 16)
    assert ig[0].attribution.shape == (16, 16)

    # 2. sdpa config order check: output_attentions=True before eager raises ValueError
    class _StrictSDPAConfig:
        def __init__(self) -> None:
            self._attn_implementation = "sdpa"
            self._output_attentions = False

        @property
        def output_attentions(self) -> bool:
            return self._output_attentions

        @output_attentions.setter
        def output_attentions(self, val: bool) -> None:
            if val and self._attn_implementation == "sdpa":
                raise ValueError(
                    "The output_attentions attribute is not supported when using sdpa."
                )
            self._output_attentions = val

    class _StrictSDPAHFViT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _StrictSDPAConfig()
            self.conv = nn.Conv2d(3, 4, kernel_size=4, stride=4)
            self.fc = nn.Linear(4, 2)

        def set_attn_implementation(self, impl: str) -> None:
            self.config._attn_implementation = impl

        def forward(
            self, pixel_values: torch.Tensor, output_attentions: bool = False
        ) -> Any:
            b = pixel_values.shape[0]
            feat = self.conv(pixel_values)
            logits = self.fc(feat.mean(dim=(2, 3)))
            attns = None
            if output_attentions and self.config._attn_implementation == "eager":
                attns = (torch.softmax(torch.ones((b, 2, 17, 17)), dim=-1),)
            return SimpleNamespace(logits=logits, attentions=attns)

    sdpa_vit = _StrictSDPAHFViT().eval()
    roll = AttentionRolloutAttribution().explain(
        sdpa_vit, x[:1], torch.tensor([0]), ["s0"]
    )
    assert roll[0].attribution.shape == (16, 16)
    assert sdpa_vit.config._attn_implementation == "sdpa"
    assert sdpa_vit.config.output_attentions is False

    # 3. Segmentation abstention curve HTML rendering (no None or blank Items Kept)
    seg_report = TrustReport(
        manifest=RunManifest(
            run_id="r_seg_abs", created_at="now", task=TaskType.SEGMENTATION
        ),
        sections={
            "abstention": {
                "threshold": 0.5,
                "coverage": 0.85,
                "selective_pixel_accuracy": 0.92,
                "selective_miou": 0.81,
                "selective_risk": 0.08,
                "curve": [
                    {
                        "threshold": 0.5,
                        "coverage": 0.85,
                        "selective_pixel_accuracy": 0.92,
                        "selective_miou": 0.81,
                        "n_kept_pixels": 1200,
                    }
                ],
            }
        },
        summary_data={"miou": 0.8},
        protocol=EvaluationProtocol(
            id_dataset=DatasetSplitProtocol(root="data", size=1, fingerprint="fp")
        ),
    )
    from vision_trust.reporting.glossary import describe_metric

    seg_html = seg_report.to_html()
    assert "Pixels Kept" in seg_html
    assert "Selective mIoU" in seg_html
    assert "1200" in seg_html
    assert ">None<" not in seg_html
    assert _pretty_title("ood_scores_msp.png") == "OOD Scores MSP"
    assert _pretty_title("fp_per_image") == "FP Per Image"
    assert describe_metric("fp_per_image")["label"] == "FP Per Image"
