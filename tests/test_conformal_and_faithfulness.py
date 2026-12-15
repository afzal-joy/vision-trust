"""Tests for conformal prediction, faithfulness metrics, and det/seg parity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from torch import nn
from torchvision import transforms

from vision_trust.adapters.torch_detector import TorchDetectorAdapter
from vision_trust.adapters.torch_segmentation import TorchSegmentationAdapter
from vision_trust.config import EvaluationConfig
from vision_trust.core.types import (
    DetectionInput,
    DetectionPrediction,
    SegmentationInput,
    SegmentationPrediction,
)
from vision_trust.methods.conformal import SplitConformalClassifier
from vision_trust.metrics.detection_trust import (
    DetectionScoreCalibrator,
    compute_detection_abstention,
    compute_detection_calibration,
    compute_detection_ood,
)
from vision_trust.metrics.faithfulness import (
    deletion_insertion_auc,
    energy_in_region,
    pointing_game,
)
from vision_trust.metrics.segmentation_trust import (
    StreamingPixelCalibrationAccumulator,
    compute_segmentation_abstention,
    compute_segmentation_ood,
    fit_pixel_temperature,
    pixel_uncertainty_map,
)
from vision_trust.runner.detection import DetectionEvaluator
from vision_trust.runner.evaluator import TrustEvaluator
from vision_trust.runner.segmentation import SegmentationEvaluator

# ------------------------------------------------------------------ conformal


def test_split_conformal_monte_carlo_coverage() -> None:
    """Empirical coverage over exchangeable trials must achieve >= 1 - alpha."""
    rng = np.random.default_rng(42)
    alpha = 0.1
    for score_kind in ("lac", "aps"):
        coverages: list[float] = []
        for _ in range(100):
            logits = rng.normal(scale=1.5, size=(300, 4))
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = exp / exp.sum(axis=1, keepdims=True)
            targets = np.array([rng.choice(4, p=row) for row in probs], dtype=int)

            cp = SplitConformalClassifier(alpha=alpha, score=score_kind)  # type: ignore[arg-type]
            cp.fit(probs[:150], targets[:150])
            metrics = cp.evaluate(probs[150:], targets[150:])
            coverages.append(metrics.empirical_coverage)
        mean_cov = float(np.mean(coverages))
        assert mean_cov >= 1.0 - alpha - 0.02, f"{score_kind} coverage={mean_cov}"


def test_split_conformal_abstain_and_singleton_accuracy() -> None:
    probs = np.array(
        [
            [0.95, 0.03, 0.02],
            [0.92, 0.05, 0.03],
            [0.40, 0.35, 0.25],
            [0.34, 0.33, 0.33],
        ]
    )
    targets = np.array([0, 0, 1, 2])
    cp = SplitConformalClassifier(alpha=0.1, score="aps", randomized=False)
    cp.fit(probs, targets)
    res = cp.evaluate(probs, targets)
    assert 0.0 <= res.singleton_rate <= 1.0
    assert res.abstain_rate == pytest.approx(1.0 - res.singleton_rate)
    assert res.empirical_coverage >= 0.75


def test_split_conformal_avoids_overconservative_set_explosion() -> None:
    """Overconfident 93%-accurate 10-class models must not explode to 7+ labels."""
    rng = np.random.default_rng(7)
    n_cal, n_eval, n_cls = 100, 100, 10
    logits = rng.normal(loc=-2.0, scale=0.4, size=(n_cal + n_eval, n_cls))
    targets = rng.integers(0, n_cls, size=n_cal + n_eval)
    for i in range(n_cal + n_eval):
        if i % 14 == 0:
            # ~7% confident errors
            wrong = (targets[i] + 1) % n_cls
            logits[i, wrong] = 8.0
        else:
            logits[i, targets[i]] = 8.0
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)

    for score_kind in ("lac", "aps"):
        cp = SplitConformalClassifier(alpha=0.1, score=score_kind, seed=7)  # type: ignore[arg-type]
        cp.fit(probs[:n_cal], targets[:n_cal])
        res = cp.evaluate(probs[n_cal:], targets[n_cal:])
        assert res.empirical_coverage >= 0.85
        assert res.avg_set_size < 2.5, f"{score_kind} avg_set_size={res.avg_set_size}"


# --------------------------------------------------------------- faithfulness


def test_deletion_insertion_auc_prefers_causal_attribution() -> None:
    """Masking the truly causal top-left patch must drop scores faster than random."""

    class TopLeftModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, :, :4, :4].mean(dim=(1, 2, 3))

    model = TopLeftModel()
    x = torch.ones(2, 1, 8, 8)
    causal_map = np.zeros((8, 8), dtype=np.float32)
    causal_map[:4, :4] = 1.0
    rng = np.random.default_rng(0)
    random_map = rng.random((8, 8)).astype(np.float32)

    def score_fn(inp: torch.Tensor) -> np.ndarray:
        return model(inp).detach().cpu().numpy()

    del_causal, ins_causal = deletion_insertion_auc(
        score_fn, x, [causal_map, causal_map], steps=8
    )
    del_rand, ins_rand = deletion_insertion_auc(
        score_fn, x, [random_map, random_map], steps=8
    )
    assert del_causal < del_rand
    assert ins_causal > ins_rand


def test_energy_in_region_and_pointing_game() -> None:
    att = np.zeros((10, 10), dtype=float)
    att[2:4, 2:4] = 3.0
    att[8, 8] = 1.0
    assert energy_in_region(att, box=[1, 1, 5, 5]) == pytest.approx(12.0 / 13.0)
    assert pointing_game(att, box=[1, 1, 5, 5]) is True
    assert pointing_game(att, box=[6, 6, 9, 9]) is False


# ---------------------------------------------------------- detection 4-pillar


def test_detection_calibration_abstention_and_ood() -> None:
    gt = [
        DetectionInput(
            sample_id="i0",
            image=None,
            boxes=np.array([[0.0, 0.0, 10.0, 10.0]]),
            labels=np.array([1]),
        ),
        DetectionInput(
            sample_id="i1",
            image=None,
            boxes=np.array([[5.0, 5.0, 15.0, 15.0]]),
            labels=np.array([1]),
        ),
    ]
    preds = [
        DetectionPrediction(
            sample_id="i0",
            boxes=np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]),
            scores=np.array([0.9, 0.3]),
            labels=np.array([1, 1]),
        ),
        DetectionPrediction(
            sample_id="i1",
            boxes=np.array([[5.0, 5.0, 15.0, 15.0]]),
            scores=np.array([0.8]),
            labels=np.array([1]),
        ),
    ]
    cal = compute_detection_calibration(preds, gt, n_bins=5)
    assert cal.n_predictions == 3
    assert cal.n_matched == 2
    assert 0.0 <= cal.d_ece <= 1.0

    calibrator = DetectionScoreCalibrator()
    calibrator.fit(preds, gt)
    scaled = calibrator.transform_predictions(preds)
    assert len(scaled) == 2

    abstain = compute_detection_abstention(preds, gt, threshold=0.5)
    assert abstain["precision"] == pytest.approx(1.0)
    assert abstain["recall"] == pytest.approx(1.0)
    assert len(abstain["curve"]) == 9

    ood_preds = [
        DetectionPrediction(
            sample_id="o0",
            boxes=np.array([[0.0, 0.0, 5.0, 5.0]]),
            scores=np.array([0.1]),
            labels=np.array([1]),
        ),
        DetectionPrediction(
            sample_id="o1",
            boxes=np.zeros((0, 4)),
            scores=np.zeros(0),
            labels=np.zeros(0, dtype=int),
        ),
    ]
    ood = compute_detection_ood(preds, ood_preds, fp_threshold=0.5)
    assert ood["auroc"] == 1.0
    assert ood["ood_fp_per_image"] == 0.0
    assert ood["ood_empty_image_rate"] == 1.0
    ood_low = compute_detection_ood(preds, ood_preds, fp_threshold=0.05)
    assert ood_low["ood_empty_image_rate"] == 0.5


# ------------------------------------------------------- segmentation 4-pillar


def test_streaming_pixel_calibration_and_abstention() -> None:
    acc = StreamingPixelCalibrationAccumulator(n_bins=5, ignore_index=255)
    # 2 classes, 4x4 logits
    logits = np.zeros((2, 4, 4), dtype=np.float32)
    logits[1, :, :2] = 3.0
    logits[0, :, 2:] = 3.0
    gt = np.zeros((4, 4), dtype=np.int64)
    gt[:, :2] = 1
    gt[0, 0] = 255  # ignored

    acc.update(logits.argmax(axis=0), gt, semantic_logits=logits)
    res = acc.compute()
    assert res.n_pixels == 15
    assert res.pixel_accuracy == 1.0
    assert res.pixel_brier is not None and res.pixel_nll is not None

    # Streaming 50 high-res images succeeds cleanly
    big_acc = StreamingPixelCalibrationAccumulator(n_bins=10)
    big_logits = np.zeros((2, 128, 128), dtype=np.float32)
    big_logits[0] = 2.0
    big_gt = np.zeros((128, 128), dtype=np.int64)
    for _ in range(50):
        big_acc.update(big_logits.argmax(axis=0), big_gt, semantic_logits=big_logits)
    assert big_acc.compute().n_pixels == 50 * 128 * 128

    preds = [
        SegmentationPrediction(
            sample_id="s0",
            semantic_mask=logits.argmax(axis=0),
            pixel_confidence=np.full((4, 4), 0.9, dtype=np.float32),
            semantic_logits=logits,
        )
    ]
    samples = [SegmentationInput(sample_id="s0", image=None, mask=gt)]
    temp = fit_pixel_temperature(preds, [gt], ignore_index=255)
    assert temp > 0.0

    abstain = compute_segmentation_abstention(preds, samples, threshold=0.5)
    assert abstain["coverage"] == 1.0
    assert abstain["selective_miou"] == 1.0

    ood_logits = np.zeros((2, 4, 4), dtype=np.float32)  # max entropy / uniform
    ood_preds = [
        SegmentationPrediction(
            sample_id="o0",
            semantic_mask=np.zeros((4, 4), dtype=np.int64),
            pixel_confidence=np.full((4, 4), 0.5, dtype=np.float32),
            semantic_logits=ood_logits,
        )
    ]
    assert (
        pixel_uncertainty_map(logits, "entropy").mean()
        > pixel_uncertainty_map(ood_logits, "entropy").mean()
    )
    ood_res = compute_segmentation_ood(preds, ood_preds, method="msp")
    assert ood_res["auroc"] == 1.0


# ------------------------------------------------------------ e2e runner parity


def test_e2e_all_three_tasks(tmp_path: Path) -> None:
    # 1. Classification with conformal + faithfulness
    cls_root = tmp_path / "cls"
    for c in ("a", "b"):
        (cls_root / c).mkdir(parents=True)
        for i in range(4):
            Image.new("RGB", (16, 16), (200 if c == "a" else 20, 40, 40)).save(
                cls_root / c / f"{c}_{i}.png"
            )

    class TinyCls(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)
            self.fc = nn.Linear(4, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(torch.relu(self.conv(x)).mean(dim=(2, 3)))

    cls_cfg = EvaluationConfig.model_validate(
        {
            "task": "classification",
            "model": {"adapter": "torch_classifier", "class_names": ["a", "b"]},
            "dataset": {"kind": "image_folder", "root": str(cls_root), "batch_size": 4},
            "suite": {
                "attribution": ["saliency"],
                "calibration": ["ece", "conformal"],
            },
            "runtime": {
                "seed": 0,
                "device": "cpu",
                "output_dir": str(tmp_path / "runs_cls"),
                "max_samples_per_method": 2,
            },
        }
    )
    cls_report = TrustEvaluator(cls_cfg).evaluate(
        model=TinyCls(),
        transform=transforms.Compose([transforms.ToTensor()]),
    )
    assert "conformal" in cls_report.sections["calibration"]
    assert "conformal_coverage" in cls_report.summary()
    assert "attribution_faithfulness" in cls_report.sections
    assert "saliency" in cls_report.sections["attribution_faithfulness"]

    # 2. Detection 4-pillar e2e
    det_imgs = tmp_path / "det_imgs"
    det_ood = tmp_path / "det_ood"
    det_imgs.mkdir()
    det_ood.mkdir()
    records = []
    anns = []
    for i in range(4):
        im = Image.new("RGB", (32, 32), (100, 100, 100))
        ImageDraw.Draw(im).rectangle([4, 4, 20, 20], fill=(240, 20, 20))
        im.save(det_imgs / f"d_{i}.png")
        records.append(
            {"id": i + 1, "file_name": f"d_{i}.png", "width": 32, "height": 32}
        )
        anns.append(
            {
                "id": i + 1,
                "image_id": i + 1,
                "category_id": 1,
                "bbox": [4, 4, 16, 16],
                "area": 256,
                "iscrowd": 0,
            }
        )
    Image.new("RGB", (32, 32), (0, 0, 0)).save(det_ood / "ood_0.png")
    ann_file = tmp_path / "det_ann.json"
    ann_file.write_text(
        json.dumps(
            {
                "images": records,
                "categories": [{"id": 1, "name": "box"}],
                "annotations": anns,
            }
        ),
        encoding="utf-8",
    )

    class TinyDet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            s = torch.sigmoid(self.conv(x).mean()).reshape(1)
            return {
                "boxes": torch.tensor([[4.0, 4.0, 20.0, 20.0]]),
                "scores": s,
                "labels": torch.tensor([1]),
            }

    det_cfg = EvaluationConfig.model_validate(
        {
            "task": "detection",
            "model": {"adapter": "torch_detector"},
            "dataset": {"kind": "coco", "root": str(det_imgs), "batch_size": 2},
            "ood_dataset": {
                "kind": "image_folder",
                "root": str(det_ood),
                "batch_size": 2,
            },
            "suite": {
                "calibration": ["ece", "temperature_scaling"],
                "ood": ["msp"],
                "abstention": True,
                "attribution": ["box_grad_cam"],
            },
            "runtime": {
                "seed": 0,
                "device": "cpu",
                "output_dir": str(tmp_path / "runs_det"),
                "max_samples_per_method": 2,
            },
        }
    )
    det_report = DetectionEvaluator(det_cfg).evaluate(
        adapter=TorchDetectorAdapter(TinyDet(), transform=transforms.ToTensor()),
        annotations_path=ann_file,
        images_dir=det_imgs,
    )
    for sec in ("detection", "calibration", "ood", "abstention", "attribution"):
        assert sec in det_report.sections
    assert "faithfulness" in det_report.sections["attribution"]
    assert "d_ece" in det_report.summary()

    # 3. Segmentation 4-pillar e2e
    seg_imgs = tmp_path / "seg_imgs"
    seg_masks = tmp_path / "seg_masks"
    seg_imgs.mkdir()
    seg_masks.mkdir()
    for i in range(4):
        Image.new("RGB", (16, 16), (200, 50, 50)).save(seg_imgs / f"s_{i}.png")
        m = np.zeros((16, 16), dtype=np.uint8)
        m[:, 8:] = 1
        Image.fromarray(m).save(seg_masks / f"s_{i}.png")

    class TinySeg(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)
            self.head = nn.Conv2d(4, 2, 1)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"out": self.head(torch.relu(self.conv(x)))}

    seg_cfg = EvaluationConfig.model_validate(
        {
            "task": "segmentation",
            "model": {"adapter": "torch_segmentation", "num_classes": 2},
            "dataset": {"kind": "masks", "root": str(seg_imgs), "batch_size": 2},
            "ood_dataset": {
                "kind": "image_folder",
                "root": str(det_ood),
                "batch_size": 2,
            },
            "suite": {
                "calibration": ["ece", "temperature_scaling"],
                "ood": ["msp", "entropy"],
                "abstention": True,
                "attribution": ["mask_guided_grad_cam"],
            },
            "runtime": {
                "seed": 0,
                "device": "cpu",
                "output_dir": str(tmp_path / "runs_seg"),
                "max_samples_per_method": 2,
            },
        }
    )
    seg_report = SegmentationEvaluator(seg_cfg).evaluate(
        adapter=TorchSegmentationAdapter(
            TinySeg(), transform=transforms.ToTensor(), num_classes=2
        ),
        images_dir=seg_imgs,
        masks_dir=seg_masks,
    )
    for sec in ("segmentation", "calibration", "ood", "abstention", "attribution"):
        assert sec in seg_report.sections
    assert "faithfulness" in seg_report.sections["attribution"]
    assert "pixel_ece" in seg_report.summary()
