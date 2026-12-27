"""Tests for slice & failure analysis and single-file HTML Evidence Pack."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from torch import nn
from torchvision import transforms

from vision_trust.adapters.torch_classifier import TorchClassifierAdapter
from vision_trust.adapters.torch_detector import TorchDetectorAdapter
from vision_trust.adapters.torch_segmentation import TorchSegmentationAdapter
from vision_trust.config import EvaluationConfig
from vision_trust.core.protocol import DatasetSplitProtocol, EvaluationProtocol
from vision_trust.core.types import (
    DetectionInput,
    DetectionPrediction,
    SegmentationInput,
    SegmentationPrediction,
    TaskType,
)
from vision_trust.metrics.slices import (
    compute_classification_slices,
    compute_detection_slices,
    compute_segmentation_slices,
)
from vision_trust.reporting.artifacts import save_classification_failure_card
from vision_trust.reporting.report import TrustReport, generate_risk_callouts
from vision_trust.runner.detection import DetectionEvaluator
from vision_trust.runner.evaluator import TrustEvaluator
from vision_trust.runner.segmentation import SegmentationEvaluator
from vision_trust.storage.run_store import RunManifest

# ------------------------------------------------------- classification slices


def test_classification_slices_math_and_confusion_pairs() -> None:
    probs = np.array(
        [
            [0.95, 0.05],  # true 0, pred 0 (correct)
            [0.90, 0.10],  # true 0, pred 0 (correct)
            [0.10, 0.90],  # true 0, pred 1 (confident error)
            [0.05, 0.95],  # true 1, pred 1 (correct)
            [0.85, 0.15],  # true 1, pred 0 (confident error)
            [0.60, 0.40],  # unlabeled (-1), ignored
        ]
    )
    targets = np.array([0, 0, 0, 1, 1, -1])
    sample_ids = ["s0", "s1", "s2", "s3", "s4", "s5"]
    metadata = [
        {"lighting": "day"},
        {"lighting": "day"},
        {"lighting": "night"},
        {"lighting": "night"},
        {"lighting": "night"},
        {"lighting": "night"},
    ]

    res = compute_classification_slices(
        probs,
        targets,
        sample_ids,
        class_names=["cat", "dog"],
        metadata=metadata,
        slice_keys=["lighting"],
        top_k_failures=2,
    )

    assert res["highlights"]["n_labeled"] == 5
    assert res["highlights"]["n_errors"] == 2
    assert res["highlights"]["high_confidence_error_count"] == 2
    assert res["highlights"]["high_confidence_error_rate"] == pytest.approx(2 / 5)

    assert res["per_class"]["cat"]["n"] == 3
    assert res["per_class"]["cat"]["accuracy"] == pytest.approx(2 / 3)
    assert res["per_class"]["cat"]["underpowered"] is True
    assert res["per_class"]["dog"]["accuracy"] == pytest.approx(1 / 2)

    assert len(res["confusion_pairs"]) == 2
    assert res["worst_samples"][0]["sample_id"] == "s2"
    assert res["worst_samples"][0]["confidence"] == pytest.approx(0.90)
    assert res["worst_samples"][1]["sample_id"] == "s4"

    lighting = res["metadata_slices"]["lighting"]
    assert lighting["day"]["accuracy"] == pytest.approx(1.0)
    assert lighting["night"]["n"] == 3
    assert lighting["night"]["accuracy"] == pytest.approx(1 / 3)


# ------------------------------------------------------------ detection slices


def test_detection_slices_buckets_and_all_tide_categories() -> None:
    # Construct two images exercising all 7 TIDE categories:
    # correct, dupe, cls, loc, both, bkg, miss.
    gt_img0 = DetectionInput(
        sample_id="img0.png",
        image=None,
        boxes=np.array(
            [
                [0, 0, 20, 20],  # area=400 (small), cls 1 -> matched + dupe
                [
                    50,
                    50,
                    100,
                    100,
                ],  # area=2500 (medium), cls 1 -> cls error (pred cls 2)
                [
                    120,
                    120,
                    230,
                    230,
                ],  # area=12100 (large), cls 1 -> loc & both neighbor
                [300, 300, 340, 340],  # area=1600 (medium), cls 2 -> missed (FN)
            ],
            dtype=float,
        ),
        labels=np.array([1, 1, 1, 2], dtype=int),
        metadata={"scene": "urban"},
    )
    pred_img0 = DetectionPrediction(
        sample_id="img0.png",
        boxes=np.array(
            [
                [0, 0, 20, 20],  # correct (cls 1, IoU=1.0)
                [0, 0, 19, 19],  # dupe (cls 1, IoU>0.5 with used GT 0)
                [50, 50, 100, 100],  # cls (cls 2, IoU=1.0 with cls 1)
                [
                    120,
                    120,
                    185,
                    230,
                ],  # loc error (~0.41-0.59 IoU after override below)
                [120, 120, 165, 230],  # both (cls 2, IoU ~0.41 with cls 1)
                [400, 400, 430, 430],  # bkg (IoU=0.0)
            ],
            dtype=float,
        ),
        scores=np.array([0.95, 0.90, 0.85, 0.80, 0.75, 0.70], dtype=float),
        labels=np.array([1, 1, 2, 1, 2, 1], dtype=int),
    )
    # Adjust pred_img0 box[3] width so IoU is strictly in [0.1, 0.5): 45/110 = 0.409
    pred_img0.boxes[3] = np.array([120, 120, 165, 230], dtype=float)
    pred_img0.boxes[4] = np.array(
        [170, 120, 230, 230], dtype=float
    )  # width 60/110 = 0.545! Make width 45:
    pred_img0.boxes[4] = np.array(
        [185, 120, 230, 230], dtype=float
    )  # width 45/110 = 0.409

    gt_img1 = DetectionInput(
        sample_id="img1.png",
        image=None,
        boxes=np.array([[10, 10, 120, 120]], dtype=float),  # large
        labels=np.array([1], dtype=int),
        metadata={"scene": "highway"},
    )
    pred_img1 = DetectionPrediction(
        sample_id="img1.png",
        boxes=np.array([[10, 10, 120, 120]], dtype=float),
        scores=np.array([0.98], dtype=float),
        labels=np.array([1], dtype=int),
    )

    slices = compute_detection_slices(
        [pred_img0, pred_img1],
        [gt_img0, gt_img1],
        class_names={1: "car", 2: "person"},
        slice_keys=["scene"],
        score_threshold=0.25,
    )

    counts = slices["error_taxonomy"]["counts"]
    assert counts["correct"] == 2
    assert counts["dupe"] == 1
    assert counts["cls"] == 1
    assert counts["loc"] == 1
    assert counts["both"] == 1
    assert counts["bkg"] == 1
    assert counts["miss"] == 1
    assert slices["error_taxonomy"]["total_errors"] == 6

    assert slices["size_buckets"]["small"]["n_gt"] == 1
    assert slices["size_buckets"]["small"]["tp"] == 1
    assert slices["size_buckets"]["medium"]["n_gt"] == 2
    assert slices["size_buckets"]["large"]["n_gt"] == 2
    assert slices["worst_samples"][0]["sample_id"] == "img0.png"
    assert set(slices["metadata_slices"]["scene"]) == {"highway", "urban"}


# --------------------------------------------------------- segmentation slices


def test_segmentation_slices_boundary_vs_interior_and_ignore_index() -> None:
    gt = np.zeros((12, 12), dtype=np.int64)
    gt[3:9, 3:9] = 1
    gt[0, :] = 255  # ignore_index

    # Predict exact interior, but make mistakes strictly along class-1 boundary pixels.
    pred = gt.copy()
    pred[0, :] = 0
    pred[3, 3:9] = 0

    slices = compute_segmentation_slices(
        [SegmentationPrediction(sample_id="m0.png", semantic_mask=pred)],
        [
            SegmentationInput(
                sample_id="m0.png",
                image=None,
                mask=gt,
                ignore_index=255,
                metadata={"split_tag": "indoor"},
            )
        ],
        class_names={0: "bg", 1: "fg"},
        boundary_width=1,
        slice_keys=["split_tag"],
    )

    bvi = slices["boundary_vs_interior"]
    assert bvi["interior_accuracy"] == pytest.approx(1.0)
    assert bvi["interior_miou"] == pytest.approx(1.0)
    assert bvi["boundary_accuracy"] < 1.0
    assert bvi["boundary_interior_gap"] > 0.0
    assert "bg" in slices["per_class"] and "fg" in slices["per_class"]
    assert "indoor" in slices["metadata_slices"]["split_tag"]


# --------------------------------------------------------- evidence pack html


def test_evidence_pack_html_callouts_tabs_no_raw_json_and_portable(
    tmp_path: Path,
) -> None:
    card_img = tmp_path / "artifacts" / "failures" / "fail0.png"
    save_classification_failure_card(
        Image.new("RGB", (32, 32), color=(40, 80, 120)),
        card_img,
        true_label="cat",
        pred_label="dog",
        confidence=0.92,
        sample_id="cat_0.png",
    )
    assert Image.open(card_img).size[1] >= 192

    manifest = RunManifest(
        run_id="r_pack", created_at="now", task=TaskType.CLASSIFICATION
    )
    protocol = EvaluationProtocol(
        id_dataset=DatasetSplitProtocol(root="data", size=12, fingerprint="fp1")
    )
    report = TrustReport(
        manifest=manifest,
        summary_data={
            "accuracy": 0.65,
            "ece": 0.21,
            "estimates": {
                "accuracy": {
                    "value": 0.65,
                    "n": 12,
                    "ci_low": 0.39,
                    "ci_high": 0.85,
                    "method": "wilson",
                    "underpowered": True,
                }
            },
        },
        sections={
            "calibration": {
                "ece": 0.21,
                "temperature_scaling": {"before_ece": 0.21, "after_ece": 0.08},
            },
            "ood": {"msp": {"auroc": 0.55, "aupr": 0.52, "fpr_at_95_tpr": 0.72}},
            "robustness": {"relative_drop": 0.25},
            "attribution": {"saliency": [{"sample_id": "cat_0.png"}]},
            "attribution_sanity": {
                "saliency": {"method": "saliency", "passed": False, "statistic": 0.9}
            },
            "slices": {
                "task": "classification",
                "per_class": {"cat": {"n": 6, "accuracy": 0.5, "ece": 0.1}},
                "confusion_pairs": [
                    {"true_class": "cat", "pred_class": "dog", "count": 3, "rate": 0.5}
                ],
                "failure_gallery": [
                    {
                        "sample_id": "cat_0.png",
                        "true_name": "cat",
                        "pred_name": "dog",
                        "confidence": 0.92,
                        "image_path": "artifacts/failures/fail0.png",
                    }
                ],
                "highlights": {"high_confidence_error_rate": 0.25},
            },
        },
        protocol=protocol,
    )

    callouts = generate_risk_callouts(report.summary_data, report.sections)
    severities = {c["severity"] for c in callouts}
    assert {"critical", "warning", "info"}.issubset(severities)

    html_out = report.save_html(tmp_path / "report.html", base_dir=tmp_path)
    standalone = tmp_path / "standalone" / "report.html"
    standalone.parent.mkdir(parents=True, exist_ok=True)
    standalone.write_text(html_out.read_text(encoding="utf-8"), encoding="utf-8")
    text = standalone.read_text(encoding="utf-8")

    assert "Summary" in text
    assert "Calibration" in text
    assert "Provenance" in text
    assert "Automated Risk Callouts" in text
    assert "Failure Gallery" in text
    assert "failure-filter" in text
    assert "<pre>" not in text
    assert "data:image/png;base64," in text
    # Every <img> tag must use base64, never relative paths when embed_images=True.
    srcs = re.findall(r"<img\s+src='([^']+)'", text)
    assert len(srcs) == 1
    assert all(s.startswith("data:image/") for s in srcs)


def test_dashboard_tables_wrapped_no_nesting_and_beginner_guides() -> None:
    """Every table must be wrapped cleanly with no nested tables or raw leaks."""
    manifest = RunManifest(
        run_id="r_det_ui", created_at="now", task=TaskType.DETECTION, model_name="Det"
    )
    protocol = EvaluationProtocol(
        id_dataset=DatasetSplitProtocol(root="data", size=8, fingerprint="fp_det"),
        calibration_fit={"source": "id_dataset", "size": 4},
        calibration_eval={"source": "id_dataset", "size": 4},
    )
    report = TrustReport(
        manifest=manifest,
        summary_data={"map": 0.74, "d_ece": 0.17},
        sections={
            "detection": {"per_class_ap_named": {"person": 0.74}},
            "calibration": {"d_ece": 0.17, "temperature_scaling": {"scale": 1.1}},
            "attribution": {
                "records": [
                    {
                        "sample_id": "img0.png",
                        "method": "box_grad_cam",
                        "region_id": "box:0",
                        "overlay": "/very/long/secret/local/path/overlay_0.png",
                        "target_layer": "backbone.fpn.0",
                        "energy_in_box": 0.81,
                        "pointing_game_hit": True,
                    }
                ],
                "faithfulness": {
                    "mean_energy_in_box": 0.81,
                    "pointing_game_accuracy": 1.0,
                },
            },
            "slices": {
                "task": "detection",
                "size_buckets": {
                    "small": {
                        "n_gt": 0,
                        "tp": 0,
                        "fp": 0,
                        "fn": 0,
                        "precision": 0.0,
                        "recall": 0.0,
                        "ap50": 0.0,
                        "underpowered": True,
                    },
                    "large": {
                        "n_gt": 5,
                        "tp": 4,
                        "fp": 1,
                        "fn": 1,
                        "precision": 0.8,
                        "recall": 0.8,
                        "ap50": 0.85,
                        "underpowered": True,
                    },
                },
                "error_taxonomy": {
                    "counts": {
                        "correct": 4,
                        "cls": 0,
                        "loc": 0,
                        "both": 0,
                        "dupe": 0,
                        "bkg": 1,
                        "miss": 1,
                    },
                    "error_fractions": {"bkg": 0.5, "miss": 0.5},
                    "total_errors": 2,
                    "dominant_error": "bkg",
                },
            },
        },
        protocol=protocol,
    )
    html_text = report.to_html()

    # Zero <pre> dumps and zero nested tables inside any single table cell.
    assert "<pre>" not in html_text
    assert not re.search(
        r"<td\b[^>]*>(?:(?!</td>).)*?<table\b", html_text, flags=re.DOTALL
    )

    # Every <table class='metrics'> must sit directly inside .table-wrap.
    n_tables = html_text.count("<table class='metrics'")
    n_wraps = html_text.count("<div class='table-wrap'><table class='metrics'")
    assert n_tables > 5
    assert n_tables == n_wraps

    # Raw filesystem overlay path must not leak into HTML cells.
    assert "/very/long/secret/local/path/overlay_0.png" not in html_text
    assert "<th class='num'>" in html_text

    # Beginner guides & glossary UI elements present.
    assert "toggle-guides" in html_text
    assert "glossary-filter" in html_text
    assert "Plain-English Analogy:" in html_text or "Everyday analogy:" in html_text
    assert "Metric &amp; Parameter Dictionary" in html_text


# ------------------------------------------------------ end-to-end 3-task wire


def test_classification_runner_populates_slices_and_gallery(tmp_path: Path) -> None:
    ds_root = tmp_path / "ds"
    for cls_idx, cname in enumerate(("c0", "c1")):
        cdir = ds_root / cname
        cdir.mkdir(parents=True)
        for i in range(6):
            color = (220, 20, 20) if cls_idx == 0 else (20, 20, 220)
            Image.new("RGB", (24, 24), color=color).save(cdir / f"{cname}_{i}.png")

    class TinyClf(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
            self.relu = nn.ReLU()
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(4, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.pool(self.relu(self.conv(x))).flatten(1)
            return self.fc(h)

    cfg = EvaluationConfig.model_validate(
        {
            "task": "classification",
            "model": {"adapter": "torch_classifier", "class_names": ["c0", "c1"]},
            "dataset": {"root": str(ds_root), "batch_size": 4},
            "suite": {"calibration": ["ece"], "failure_gallery_k": 4},
            "runtime": {"output_dir": str(tmp_path / "runs"), "device": "cpu"},
        }
    )
    tfm = transforms.Compose([transforms.ToTensor()])
    adapter = TorchClassifierAdapter(TinyClf(), transform=tfm, device="cpu")
    report = TrustEvaluator(cfg).evaluate(adapter=adapter)

    assert "slices" in report.sections
    run_dir = Path(cfg.runtime.output_dir) / report.manifest.run_id
    assert (run_dir / "metrics" / "slices.json").exists()
    slices = json.loads(
        (run_dir / "metrics" / "slices.json").read_text(encoding="utf-8")
    )
    assert set(slices["per_class"]) == {"c0", "c1"}


def test_detection_and_segmentation_runners_populate_slices(tmp_path: Path) -> None:
    # 1. Detection
    det_img_dir = tmp_path / "det_imgs"
    det_img_dir.mkdir()
    Image.new("RGB", (64, 64), color=(80, 80, 80)).save(det_img_dir / "d0.png")
    ann_path = tmp_path / "ann.json"
    ann_path.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "d0.png", "width": 64, "height": 64}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}
                ],
                "categories": [{"id": 1, "name": "box"}],
            }
        ),
        encoding="utf-8",
    )

    class TinyDet(nn.Module):
        def forward(self, images: list[torch.Tensor]) -> dict[str, torch.Tensor]:
            del images
            return {
                "boxes": torch.tensor([[12.0, 12.0, 32.0, 32.0]]),
                "scores": torch.tensor([0.9]),
                "labels": torch.tensor([1]),
            }

    det_cfg = EvaluationConfig.model_validate(
        {
            "task": "detection",
            "model": {"adapter": "torch_detector"},
            "dataset": {"root": str(det_img_dir), "batch_size": 1},
            "runtime": {"output_dir": str(tmp_path / "det_runs"), "device": "cpu"},
        }
    )
    det_report = DetectionEvaluator(det_cfg).evaluate(
        adapter=TorchDetectorAdapter(
            TinyDet(), transform=transforms.ToTensor(), device="cpu"
        ),
        annotations_path=ann_path,
        images_dir=det_img_dir,
    )
    assert "slices" in det_report.sections
    assert "size_buckets" in det_report.sections["slices"]
    assert "error_taxonomy" in det_report.sections["slices"]

    # 2. Segmentation
    seg_imgs = tmp_path / "seg_imgs"
    seg_masks = tmp_path / "seg_masks"
    seg_imgs.mkdir()
    seg_masks.mkdir()
    img = Image.new("RGB", (16, 16), color=(20, 20, 20))
    ImageDraw.Draw(img).rectangle([4, 4, 12, 12], fill=(200, 200, 200))
    img.save(seg_imgs / "s0.png")
    gt_arr = np.zeros((16, 16), dtype=np.uint8)
    gt_arr[4:12, 4:12] = 1
    Image.fromarray(gt_arr, mode="L").save(seg_masks / "s0.png")

    class TinySeg(nn.Module):
        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            b, _, h, w = x.shape
            logits = torch.zeros((b, 2, h, w))
            logits[:, 0] = 1.0
            logits[:, 1, 5:12, 5:12] = 3.0
            return {"out": logits}

    seg_cfg = EvaluationConfig.model_validate(
        {
            "task": "segmentation",
            "model": {"adapter": "torch_segmentation", "class_names": ["bg", "fg"]},
            "dataset": {"root": str(seg_imgs), "batch_size": 1},
            "runtime": {"output_dir": str(tmp_path / "seg_runs"), "device": "cpu"},
        }
    )
    seg_report = SegmentationEvaluator(seg_cfg).evaluate(
        adapter=TorchSegmentationAdapter(
            TinySeg(), transform=transforms.ToTensor(), device="cpu"
        ),
        images_dir=seg_imgs,
        masks_dir=seg_masks,
    )
    assert "slices" in seg_report.sections
    assert "boundary_vs_interior" in seg_report.sections["slices"]
    seg_run_dir = Path(seg_cfg.runtime.output_dir) / seg_report.manifest.run_id
    assert (seg_run_dir / "artifacts" / "failures").exists()


def test_plots_preserve_active_matplotlib_backend(tmp_path: Path) -> None:
    """Plotting helpers must use offscreen FigureCanvasAgg without mutating backend."""
    import matplotlib

    from vision_trust.reporting.plots import save_reliability_diagram

    before = matplotlib.get_backend()
    out = save_reliability_diagram(
        {"confidences": [0.5, 0.9], "accuracies": [0.5, 0.85], "counts": [10, 20]},
        tmp_path / "rel.png",
    )
    assert out.exists() and out.stat().st_size > 0
    assert matplotlib.get_backend() == before


def test_detection_and_segmentation_empty_target_slices() -> None:
    """Empty-target edge cases must report exact false-positive counts and rates."""
    # Detection: 2 empty-target images (1 with 2 false boxes, 1 clean) + 1 non-empty
    det_targets = [
        DetectionInput(
            sample_id="empty_fp",
            image=None,
            boxes=np.zeros((0, 4), dtype=float),
            labels=np.zeros((0,), dtype=int),
        ),
        DetectionInput(
            sample_id="empty_clean",
            image=None,
            boxes=np.zeros((0, 4), dtype=float),
            labels=np.zeros((0,), dtype=int),
        ),
        DetectionInput(
            sample_id="nonempty",
            image=None,
            boxes=np.array([[10.0, 10.0, 40.0, 40.0]]),
            labels=np.array([1]),
        ),
    ]
    det_preds = [
        DetectionPrediction(
            sample_id="empty_fp",
            boxes=np.array([[5.0, 5.0, 20.0, 20.0], [25.0, 25.0, 35.0, 35.0]]),
            scores=np.array([0.85, 0.60]),
            labels=np.array([1, 1]),
        ),
        DetectionPrediction(
            sample_id="empty_clean",
            boxes=np.array([[1.0, 1.0, 5.0, 5.0]]),
            scores=np.array([0.10]),  # below score_threshold=0.25 -> ignored
            labels=np.array([1]),
        ),
        DetectionPrediction(
            sample_id="nonempty",
            boxes=np.array([[10.0, 10.0, 40.0, 40.0]]),
            scores=np.array([0.95]),
            labels=np.array([1]),
        ),
    ]
    det_slices = compute_detection_slices(det_preds, det_targets, score_threshold=0.25)
    et_det = det_slices["empty_targets"]
    assert et_det["n_empty_images"] == 2
    assert et_det["n_nonempty_images"] == 1
    assert et_det["n_images_with_fp"] == 1
    assert et_det["empty_fp_rate"] == pytest.approx(0.5)
    assert et_det["total_empty_fps"] == 2
    assert et_det["mean_fps_per_empty_image"] == pytest.approx(1.0)

    # Segmentation: 2 all-background images (1 with 25% false FG, 1 clean) + 1 non-empty
    empty_gt = np.zeros((4, 4), dtype=np.int64)
    empty_gt[0, 0] = 255  # ignore_index ignored properly (15 valid pixels)
    fp_pred = np.zeros((4, 4), dtype=np.int64)
    fp_pred[1, :3] = 1  # 3 false FG pixels out of 15 valid -> 0.20
    fp_pred[0, 0] = 1  # inside ignore_index -> must not count

    clean_gt = np.zeros((4, 4), dtype=np.int64)
    clean_pred = np.zeros((4, 4), dtype=np.int64)

    fg_gt = np.zeros((4, 4), dtype=np.int64)
    fg_gt[2:, 2:] = 1
    seg_targets = [
        SegmentationInput(sample_id="s_empty_fp", image=None, mask=empty_gt),
        SegmentationInput(sample_id="s_empty_ok", image=None, mask=clean_gt),
        SegmentationInput(sample_id="s_fg", image=None, mask=fg_gt),
    ]
    seg_preds = [
        SegmentationPrediction(sample_id="s_empty_fp", semantic_mask=fp_pred),
        SegmentationPrediction(sample_id="s_empty_ok", semantic_mask=clean_pred),
        SegmentationPrediction(sample_id="s_fg", semantic_mask=fg_gt.copy()),
    ]
    seg_slices = compute_segmentation_slices(seg_preds, seg_targets, ignore_index=255)
    et_seg = seg_slices["empty_targets"]
    assert et_seg["n_empty_images"] == 2
    assert et_seg["n_nonempty_images"] == 1
    assert et_seg["n_images_with_fp"] == 1
    assert et_seg["empty_fp_rate"] == pytest.approx(0.5)
    assert et_seg["mean_fp_pixel_fraction"] == pytest.approx(0.10)


def test_html_failure_gallery_pairs_heatmaps_and_renders_empty_targets(
    tmp_path: Path,
) -> None:
    """Failure cards with matching attribution overlays must render side by side."""
    fail_path = tmp_path / "artifacts" / "failures" / "f0.png"
    attr_path = tmp_path / "artifacts" / "attribution" / "grad_cam_img0.png"
    fail_path.parent.mkdir(parents=True, exist_ok=True)
    attr_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=(180, 40, 40)).save(fail_path)
    Image.new("RGB", (64, 64), color=(40, 180, 180)).save(attr_path)

    manifest = RunManifest(
        run_id="r_pair",
        created_at="now",
        task=TaskType.DETECTION,
        artifacts={
            "failure_00_img0.png": "artifacts/failures/f0.png",
            "box_attribution_box_grad_cam_img0.png_box_0": (
                "artifacts/attribution/grad_cam_img0.png"
            ),
        },
    )
    report = TrustReport(
        manifest=manifest,
        summary_data={"map": 0.72},
        sections={
            "slices": {
                "task": "detection",
                "empty_targets": {
                    "n_empty_images": 4,
                    "n_nonempty_images": 16,
                    "n_images_with_fp": 2,
                    "empty_fp_rate": 0.5,
                    "total_empty_fps": 3,
                    "mean_fps_per_empty_image": 0.75,
                },
                "failure_gallery": [
                    {
                        "sample_id": "img0.png",
                        "tp": 0,
                        "fp": 2,
                        "fn": 1,
                        "f1": 0.0,
                        "image_path": "artifacts/failures/f0.png",
                    }
                ],
            }
        },
    )
    callouts = generate_risk_callouts(report.summary_data, report.sections)
    assert any("Empty-target false positives" in c["title"] for c in callouts)

    html_text = report.to_html(base_dir=tmp_path)
    assert "failure-grid has-paired" in html_text
    assert "fc-pair" in html_text
    assert "What failed" in html_text
    assert "Why (Box Grad CAM)" in html_text
    assert "Empty-Target Edge Case (Background-Only Images)" in html_text


def test_html_detection_abstention_risk_and_ui_polish(tmp_path: Path) -> None:
    from PIL import Image

    from vision_trust.reporting.artifacts import _SEGMENT_PALETTE
    from vision_trust.reporting.glossary import METRIC_GUIDE
    from vision_trust.reporting.report import _pretty_title, _render_kpi_strip

    # 1. Distinct high-contrast colors for first two instance masks in palette
    c1 = np.array(_SEGMENT_PALETTE[1], dtype=float)
    c2 = np.array(_SEGMENT_PALETTE[2], dtype=float)
    assert float(np.linalg.norm(c1 - c2)) > 150.0

    # 2. _pretty_title strips embedded extensions & collapses redundant prefixes
    assert (
        _pretty_title("box_attribution_box_grad_cam_FudanPed00001.png_box_0")
        == "Box Attribution Grad CAM Fudanped00001 Box 0"
    )

    # 3. KPI strip hints do not clip mid-parenthetical
    kpi_html = _render_kpi_strip({"map": 0.824, "d_ece": 0.12, "auroc": 0.91})
    assert "(1.00 =..." not in kpi_html
    assert "(1.00 = exact boxes)." in kpi_html

    # 4. All 13 secondary metrics have plain-English glossary definitions
    for key in (
        "score_threshold",
        "precision",
        "recall",
        "f1",
        "fp_per_image",
        "n_kept",
        "n_total_predictions",
        "n_ground_truth",
        "selective_accuracy",
        "selective_pixel_accuracy",
        "has_boundaries",
        "brightness",
        "n",
    ):
        assert key in METRIC_GUIDE

    # 5. HTML report: detection abstention risk = 1 - precision, black-box layer label,
    # perfect failure card label, and deduplicated robustness drop row.
    img_rel = "artifacts/failures/ok.png"
    (tmp_path / "artifacts" / "failures").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), (20, 40, 60)).save(tmp_path / img_rel)

    report = TrustReport(
        manifest=RunManifest(
            run_id="r_polish",
            created_at="now",
            task=TaskType.DETECTION,
        ),
        summary_data={"map": 0.85},
        sections={
            "abstention": {
                "threshold": 0.5,
                "precision": 2.0 / 3.0,
                "coverage": 0.75,
                "curve": [
                    {
                        "threshold": 0.5,
                        "coverage": 0.75,
                        "precision": 2.0 / 3.0,
                        "n_kept": 3,
                    },
                    {
                        "threshold": 0.9,
                        "coverage": 0.0,
                        "precision": 0.0,
                        "n_kept": 0,
                    },
                ],
            },
            "robustness": {
                "clean_metric": 0.85,
                "mean_corrupted_metric": 0.75,
                "absolute_drop": 0.10,
                "relative_drop": 0.10,
                "relative_drop_ratio": 0.10 / 0.85,
            },
            "attribution": {
                "records": [
                    {
                        "sample_id": "ok.png",
                        "method": "d_rise",
                        "region_id": "box:0",
                        "energy_in_box": 0.75,
                        "pointing_game_hit": True,
                    }
                ]
            },
            "slices": {
                "task": "detection",
                "failure_gallery": [
                    {
                        "sample_id": "ok.png",
                        "tp": 2,
                        "fp": 0,
                        "fn": 0,
                        "f1": 1.0,
                        "image_path": img_rel,
                    }
                ],
            },
        },
    )
    html_out = report.to_html(base_dir=tmp_path)
    assert "0.3333" in html_out  # 1 - 2/3 false-discovery risk on detection curve
    assert "— (black-box)" in html_out
    assert "Prediction overlay (no errors)" in html_out
    # Duplicate relative_drop row hidden in robustness table (only glossary keeps key)
    rob_chunk = html_out.split("data-section='robustness'")[1].split("</section>")[0]
    assert "absolute_drop" in rob_chunk
    assert "<code>relative_drop</code>" not in rob_chunk
