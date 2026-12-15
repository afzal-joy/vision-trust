"""Tests for native instance segmentation support."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from vision_trust.adapters.callable_adapter import CallableDetectorAdapter
from vision_trust.adapters.torch_detector import TorchDetectorAdapter
from vision_trust.config import EvaluationConfig
from vision_trust.core.types import DetectionInput, DetectionPrediction
from vision_trust.data.coco_detection import load_coco_detection
from vision_trust.metrics.instance_segmentation import (
    compute_instance_mask_boundary_metrics,
    compute_instance_segmentation_metrics,
    compute_mask_calibration,
    mask_iou,
)
from vision_trust.reporting.artifacts import save_detection_overlay
from vision_trust.runner.detection import DetectionEvaluator


def _square_mask(h: int, w: int, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def _encode_uncompressed_rle(mask: np.ndarray) -> dict[str, object]:
    flat = mask.T.reshape(-1)
    counts: list[int] = []
    cur = False
    run = 0
    for val in flat:
        if bool(val) == cur:
            run += 1
        else:
            counts.append(run)
            cur = bool(val)
            run = 1
    counts.append(run)
    return {"counts": counts, "size": [int(mask.shape[0]), int(mask.shape[1])]}


def test_mask_iou_and_map_exact() -> None:
    m1 = _square_mask(20, 20, 2, 2, 10, 10)
    m2 = _square_mask(20, 20, 6, 2, 14, 10)
    ious = mask_iou(m1, np.stack([m1, m2], axis=0))
    assert np.isclose(ious[0], 1.0)
    # 4x8 overlap / (64 + 64 - 32 = 96) = 32/96 = 1/3
    assert np.isclose(ious[1], 1.0 / 3.0)

    gt = DetectionInput(
        sample_id="s1.png",
        image=Image.new("RGB", (20, 20)),
        boxes=np.array([[2, 2, 10, 10], [10, 10, 18, 18]], dtype=float),
        labels=np.array([1, 1], dtype=int),
        masks=np.stack(
            [_square_mask(20, 20, 2, 2, 10, 10), _square_mask(20, 20, 10, 10, 18, 18)],
            axis=0,
        ),
    )
    pred = DetectionPrediction(
        sample_id="s1.png",
        boxes=np.array([[2, 2, 10, 10], [10, 10, 18, 18]], dtype=float),
        scores=np.array([0.95, 0.85], dtype=float),
        labels=np.array([1, 1], dtype=int),
        masks=gt.masks.copy(),
    )
    metrics = compute_instance_segmentation_metrics([pred], [gt])
    assert np.isclose(metrics.mask_map, 1.0)
    assert np.isclose(metrics.mask_map50, 1.0)
    assert np.isclose(metrics.mask_map75, 1.0)

    cal = compute_mask_calibration([pred], [gt])
    assert cal.n_predictions == 2
    assert cal.n_matched == 2
    assert cal.d_ece < 0.15

    boundary = compute_instance_mask_boundary_metrics([pred], [gt])
    assert boundary["n_matched_instances"] == 2
    assert np.isclose(boundary["mean_mask_iou"], 1.0)
    assert np.isclose(boundary["mean_boundary_interior_gap"], 0.0)


def test_coco_polygon_and_rle_decode(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    img_path = img_dir / "a.png"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(img_path)

    gt_box_mask = _square_mask(32, 32, 4, 4, 14, 14)
    ann_path = tmp_path / "coco.json"
    ann_path.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "a.png", "width": 32, "height": 32}],
                "categories": [{"id": 1, "name": "thing"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [4, 4, 10, 10],
                        "segmentation": [[4, 4, 14, 4, 14, 14, 4, 14]],
                    },
                    {
                        "id": 2,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [4, 4, 10, 10],
                        "segmentation": _encode_uncompressed_rle(gt_box_mask),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    samples, cats = load_coco_detection(ann_path, img_dir, load_masks=True)
    assert cats == {1: "thing"}
    assert samples[0].masks is not None
    assert samples[0].masks.shape == (2, 32, 32)
    # RLE decode should match gt_box_mask identically.
    assert np.array_equal(samples[0].masks[1], gt_box_mask)
    # Polygon rasterization fills the box interior cleanly.
    assert float(samples[0].masks[0].sum()) >= 80


def test_torch_detector_squeezes_maskrcnn_4d_masks() -> None:
    import torch
    from torch import nn

    class _FakeMaskRCNN(nn.Module):
        def forward(self, _x: torch.Tensor) -> list[dict[str, torch.Tensor]]:
            m = torch.zeros((1, 1, 16, 16), dtype=torch.float32)
            m[0, 0, 2:10, 2:10] = 0.9
            return [
                {
                    "boxes": torch.tensor([[2.0, 2.0, 10.0, 10.0]]),
                    "scores": torch.tensor([0.92]),
                    "labels": torch.tensor([1]),
                    "masks": m,
                }
            ]

    adapter = TorchDetectorAdapter(
        _FakeMaskRCNN(),
        transform=lambda img: torch.zeros((3, 16, 16), dtype=torch.float32),
        score_threshold=0.5,
    )
    preds = adapter.predict([DetectionInput("x.png", Image.new("RGB", (16, 16)))])
    assert preds[0].masks is not None
    assert preds[0].masks.shape == (1, 16, 16)
    assert preds[0].masks.dtype == bool


def test_detection_evaluator_instance_end_to_end_report(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    polys = [[4, 4, 24, 4, 24, 24, 4, 24], [28, 28, 52, 28, 52, 52, 28, 52]]
    images_meta = []
    annotations_meta = []
    for idx in range(4):
        fname = f"img_{idx}.png"
        Image.new("RGB", (64, 64), (40 + idx * 10, 60, 80)).save(img_dir / fname)
        images_meta.append(
            {"id": idx + 1, "file_name": fname, "width": 64, "height": 64}
        )
        poly = polys[idx % 2]
        x1, y1, x2, y2 = poly[0], poly[1], poly[4], poly[5]
        annotations_meta.append(
            {
                "id": idx + 1,
                "image_id": idx + 1,
                "category_id": 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "segmentation": _encode_uncompressed_rle(
                    _square_mask(64, 64, x1, y1, x2, y2)
                ),
            }
        )
    ann_path = tmp_path / "inst.json"
    ann_path.write_text(
        json.dumps(
            {
                "images": images_meta,
                "categories": [{"id": 1, "name": "object"}],
                "annotations": annotations_meta,
            }
        ),
        encoding="utf-8",
    )

    loaded, _ = load_coco_detection(ann_path, img_dir, load_masks=True)
    by_size = {id_i.sample_id: id_i for id_i in loaded}

    def _perfect_with_mask(img: Image.Image) -> dict[str, np.ndarray]:
        # Match by top-left pixel shade we painted above!
        idx = int((np.asarray(img)[0, 0, 0] - 40) // 10)
        sample = by_size[f"img_{idx}.png"]
        assert sample.boxes is not None and sample.masks is not None
        return {
            "boxes": sample.boxes.copy(),
            "scores": np.array([0.92] * len(sample.boxes), dtype=float),
            "labels": np.array([1] * len(sample.boxes), dtype=int),
            "masks": sample.masks.copy(),
        }

    cfg = EvaluationConfig.model_validate(
        {
            "task": "detection",
            "dataset": {"kind": "coco", "root": str(img_dir), "batch_size": 2},
            "suite": {"calibration": ["ece"], "robustness": [], "attribution": []},
            "runtime": {
                "output_dir": str(tmp_path / "runs"),
                "save_artifacts": "standard",
                "bootstrap_resamples": 20,
            },
        }
    )
    report = DetectionEvaluator(cfg).evaluate(
        adapter=CallableDetectorAdapter(_perfect_with_mask),
        annotations_path=ann_path,
        images_dir=img_dir,
    )
    summary = report.summary()
    assert summary["mask_map"] >= 0.99
    assert summary["mask_map50"] >= 0.99
    assert "instance_segmentation" in report.sections
    html = report.save_html(
        tmp_path / "runs" / report.manifest.run_id / "report.html",
        base_dir=tmp_path / "runs" / report.manifest.run_id,
    )
    text = html.read_text(encoding="utf-8")
    assert "Instance Segmentation" in text
    assert "Instance Mask mAP" in text
    assert text.count("data-section='instance_segmentation'") == 1

    ov = save_detection_overlay(
        Image.new("RGB", (64, 64)),
        loaded[0].boxes,
        loaded[0].labels,
        np.array([0.92]),
        tmp_path / "ov.png",
        gt_boxes=loaded[0].boxes,
        pred_masks=loaded[0].masks,
        gt_masks=loaded[0].masks,
    )
    assert ov.exists()
