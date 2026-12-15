"""End-to-end tests for detection and segmentation evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

from vision_trust.adapters.torch_detector import TorchDetectorAdapter
from vision_trust.adapters.torch_segmentation import TorchSegmentationAdapter
from vision_trust.config import EvaluationConfig
from vision_trust.runner.detection import DetectionEvaluator
from vision_trust.runner.segmentation import SegmentationEvaluator


def _tensor(image: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255


# ---------------------------------------------------------------- detection


def _write_detection_fixture(root: Path) -> tuple[Path, Path]:
    images_dir = root / "images"
    images_dir.mkdir(parents=True)
    records = []
    for index in range(3):
        image = Image.new("RGB", (64, 64), color=(120, 120, 120))
        draw = ImageDraw.Draw(image)
        draw.rectangle([10, 10, 30, 30], fill=(240, 60, 60))
        name = f"img_{index}.png"
        image.save(images_dir / name)
        records.append({"id": index + 1, "file_name": name, "width": 64, "height": 64})

    annotations = {
        "images": records,
        "categories": [{"id": 1, "name": "square"}],
        "annotations": [
            {
                "id": i + 1,
                "image_id": i + 1,
                "category_id": 1,
                "bbox": [10, 10, 20, 20],
                "area": 400,
                "iscrowd": 0,
            }
            for i in range(3)
        ],
    }
    ann_path = root / "instances.json"
    ann_path.write_text(json.dumps(annotations), encoding="utf-8")
    return ann_path, images_dir


class PerfectDetector(nn.Module):
    """Returns the known ground-truth box for every image."""

    def forward(self, x):  # noqa: ANN001
        return {
            "boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0]]),
            "scores": torch.tensor([0.95]),
            "labels": torch.tensor([1]),
        }


class NoDetector(nn.Module):
    def forward(self, x):  # noqa: ANN001
        return {
            "boxes": torch.zeros((0, 4)),
            "scores": torch.zeros(0),
            "labels": torch.zeros(0, dtype=torch.long),
        }


def _detection_config(out_dir: Path, robustness: list[str]) -> EvaluationConfig:
    return EvaluationConfig.model_validate(
        {
            "task": "detection",
            "model": {"adapter": "torch_detector"},
            "dataset": {"kind": "coco", "root": "ignored", "batch_size": 2},
            "suite": {"robustness": robustness},
            "runtime": {
                "seed": 3,
                "device": "cpu",
                "output_dir": str(out_dir),
                "save_artifacts": "summary",
            },
        }
    )


def test_detection_e2e_perfect_model(tmp_path: Path) -> None:
    ann_path, images_dir = _write_detection_fixture(tmp_path)
    adapter = TorchDetectorAdapter(PerfectDetector(), transform=_tensor)
    report = DetectionEvaluator(_detection_config(tmp_path / "runs", [])).evaluate(
        adapter=adapter,
        annotations_path=ann_path,
        images_dir=images_dir,
    )

    assert report.summary()["map"] == 1.0
    assert report.summary()["map50"] == 1.0
    run_dir = tmp_path / "runs" / report.manifest.run_id
    assert (run_dir / "report.json").exists()
    assert (run_dir / "report.html").exists()
    assert (run_dir / "metrics" / "detection.json").exists()
    assert (run_dir / "protocol.json").exists()
    assert report.sections["detection"]["n_ground_truth"] == 3
    assert report.manifest.dataset_fingerprint != "unknown"


def test_detection_e2e_missing_detections(tmp_path: Path) -> None:
    ann_path, images_dir = _write_detection_fixture(tmp_path)
    adapter = TorchDetectorAdapter(NoDetector(), transform=_tensor)
    report = DetectionEvaluator(_detection_config(tmp_path / "runs", [])).evaluate(
        adapter=adapter, annotations_path=ann_path, images_dir=images_dir
    )
    assert report.summary()["map"] == 0.0


def test_detection_e2e_with_robustness(tmp_path: Path) -> None:
    ann_path, images_dir = _write_detection_fixture(tmp_path)
    adapter = TorchDetectorAdapter(PerfectDetector(), transform=_tensor)
    report = DetectionEvaluator(
        _detection_config(tmp_path / "runs", ["gaussian_noise"])
    ).evaluate(adapter=adapter, annotations_path=ann_path, images_dir=images_dir)
    robustness = report.sections["robustness"]
    assert robustness["metric"] == "map"
    assert set(robustness["by_corruption"]["gaussian_noise"]) == {1, 2, 3, 4, 5}


# ------------------------------------------------------------- segmentation


def _write_segmentation_fixture(root: Path) -> tuple[Path, Path]:
    images_dir = root / "images"
    masks_dir = root / "masks"
    images_dir.mkdir(parents=True)
    masks_dir.mkdir(parents=True)
    for index in range(2):
        image = Image.new("RGB", (16, 16), color=(200, 200, 200))
        image.save(images_dir / f"img_{index}.png")
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[:, 8:] = 1
        Image.fromarray(mask).save(masks_dir / f"img_{index}.png")
    return images_dir, masks_dir


class HalfMaskSegmenter(nn.Module):
    """Predicts class 1 for the left half; ground truth is the right half."""

    def forward(self, x):  # noqa: ANN001
        logits = torch.zeros(1, 2, 16, 16)
        logits[:, 1, :, :8] = 5.0
        logits[:, 0, :, 8:] = 5.0
        return logits


class PerfectSegmenter(nn.Module):
    def forward(self, x):  # noqa: ANN001
        logits = torch.zeros(1, 2, 16, 16)
        logits[:, 1, :, 8:] = 5.0
        logits[:, 0, :, :8] = 5.0
        return logits


def _segmentation_config(out_dir: Path, robustness: list[str]) -> EvaluationConfig:
    return EvaluationConfig.model_validate(
        {
            "task": "segmentation",
            "model": {"adapter": "torch_segmentation", "num_classes": 2},
            "dataset": {"kind": "masks", "root": "ignored", "batch_size": 2},
            "suite": {"robustness": robustness},
            "runtime": {
                "seed": 3,
                "device": "cpu",
                "output_dir": str(out_dir),
                "save_artifacts": "summary",
            },
        }
    )


def test_segmentation_e2e_perfect_model(tmp_path: Path) -> None:
    images_dir, masks_dir = _write_segmentation_fixture(tmp_path)
    adapter = TorchSegmentationAdapter(PerfectSegmenter(), transform=_tensor)
    report = SegmentationEvaluator(
        _segmentation_config(tmp_path / "runs", [])
    ).evaluate(adapter=adapter, images_dir=images_dir, masks_dir=masks_dir)

    assert report.summary()["miou"] == 1.0
    assert report.summary()["pixel_accuracy"] == 1.0
    run_dir = tmp_path / "runs" / report.manifest.run_id
    assert (run_dir / "metrics" / "segmentation.json").exists()
    assert (run_dir / "report.html").exists()


def test_segmentation_e2e_half_wrong(tmp_path: Path) -> None:
    images_dir, masks_dir = _write_segmentation_fixture(tmp_path)
    adapter = TorchSegmentationAdapter(HalfMaskSegmenter(), transform=_tensor)
    report = SegmentationEvaluator(
        _segmentation_config(tmp_path / "runs", [])
    ).evaluate(adapter=adapter, images_dir=images_dir, masks_dir=masks_dir)

    # Predictions are the exact inverse of the target: zero IoU for both classes.
    assert report.summary()["miou"] == 0.0
    assert report.summary()["pixel_accuracy"] == 0.0


def test_segmentation_e2e_with_robustness(tmp_path: Path) -> None:
    images_dir, masks_dir = _write_segmentation_fixture(tmp_path)
    adapter = TorchSegmentationAdapter(PerfectSegmenter(), transform=_tensor)
    report = SegmentationEvaluator(
        _segmentation_config(tmp_path / "runs", ["brightness"])
    ).evaluate(adapter=adapter, images_dir=images_dir, masks_dir=masks_dir)

    robustness = report.sections["robustness"]
    assert robustness["metric"] == "miou"
    assert set(robustness["by_corruption"]["brightness"]) == {1, 2, 3, 4, 5}
