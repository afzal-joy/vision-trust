"""End-to-end real-data trust evaluation using built-in turnkey adapters.

Demonstrates 3-line evaluation across Faster R-CNN detection, Mask R-CNN instance
segmentation, and LRASPP semantic segmentation on Penn-Fudan pedestrian images.

Usage:
    python examples/run_real_data_eval.py --limit 10 --task all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import detection, segmentation

import vision_trust
from vision_trust.adapters import (
    TorchvisionDetectorAdapter,
    TorchvisionSegmentationAdapter,
)
from vision_trust.core.types import DetectionInput, SegmentationInput

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "real" / "PennFudanPed"
MAX_SIDE = 448


def _image_paths(limit: int | None) -> list[Path]:
    images = sorted((DATA / "PNGImages").glob("*.png"))
    return images[:limit] if limit else images


def _resized(image: Image.Image) -> Image.Image:
    width, height = image.size
    scale = min(1.0, MAX_SIDE / max(width, height))
    if scale >= 1.0:
        return image.convert("RGB")
    return image.convert("RGB").resize(
        (max(1, int(width * scale)), max(1, int(height * scale))),
        resample=Image.Resampling.BILINEAR,
    )


def build_coco_annotations(images: list[Path], out_path: Path) -> Path:
    """Export Penn-Fudan bounding boxes & instance masks to COCO JSON."""
    records, annotations, ann_id = [], [], 1
    for index, image_path in enumerate(images):
        with Image.open(image_path) as opened:
            width, height = opened.size
        mask = np.asarray(Image.open(DATA / "PedMasks" / f"{image_path.stem}_mask.png"))
        records.append(
            {
                "id": index + 1,
                "file_name": image_path.name,
                "width": width,
                "height": height,
            }
        )
        for inst_id in [int(v) for v in np.unique(mask) if int(v) > 0]:
            ys, xs = np.where(mask == inst_id)
            if len(xs) < 20:
                continue
            x1, x2, y1, y2 = (
                float(xs.min()),
                float(xs.max()),
                float(ys.min()),
                float(ys.max()),
            )
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": index + 1,
                    "category_id": 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": float((x2 - x1) * (y2 - y1)),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "images": records,
                "categories": [{"id": 1, "name": "pedestrian"}],
                "annotations": annotations,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_path


def _detector_adapter() -> TorchvisionDetectorAdapter:
    return TorchvisionDetectorAdapter(
        detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights="DEFAULT"),
        max_side=MAX_SIDE,
        score_threshold=0.5,
        allowed_labels={1},
    )


def _instance_adapter() -> TorchvisionDetectorAdapter:
    return TorchvisionDetectorAdapter(
        detection.maskrcnn_resnet50_fpn(weights="DEFAULT"),
        max_side=MAX_SIDE,
        score_threshold=0.5,
        allowed_labels={1},
    )


def _segmentation_adapter() -> TorchvisionSegmentationAdapter:
    return TorchvisionSegmentationAdapter(
        segmentation.lraspp_mobilenet_v3_large(weights="DEFAULT"),
        max_side=MAX_SIDE,
        foreground_class_id=15,
    )


def _instance_samples(limit: int | None) -> list[DetectionInput]:
    out: list[DetectionInput] = []
    for img_path in _image_paths(limit):
        inst = np.asarray(Image.open(DATA / "PedMasks" / f"{img_path.stem}_mask.png"))
        boxes, labels, masks = [], [], []
        for inst_id in [int(v) for v in np.unique(inst) if int(v) > 0]:
            ys, xs = np.where(inst == inst_id)
            if len(xs) < 20:
                continue
            boxes.append(
                [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
            )
            labels.append(1)
            masks.append(inst == inst_id)
        out.append(
            DetectionInput(
                sample_id=img_path.name,
                image=None,
                boxes=np.asarray(boxes, dtype=float).reshape(-1, 4),
                labels=np.asarray(labels, dtype=int),
                masks=np.stack(masks, axis=0)
                if masks
                else np.zeros((0, *inst.shape), dtype=bool),
                metadata={"path": str(img_path)},
            )
        )
    return out


def _seg_samples(limit: int | None) -> list[SegmentationInput]:
    return [
        SegmentationInput(
            sample_id=p.name,
            image=None,
            mask=(
                np.asarray(Image.open(DATA / "PedMasks" / f"{p.stem}_mask.png")) > 0
            ).astype(np.int64),
            metadata={"image_path": str(p)},
        )
        for p in _image_paths(limit)
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument(
        "--task",
        choices=["all", "both", "detection", "instance", "segmentation"],
        default="both",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "real")
    args = parser.parse_args()
    if not (DATA / "PNGImages").exists():
        raise FileNotFoundError(
            f"Penn-Fudan dataset not found at {DATA}. "
            "Download PennFudanPed into data/real/PennFudanPed before running."
        )
    torch.set_num_threads(2)

    results: dict = {}
    if args.task in {"all", "both", "detection"}:
        ann = build_coco_annotations(_image_paths(args.limit), args.out / "coco.json")
        rep = vision_trust.evaluate(
            _detector_adapter(),
            (ann, DATA / "PNGImages"),
            task="detection",
            suite="quick",
            output_dir=args.out / "detection",
            batch_size=1,
            seed=0,
        )
        results["detection"] = rep.summary()

    if args.task in {"all", "instance"}:
        rep = vision_trust.evaluate(
            _instance_adapter(),
            _instance_samples(args.limit),
            task="detection",
            suite="quick",
            category_names={1: "pedestrian"},
            output_dir=args.out / "instance",
            batch_size=1,
            seed=0,
        )
        results["instance"] = rep.summary()

    if args.task in {"all", "both", "segmentation"}:
        rep = vision_trust.evaluate(
            _segmentation_adapter(),
            _seg_samples(args.limit),
            task="segmentation",
            suite="quick",
            output_dir=args.out / "segmentation",
            batch_size=1,
            seed=0,
        )
        results["segmentation"] = rep.summary()

    print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
