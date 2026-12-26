"""Audit an Ultralytics YOLO detector or instance segmenter on COCO-format data.

Works with YOLOv8, YOLO11, or custom-trained .pt checkpoints (both box detection
and -seg instance segmentation models).

Install:
  pip install "vision-trust[ultralytics]"

Run:
  python examples/ultralytics_yolo_coco.py \\
      --weights yolov8n.pt \\
      --annotations path/to/instances_val2017.json \\
      --images path/to/val2017 --limit 50
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

import vision_trust
from vision_trust.adapters import UltralyticsDetectorAdapter


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit an Ultralytics YOLO model on COCO-format data."
    )
    parser.add_argument(
        "--weights", default="yolov8n.pt", help="Path or hub name of a YOLO .pt model."
    )
    parser.add_argument(
        "--annotations", type=Path, required=True, help="COCO annotations JSON file."
    )
    parser.add_argument(
        "--images",
        type=Path,
        required=True,
        help="Directory of images referenced by the JSON.",
    )
    parser.add_argument(
        "--conf", type=float, default=0.25, help="YOLO confidence threshold."
    )
    parser.add_argument(
        "--suite",
        default="quick",
        choices=["ci_smoke", "quick", "standard", "thorough"],
    )
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("runs/yolo_coco"))
    args = parser.parse_args()

    adapter = UltralyticsDetectorAdapter(YOLO(args.weights), conf=args.conf)

    report = vision_trust.evaluate(
        model=adapter,
        dataset=(args.annotations, args.images),
        task="detection",
        suite=args.suite,
        limit=args.limit,
        batch_size=1,
        output_dir=args.out,
        save_html=True,
    )
    print(report.summary())
    print(f"HTML report: {args.out / report.manifest.run_id / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
