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
import json
from pathlib import Path
from typing import Any

from ultralytics import YOLO

import vision_trust
from vision_trust.adapters import UltralyticsDetectorAdapter


def build_coco_label_remap(
    yolo_names: dict[int, str] | list[str] | None,
    annotations_path: Path,
) -> dict[int, int] | None:
    """Map contiguous YOLO class indices (e.g. 0..79) to COCO category_ids (1..90).

    Ultralytics COCO weights emit 0-indexed class IDs (`0='person' .. 79`),
    whereas `load_coco_detection()` keeps the original COCO JSON `category_id`
    values (`1='person' .. 90`). Matching by category name prevents silent
    label misalignment on standard COCO files while leaving matching custom
    datasets untouched.
    """
    if not yolo_names:
        return None
    data: dict[str, Any] = json.loads(annotations_path.read_text(encoding="utf-8"))
    categories = data.get("categories") or []
    name_to_coco_id = {
        str(cat["name"]).strip().lower(): int(cat["id"])
        for cat in categories
        if "id" in cat and "name" in cat
    }
    if not name_to_coco_id:
        return None

    items = (
        yolo_names.items() if isinstance(yolo_names, dict) else enumerate(yolo_names)
    )
    remap: dict[int, int] = {}
    for raw_idx, raw_name in items:
        coco_id = name_to_coco_id.get(str(raw_name).strip().lower())
        if coco_id is not None:
            remap[int(raw_idx)] = coco_id

    if not remap or all(k == v for k, v in remap.items()):
        return None
    return remap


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

    yolo_model = YOLO(args.weights)
    label_remap = build_coco_label_remap(
        getattr(yolo_model, "names", None), args.annotations
    )
    adapter = UltralyticsDetectorAdapter(
        yolo_model, conf=args.conf, label_remap=label_remap
    )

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
