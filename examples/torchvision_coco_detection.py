"""Audit a torchvision Faster R-CNN or Mask R-CNN model on COCO-format data.

Checks COCO mAP / AP50, small/medium/large object slices, TIDE error types,
detection calibration (D-ECE), corruption drop, and box attribution heatmaps.
Pass --instance-masks to evaluate Mask R-CNN mask AP and boundary-vs-interior IoU.

Install:
  pip install "vision-trust[torch]"

Run:
  python examples/torchvision_coco_detection.py \\
      --annotations path/to/instances_val2017.json \\
      --images path/to/val2017 --limit 50
"""

from __future__ import annotations

import argparse
from pathlib import Path

from torchvision.models import detection as tv_detection

import vision_trust
from vision_trust.adapters import TorchvisionDetectorAdapter


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit torchvision Faster R-CNN or Mask R-CNN on COCO."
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
        "--instance-masks",
        action="store_true",
        help="Use Mask R-CNN instead of Faster R-CNN.",
    )
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument(
        "--suite",
        default="quick",
        choices=["ci_smoke", "quick", "standard", "thorough"],
    )
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("runs/coco_detection"))
    args = parser.parse_args()

    if args.instance_masks:
        model = tv_detection.maskrcnn_resnet50_fpn(weights="DEFAULT")
    else:
        model = tv_detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights="DEFAULT")

    adapter = TorchvisionDetectorAdapter(
        model,
        max_side=512,
        score_threshold=args.score_threshold,
        device=args.device,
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
