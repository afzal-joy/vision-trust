"""Audit a timm image classifier on CIFAR-10 or any ImageNet-style image folder.

Expected folder layout:
  data/
    airplane/
      0001.png
    automobile/
      0002.png
    ...

Install:
  pip install "vision-trust[timm]"

Run:
  python examples/timm_cifar10.py --data path/to/cifar10_val --model resnet18
"""

from __future__ import annotations

import argparse
from pathlib import Path

import vision_trust
from vision_trust.adapters import TimmClassifierAdapter


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit a timm classifier on an image folder."
    )
    parser.add_argument(
        "--data", type=Path, required=True, help="Root image-folder directory."
    )
    parser.add_argument(
        "--model",
        default="resnet18",
        help="Any timm model name (e.g. resnet18, convnext_tiny).",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Load pretrained ImageNet weights from timm.",
    )
    parser.add_argument(
        "--suite",
        default="quick",
        choices=["ci_smoke", "quick", "standard", "thorough"],
    )
    parser.add_argument(
        "--limit", type=int, default=100, help="Max images to evaluate."
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("runs/timm_eval"))
    args = parser.parse_args()

    class_names = sorted(p.name for p in args.data.iterdir() if p.is_dir())
    adapter = TimmClassifierAdapter(
        args.model,
        pretrained=args.pretrained,
        num_classes=len(class_names),
        class_names=class_names,
        device=args.device,
    )

    report = vision_trust.evaluate(
        model=adapter,
        dataset=args.data,
        task="classification",
        suite=args.suite,
        class_names=class_names,
        limit=args.limit,
        output_dir=args.out,
        save_html=True,
    )
    print(report.summary())
    print(f"HTML report: {args.out / report.manifest.run_id / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
