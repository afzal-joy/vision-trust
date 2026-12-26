"""Audit a Hugging Face semantic segmentation model (e.g. SegFormer, DeepLabV3).

Expects two folders with matching filenames:
  images/0001.jpg   (RGB input)
  masks/0001.png    (integer class ID per pixel; 255 = ignore)

Install:
  pip install "vision-trust[hf]"

Run:
  python examples/huggingface_segmentation.py \\
      --model apple/deeplabv3-mobilevit-small \\
      --images path/to/voc_images \\
      --masks path/to/voc_masks --limit 30
"""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

import vision_trust
from vision_trust.adapters import HuggingFaceSegmentationAdapter
from vision_trust.data.segmentation_folder import load_segmentation_folder


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit a Hugging Face semantic segmenter."
    )
    parser.add_argument(
        "--model",
        default="apple/deeplabv3-mobilevit-small",
        help="Any Hugging Face semantic segmentation model ID or local path.",
    )
    parser.add_argument(
        "--images", type=Path, required=True, help="Directory of RGB images."
    )
    parser.add_argument(
        "--masks", type=Path, required=True, help="Directory of integer label masks."
    )
    parser.add_argument(
        "--mask-suffix", default=".png", help="Filename suffix for mask files."
    )
    parser.add_argument(
        "--suite",
        default="quick",
        choices=["ci_smoke", "quick", "standard", "thorough"],
    )
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("runs/hf_segmentation"))
    args = parser.parse_args()

    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForSemanticSegmentation.from_pretrained(args.model)
    adapter = HuggingFaceSegmentationAdapter(model, processor, device=args.device)

    samples = load_segmentation_folder(
        args.images,
        args.masks,
        mask_suffix=args.mask_suffix,
        limit=args.limit,
    )

    report = vision_trust.evaluate(
        model=adapter,
        dataset=samples,
        task="segmentation",
        suite=args.suite,
        batch_size=1,
        output_dir=args.out,
        save_html=True,
    )
    print(report.summary())
    print(f"HTML report: {args.out / report.manifest.run_id / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
