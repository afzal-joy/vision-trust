"""Audit an exported ONNX image classifier without installing PyTorch.

Install:
  pip install "vision-trust[onnx]"

Run:
  python examples/onnx_classification.py \\
      --model path/to/classifier.onnx \\
      --data path/to/image_folder \\
      --image-size 32
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import vision_trust
from vision_trust.adapters import ONNXClassifierAdapter


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit an ONNX classifier (no PyTorch required)."
    )
    parser.add_argument(
        "--model", type=Path, required=True, help="Path to the .onnx model file."
    )
    parser.add_argument(
        "--data", type=Path, required=True, help="Root image-folder directory."
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Square input size expected by the model.",
    )
    parser.add_argument(
        "--suite", default="ci_smoke", choices=["ci_smoke", "quick", "standard"]
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("runs/onnx_eval"))
    args = parser.parse_args()

    class_names = sorted(p.name for p in args.data.iterdir() if p.is_dir())
    size = (args.image_size, args.image_size)

    def preprocess(image):
        arr = np.asarray(image.convert("RGB").resize(size), dtype=np.float32) / 255.0
        return arr.transpose(2, 0, 1)

    adapter = ONNXClassifierAdapter(
        args.model,
        preprocess=preprocess,
        image_size=size,
        class_names=class_names,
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
