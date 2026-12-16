"""Minimal classification quickstart for vision-trust.

This example expects an image-folder dataset:
  data/
    class_a/
    class_b/

Run:
  python examples/classification_quickstart.py --data path/to/data
"""

from __future__ import annotations

import argparse

import torch
from torchvision import models, transforms

from vision_trust.config import EvaluationConfig
from vision_trust.runner.evaluator import TrustEvaluator


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="runs")
    args = parser.parse_args()

    config = EvaluationConfig.model_validate(
        {
            "task": "classification",
            "model": {
                "adapter": "torch_classifier",
                "class_names": ["class_a", "class_b"],
            },
            "dataset": {"kind": "image_folder", "root": args.data, "batch_size": 8},
            "suite": {
                "attribution": ["saliency"],
                "calibration": ["ece", "temperature_scaling"],
                "ood": [],
                "robustness": ["gaussian_noise"],
            },
            "runtime": {"seed": 42, "device": "cpu", "output_dir": args.out},
        }
    )

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    transform = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])

    report = TrustEvaluator(config).evaluate(
        model=model, transform=transform, class_names=["class_a", "class_b"]
    )
    print(report.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
