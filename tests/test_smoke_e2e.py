"""End-to-end smoke test for the trust evaluator."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import transforms

from vision_trust.config import EvaluationConfig
from vision_trust.runner.evaluator import TrustEvaluator


class TinyCNN(nn.Module):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(8, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _make_dataset(root: Path) -> None:
    rng = torch.Generator().manual_seed(0)
    for cls in ["a", "b"]:
        (root / cls).mkdir(parents=True, exist_ok=True)
    for i in range(6):
        img = torch.rand((3, 16, 16), generator=rng)
        arr = (img.permute(1, 2, 0).numpy() * 255).astype("uint8")
        Image.fromarray(arr).save(root / "a" / f"a_{i}.png")
    for i in range(6):
        img = torch.rand((3, 16, 16), generator=rng)
        arr = (img.permute(1, 2, 0).numpy() * 255).astype("uint8")
        Image.fromarray(arr).save(root / "b" / f"b_{i}.png")


def test_e2e_smoke(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _make_dataset(data_root)
    out_dir = tmp_path / "runs"

    cfg = EvaluationConfig.model_validate(
        {
            "task": "classification",
            "model": {"adapter": "torch_classifier", "class_names": ["a", "b"]},
            "dataset": {
                "kind": "image_folder",
                "root": str(data_root),
                "batch_size": 4,
            },
            "suite": {
                "attribution": ["saliency"],
                "calibration": ["ece", "temperature_scaling"],
                "ood": [],
                "robustness": ["gaussian_noise"],
                "abstention": True,
                "abstention_threshold": 0.5,
            },
            "runtime": {"seed": 1, "device": "cpu", "output_dir": str(out_dir)},
        }
    )
    model = TinyCNN(num_classes=2)
    transform = transforms.Compose([transforms.Resize((16, 16)), transforms.ToTensor()])

    report = TrustEvaluator(cfg).evaluate(
        model=model,
        transform=transform,
        class_names=["a", "b"],
        target_layer="net.0",
    )

    run_dir = Path(cfg.runtime.output_dir) / report.manifest.run_id
    assert (run_dir / "report.json").exists()
    assert (run_dir / "report.html").exists()
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "config.resolved.json").exists()
    assert (run_dir / "metrics" / "calibration.json").exists()
    assert (run_dir / "artifacts" / "plots" / "reliability_diagram.png").exists()
    assert report.summary()["n_samples"] == 12
    assert "calibration" in report.sections
    assert "abstention" in report.sections
    assert "perturbation_stability" in report.sections["robustness"]
