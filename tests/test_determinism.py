"""Determinism test: same seed, config, and data must yield identical metrics."""

from __future__ import annotations

import json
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
        arr = torch.rand((3, 16, 16), generator=rng).permute(1, 2, 0).numpy() * 255
        Image.fromarray(arr.astype("uint8")).save(root / "a" / f"a_{i}.png")
    for i in range(6):
        arr = torch.rand((3, 16, 16), generator=rng).permute(1, 2, 0).numpy() * 255
        Image.fromarray(arr.astype("uint8")).save(root / "b" / f"b_{i}.png")


def _config(data_root: Path, out_dir: Path) -> EvaluationConfig:
    return EvaluationConfig.model_validate(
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
                "robustness": ["gaussian_noise", "brightness"],
            },
            "runtime": {
                "seed": 7,
                "device": "cpu",
                "output_dir": str(out_dir),
                "save_artifacts": "summary",
            },
        }
    )


def _strip_non_deterministic(report: dict, replacements: dict[str, str]) -> dict:
    """Remove identifiers, timestamps, and run-scoped paths.

    Artifact records legitimately contain the run id and output directory in their
    paths, so those substrings are rewritten before comparing evidence.
    """
    report = json.loads(json.dumps(report, default=str))
    manifest = report.get("manifest", {})
    for key in ("run_id", "created_at"):
        manifest.pop(key, None)

    def scrub(node: object) -> object:
        if isinstance(node, dict):
            return {key: scrub(value) for key, value in node.items()}
        if isinstance(node, list):
            return [scrub(item) for item in node]
        if isinstance(node, str):
            value = node
            for original, placeholder in replacements.items():
                value = value.replace(original, placeholder)
            return value
        return node

    return scrub(report)  # type: ignore[return-value]


def test_same_seed_same_metrics(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _make_dataset(data_root)
    model = TinyCNN(num_classes=2)
    transform = transforms.Compose([transforms.Resize((16, 16)), transforms.ToTensor()])

    shared_out = tmp_path / "runs"
    config = _config(data_root, shared_out)

    torch.manual_seed(0)
    first = TrustEvaluator(config).evaluate(
        model=model, transform=transform, class_names=["a", "b"]
    )
    torch.manual_seed(0)
    second = TrustEvaluator(config).evaluate(
        model=model, transform=transform, class_names=["a", "b"]
    )

    # Runs land in different run_id folders; artifact paths differ by run id only.
    first_data = _strip_non_deterministic(
        first.to_dict(), {first.manifest.run_id: "<run_id>"}
    )
    second_data = _strip_non_deterministic(
        second.to_dict(), {second.manifest.run_id: "<run_id>"}
    )

    assert first_data["summary"] == second_data["summary"]
    assert first_data["sections"] == second_data["sections"]
    assert (
        first_data["manifest"]["config_hash"] == second_data["manifest"]["config_hash"]
    )
    assert (
        first_data["manifest"]["dataset_fingerprint"]
        == second_data["manifest"]["dataset_fingerprint"]
    )
    assert first_data["manifest"]["dataset_fingerprint"] != "unknown"
