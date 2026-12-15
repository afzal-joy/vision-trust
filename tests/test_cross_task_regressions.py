"""Regression tests for cross-task parity and core audit fixes."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torchvision import transforms

from vision_trust.config import EvaluationConfig
from vision_trust.core.schema_version import SCHEMA_VERSION
from vision_trust.methods.attribution import (
    GuidedBackpropAttribution,
    ScoreCAMAttribution,
)
from vision_trust.methods.ood import (
    KNNDetector,
    fit_mahalanobis,
    mahalanobis_scores,
    odin_scores,
)
from vision_trust.methods.region_attribution import (
    BoxGradCAM,
    BoxOcclusionAttribution,
    MaskGradCAM,
    MaskGuidedGradCAM,
)
from vision_trust.metrics.calibration import compute_calibration_metrics
from vision_trust.metrics.ood import compute_ood_metrics
from vision_trust.reporting.compare import compare_runs
from vision_trust.reporting.gates import evaluate_gates
from vision_trust.runner.evaluator import TrustEvaluator


class _TinyConvNet(nn.Module):
    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


def _make_multiclass_folder(root: Path, n_classes: int = 4, per_class: int = 4) -> None:
    rng = np.random.default_rng(123)
    for cls_idx in range(n_classes):
        cls_dir = root / f"class_{cls_idx}"
        cls_dir.mkdir(parents=True, exist_ok=True)
        for j in range(per_class):
            arr = rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
            Image.fromarray(arr).save(cls_dir / f"img_{cls_idx}_{j}.png")


def test_schema_version_bumped_to_2() -> None:
    assert SCHEMA_VERSION == 2


def test_stratified_calibration_split_and_all_methods_wired(tmp_path: Path) -> None:
    id_root = tmp_path / "id"
    ood_root = tmp_path / "ood"
    _make_multiclass_folder(id_root, n_classes=4, per_class=4)
    _make_multiclass_folder(ood_root, n_classes=2, per_class=3)

    cfg = EvaluationConfig.model_validate(
        {
            "task": "classification",
            "model": {
                "adapter": "torch_classifier",
                "class_names": ["c0", "c1", "c2", "c3"],
                "target_layer": "conv",
                "embedding_hook": "pool",
            },
            "dataset": {"kind": "image_folder", "root": str(id_root), "batch_size": 4},
            "ood_dataset": {
                "kind": "image_folder",
                "root": str(ood_root),
                "batch_size": 4,
            },
            "suite": {
                "attribution": ["saliency", "guided_backprop", "grad_cam"],
                "calibration": [
                    "ece",
                    "adaptive_ece",
                    "classwise_ece",
                    "temperature_scaling",
                    "isotonic",
                ],
                "ood": [
                    "msp",
                    "energy",
                    "max_logit",
                    "mahalanobis",
                    "knn",
                    "feature_norm",
                    "odin",
                ],
                "robustness": ["gaussian_noise"],
                "geometric": ["rotation", "flip"],
                "abstention": True,
            },
            "calibration": {"fit_split": 0.5, "n_bins": 5},
            "runtime": {
                "seed": 7,
                "device": "cpu",
                "output_dir": str(tmp_path / "runs"),
                "save_artifacts": "standard",
                "max_samples_per_method": 4,
            },
        }
    )

    model = _TinyConvNet(num_classes=4)
    transform = transforms.Compose([transforms.Resize((16, 16)), transforms.ToTensor()])
    report = TrustEvaluator(cfg).evaluate(model=model, transform=transform)

    # Stratified split metadata & balanced classes in attribution
    assert report.protocol is not None
    assert report.protocol.calibration_fit["selection"] == "stratified"
    assert report.protocol.ood_dataset is not None
    assert report.protocol.ood_dataset.size == 6
    assert report.protocol.ood_dataset.fingerprint != "unknown"

    # Calibration wired methods
    cal = report.sections["calibration"]
    assert "adaptive_ece" in cal
    assert "classwise_ece" in cal
    assert "temperature_scaling" in cal
    assert "isotonic" in cal
    assert "estimates" in report.summary()

    # OOD wired methods (no silent skips when hook is provided)
    ood = report.sections["ood"]
    for method in (
        "msp",
        "energy",
        "max_logit",
        "mahalanobis",
        "knn",
        "feature_norm",
        "odin",
    ):
        assert "auroc" in ood[method], f"missing auroc for {method}: {ood[method]}"

    # Geometric perturbations wired
    assert "geometric" in report.sections
    assert "rotation" in report.sections["geometric"]["by_perturbation"]

    # Attribution spans multiple classes (not just class_0)
    saliency_classes = {
        r["target_class"] for r in report.sections["attribution"]["saliency"]
    }
    assert len(saliency_classes) > 1

    # Forward hook was cleaned up on close()
    assert len(model.pool._forward_hooks) == 0

    # Retention 'standard' should not save .npz raw arrays
    run_dir = tmp_path / "runs" / report.manifest.run_id
    assert not list((run_dir / "artifacts" / "attribution").glob("*.npz"))
    html_text = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_text


def test_calibration_rejects_negative_targets() -> None:
    probs = np.array([[0.8, 0.2], [0.3, 0.7]])
    with pytest.raises(ValueError, match="valid class indices"):
        compute_calibration_metrics(probs, np.array([-1, 1]))


def test_mahalanobis_shrinkage_handles_rank_deficient_dims() -> None:
    rng = np.random.default_rng(0)
    # 6 samples in 32-dim space (N < D)
    emb = rng.normal(size=(6, 32))
    labels = np.array([0, 0, 0, 1, 1, 1])
    states = fit_mahalanobis(emb, labels)
    scores = mahalanobis_scores(emb, states)
    assert scores.shape == (6,)
    assert np.isfinite(scores).all()


def test_knn_normalized_detects_angular_separation() -> None:
    bank = np.array([[1.0, 0.0], [0.9, 0.1]])
    knn = KNNDetector(k=1, normalize=True)
    knn.fit(bank)
    id_s = knn.score(np.array([[2.0, 0.0]]))
    ood_s = knn.score(np.array([[0.0, 2.0]]))
    assert compute_ood_metrics(id_s, ood_s).auroc == 1.0


def test_odin_scores_input_perturbation() -> None:
    model = _TinyConvNet(num_classes=3)
    x = torch.rand(4, 3, 16, 16)
    scores = odin_scores(model, x, temperature=100.0, epsilon=0.002)
    assert scores.shape == (4,)
    assert np.all((scores > 0.0) & (scores <= 1.0))


def test_guided_backprop_handles_inplace_relu() -> None:
    model = _TinyConvNet(num_classes=3)
    x = torch.rand(2, 3, 16, 16)
    targets = torch.tensor([0, 2])
    res = GuidedBackpropAttribution().explain(model, x, targets, ["a", "b"])
    assert len(res) == 2
    assert res[0].attribution.shape == (16, 16)
    # Inplace flag restored after call
    assert model.relu.inplace is True


def test_score_cam_does_not_fail_on_tensor_dtypes() -> None:
    model = _TinyConvNet(num_classes=3)
    x = torch.rand(1, 3, 16, 16)
    res = ScoreCAMAttribution("conv", max_channels=4).explain(
        model, x, torch.tensor([1]), ["s0"]
    )
    assert res[0].attribution.shape == (16, 16)


def test_box_and_mask_grad_cam_honor_target_layer() -> None:
    class TwoConvDetector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 4, 3, padding=1)
            self.conv2 = nn.Conv2d(4, 4, 3, padding=1)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            a = torch.relu(self.conv2(torch.relu(self.conv1(x))))
            return {
                "boxes": torch.tensor([[0.0, 0.0, 16.0, 16.0]]),
                "scores": a.mean(dim=(1, 2, 3)).reshape(1),
                "labels": torch.tensor([1]),
            }

    class TwoConvSeg(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 4, 3, padding=1)
            self.conv2 = nn.Conv2d(4, 2, 3, padding=1)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"out": self.conv2(torch.relu(self.conv1(x)))}

    x = torch.rand(1, 3, 16, 16)
    box_res = BoxGradCAM(target_layer="conv1").explain(TwoConvDetector(), x, 0, "img")
    assert box_res.metadata["target_layer"] == "conv1"

    mask_res = MaskGradCAM(target_layer="conv1").explain(TwoConvSeg(), x, 1, "img")
    assert mask_res.metadata["target_layer"] == "conv1"

    with pytest.raises(ValueError, match="Target layer not found"):
        MaskGuidedGradCAM(target_layer="missing_layer").explain(
            TwoConvSeg(), x, 1, "img"
        )


def test_box_occlusion_tracks_target_box_across_rank_swap() -> None:
    """When occluding box 0 makes box 1 outrank it, box 0 must still be tracked."""

    class RankSwapDetector(nn.Module):
        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            left_energy = x[:, :, :, :16].mean()
            right_energy = x[:, :, :, 16:].mean()
            boxes = torch.tensor(
                [
                    [0.0, 0.0, 16.0, 32.0],
                    [16.0, 0.0, 32.0, 32.0],
                ]
            )
            scores = torch.stack([left_energy + 0.2, right_energy + 0.1])
            order = torch.argsort(scores, descending=True)
            return {
                "boxes": boxes[order],
                "scores": scores[order],
                "labels": torch.tensor([1, 1]),
            }

    img = torch.ones(1, 3, 32, 32)
    res = BoxOcclusionAttribution(patch_size=16, stride=16).explain(
        RankSwapDetector(),
        img,
        0,
        "swap",
        target_box=np.array([0.0, 0.0, 16.0, 32.0]),
    )
    left_heat = res.attribution[:, :16].sum()
    right_heat = res.attribution[:, 16:].sum()
    assert left_heat > right_heat


def test_compare_and_gates_support_detection_and_segmentation(tmp_path: Path) -> None:
    run_a = tmp_path / "det_a"
    run_b = tmp_path / "det_b"
    for r, mp in ((run_a, 0.60), (run_b, 0.80)):
        r.mkdir()
        (r / "report.json").write_text(
            json.dumps(
                {
                    "manifest": {
                        "run_id": r.name,
                        "dataset_fingerprint": "same_ds",
                        "model_fingerprint": "m1",
                    },
                    "protocol": {"id_dataset": {"fingerprint": "same_ds"}},
                    "sections": {"detection": {"map": mp}},
                    "summary": {"map": mp, "map50": mp + 0.1},
                }
            ),
            encoding="utf-8",
        )

    cmp = compare_runs(run_a, run_b)
    by_metric = {d.metric: d for d in cmp.deltas}
    assert by_metric["map"].improved is True
    assert by_metric["map"].delta == pytest.approx(0.2)

    outcome = evaluate_gates(
        json.loads((run_b / "report.json").read_text(encoding="utf-8")),
        {
            "gates": {
                "require_protocol": True,
                "min_map": 0.75,
                "max_map_regression": 0.05,
            }
        },
        baseline=json.loads((run_a / "report.json").read_text(encoding="utf-8")),
    )
    assert outcome.passed is True

    # Protocol enforcement fails loudly if protocol is missing
    missing_proto = evaluate_gates(
        {"sections": {}, "summary": {"accuracy": 0.9}},
        {"gates": {"require_protocol": True, "min_accuracy": 0.8}},
    )
    assert missing_proto.passed is False


def test_register_builtins_works_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch blocked")
        return real_import(name, *args, **kwargs)

    for mod in [m for m in list(sys.modules) if m == "torch" or m.startswith("torch.")]:
        monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    from vision_trust.registry import list_components, register_builtins

    register_builtins()
    names = {c.name for c in list_components()}
    assert {"torch_classifier", "torch_detector", "torch_segmentation"} <= names
