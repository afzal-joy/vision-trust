"""Tests for plug-and-play adapters, ViT/D-RISE attributions, API, and plugins."""

from __future__ import annotations

import builtins
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

import vision_trust
from vision_trust.adapters.callable_adapter import (
    CallableClassifierAdapter,
    CallableDetectorAdapter,
    CallableSegmentationAdapter,
)
from vision_trust.adapters.hf_adapter import (
    HuggingFaceClassifierAdapter,
    HuggingFaceDetectorAdapter,
    HuggingFaceSegmentationAdapter,
)
from vision_trust.adapters.onnx_adapter import (
    ONNXClassifierAdapter,
    ONNXDetectorAdapter,
    ONNXSegmentationAdapter,
)
from vision_trust.adapters.timm_adapter import TimmClassifierAdapter
from vision_trust.adapters.torchvision_adapters import (
    TorchvisionClassifierAdapter,
    TorchvisionDetectorAdapter,
    TorchvisionSegmentationAdapter,
)
from vision_trust.adapters.ultralytics_adapter import UltralyticsDetectorAdapter
from vision_trust.core.types import (
    ClassificationInput,
    DetectionInput,
    SegmentationInput,
)
from vision_trust.methods.transformer_attribution import (
    AttentionRolloutAttribution,
    BatchedOcclusionAttribution,
    DRISEBoxAttribution,
    TokenGradCAMAttribution,
)
from vision_trust.metrics.faithfulness import deletion_insertion_auc
from vision_trust.registry import (
    _COMPONENTS,
    describe_component,
    discover_plugins,
)


def _dummy_pil(color: tuple[int, int, int] = (120, 40, 200)) -> Image.Image:
    return Image.new("RGB", (32, 32), color)


def test_callable_and_torchvision_adapters() -> None:
    clf = CallableClassifierAdapter(lambda _img: [2.0, 0.5])
    c_preds = clf.predict([ClassificationInput("a.png", _dummy_pil(), 0)])
    assert c_preds[0].pred_label == 0
    assert c_preds[0].logits is not None

    det = CallableDetectorAdapter(
        lambda _img: {
            "boxes": np.array([[2, 2, 12, 12]], dtype=float),
            "scores": np.array([0.85], dtype=float),
            "labels": np.array([1], dtype=int),
            "masks": np.ones((1, 32, 32), dtype=bool),
        }
    )
    d_preds = det.predict([DetectionInput("b.png", _dummy_pil())])
    assert d_preds[0].masks is not None and d_preds[0].masks.shape == (1, 32, 32)

    seg = CallableSegmentationAdapter(
        lambda _img: np.stack([np.ones((32, 32)), np.zeros((32, 32))], axis=0)
    )
    s_preds = seg.predict([SegmentationInput("c.png", _dummy_pil())])
    assert s_preds[0].semantic_mask.shape == (32, 32)

    # TorchvisionDetectorAdapter rescales boxes & masks when max_side downscales image.
    class _FakeMaskTV(nn.Module):
        def forward(self, imgs: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
            _, mh, mw = imgs[0].shape
            mask = torch.zeros((1, 1, mh, mw), dtype=torch.float32)
            mask[0, 0, :, : mw // 2] = 0.9
            return [
                {
                    "boxes": torch.tensor([[0.0, 0.0, mw / 2.0, float(mh)]]),
                    "scores": torch.tensor([0.91]),
                    "labels": torch.tensor([1]),
                    "masks": mask,
                }
            ]

    tv_det = TorchvisionDetectorAdapter(_FakeMaskTV(), max_side=32, allowed_labels={1})
    big = Image.new("RGB", (64, 64))
    tv_out = tv_det.predict([DetectionInput("big.png", big)])
    assert np.allclose(tv_out[0].boxes[0], [0.0, 0.0, 32.0, 64.0], atol=1.0)
    assert tv_out[0].masks is not None and tv_out[0].masks.shape == (1, 64, 64)

    class _FakeSegTV(nn.Module):
        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            b, _, h, w = x.shape
            out = torch.zeros((b, 21, h // 2, w // 2), dtype=torch.float32)
            out[:, 15] = 3.0
            return {"out": out}

    tv_seg = TorchvisionSegmentationAdapter(
        _FakeSegTV(), max_side=32, foreground_class_id=15
    )
    seg_out = tv_seg.predict([SegmentationInput("big.png", big)])
    assert seg_out[0].semantic_logits is not None
    assert seg_out[0].semantic_logits.shape == (2, 64, 64)
    assert int(seg_out[0].semantic_mask.mean()) == 1

    tv_clf = TorchvisionClassifierAdapter(
        nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 3)), image_size=32
    )
    assert tv_clf.predict([ClassificationInput("c.png", _dummy_pil(), 0)])[0].probs


def test_optional_backend_missing_dependency_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _block(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in {"timm", "transformers", "ultralytics", "onnxruntime"}:
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block)
    for mod_name in list(sys.modules):
        if mod_name.split(".")[0] in {
            "timm",
            "transformers",
            "ultralytics",
            "onnxruntime",
        }:
            monkeypatch.setitem(sys.modules, mod_name, None)
    for mod_name in ("timm", "transformers", "ultralytics", "onnxruntime"):
        monkeypatch.setitem(sys.modules, mod_name, None)

    with pytest.raises(ImportError, match="timm"):
        TimmClassifierAdapter("resnet18")
    with pytest.raises(ImportError, match="hf"):
        HuggingFaceClassifierAdapter(nn.Identity(), processor=None)
    with pytest.raises(ImportError, match="hf"):
        HuggingFaceDetectorAdapter(nn.Identity(), processor=None)
    with pytest.raises(ImportError, match="hf"):
        HuggingFaceSegmentationAdapter(nn.Identity(), processor=None)
    with pytest.raises(ImportError, match="ultralytics"):
        UltralyticsDetectorAdapter("yolov8n.pt")
    with pytest.raises(ImportError, match="onnx"):
        ONNXClassifierAdapter("missing.onnx")
    with pytest.raises(ImportError, match="onnx"):
        ONNXDetectorAdapter("missing.onnx")
    with pytest.raises(ImportError, match="onnx"):
        ONNXSegmentationAdapter("missing.onnx")


def test_mocked_hf_ultralytics_onnx_and_timm_adapters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Mocked timm module
    fake_timm = SimpleNamespace(
        create_model=lambda *_a, **_k: nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 4)
        ),
        data=SimpleNamespace(
            resolve_model_data_config=lambda _m: {},
            create_transform=lambda **_k: lambda img: torch.zeros((3, 16, 16)),
        ),
    )
    monkeypatch.setitem(sys.modules, "timm", fake_timm)
    timm_ad = TimmClassifierAdapter("fake_vit", num_classes=4)
    assert (
        len(timm_ad.predict([ClassificationInput("x.png", _dummy_pil(), 0)])[0].probs)
        == 4
    )

    # 2. Mocked HF adapters
    class _FakeHFClfModel(nn.Module):
        def forward(self, pixel_values: torch.Tensor) -> Any:
            return SimpleNamespace(logits=torch.tensor([[1.0, 3.0]]))

    class _FakeClfProc:
        def __call__(
            self, images: Any, return_tensors: str = "pt"
        ) -> dict[str, torch.Tensor]:
            return {"pixel_values": torch.zeros((1, 3, 16, 16))}

    hf_clf = HuggingFaceClassifierAdapter(_FakeHFClfModel(), _FakeClfProc())
    assert (
        hf_clf.predict([ClassificationInput("h.png", _dummy_pil(), 1)])[0].pred_label
        == 1
    )

    class _FakeDetProc:
        def __call__(
            self, images: Any, return_tensors: str = "pt"
        ) -> dict[str, torch.Tensor]:
            return {"pixel_values": torch.zeros((1, 3, 16, 16))}

        def post_process_object_detection(
            self, outputs: Any, **_k: Any
        ) -> list[dict[str, torch.Tensor]]:
            return [
                {
                    "boxes": torch.tensor([[1.0, 2.0, 10.0, 12.0]]),
                    "scores": torch.tensor([0.88]),
                    "labels": torch.tensor([2]),
                }
            ]

    class _FakeHFDetModel(nn.Module):
        def forward(self, pixel_values: torch.Tensor) -> dict[str, Any]:
            return {"pred_boxes": pixel_values}

    hf_det = HuggingFaceDetectorAdapter(_FakeHFDetModel(), _FakeDetProc())
    assert hf_det.predict([DetectionInput("d.png", _dummy_pil())])[
        0
    ].labels.tolist() == [2]

    class _FakeHFSegModel(nn.Module):
        def forward(self, pixel_values: torch.Tensor) -> Any:
            logits = torch.zeros((1, 2, 8, 8))
            logits[:, 1] = 2.0
            return SimpleNamespace(logits=logits)

    hf_seg = HuggingFaceSegmentationAdapter(_FakeHFSegModel(), _FakeClfProc())
    s_pred = hf_seg.predict([SegmentationInput("s.png", _dummy_pil())])[0]
    assert s_pred.semantic_logits is not None and s_pred.semantic_logits.shape == (
        2,
        32,
        32,
    )

    # 3. Mocked Ultralytics YOLO-seg
    class _FakeYOLO:
        def predict(self, _img: Any, **_k: Any) -> list[Any]:
            boxes = SimpleNamespace(
                xyxy=np.array([[2.0, 2.0, 20.0, 20.0]]),
                conf=np.array([0.93]),
                cls=np.array([0]),
            )
            masks = SimpleNamespace(data=np.ones((1, 16, 16), dtype=float))
            return [SimpleNamespace(boxes=boxes, masks=masks)]

    yolo = UltralyticsDetectorAdapter(
        _FakeYOLO(), allowed_labels={0}, label_remap={0: 7}
    )
    y_pred = yolo.predict([DetectionInput("y.png", _dummy_pil())])[0]
    assert y_pred.masks is not None and y_pred.masks.shape == (1, 32, 32)
    assert y_pred.labels.tolist() == [7]

    # 4. Mocked ONNX Runtime sessions
    class _FakeClfSession:
        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="input")]

        def run(self, _out: Any, _feed: dict[str, Any]) -> list[np.ndarray]:
            return [np.array([[0.2, 2.5]], dtype=np.float32)]

    onnx_c = ONNXClassifierAdapter(_FakeClfSession(), image_size=(16, 16))
    assert (
        onnx_c.predict([ClassificationInput("o.png", _dummy_pil(), 1)])[0].pred_label
        == 1
    )

    class _FakeDetSession:
        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="input")]

        def run(self, _out: Any, _feed: dict[str, Any]) -> list[np.ndarray]:
            return [
                np.array([[1.0, 1.0, 10.0, 10.0]], dtype=np.float32),
                np.array([0.8], dtype=np.float32),
                np.array([1], dtype=np.int64),
            ]

    onnx_d = ONNXDetectorAdapter(_FakeDetSession())
    assert len(onnx_d.predict([DetectionInput("od.png", _dummy_pil())])[0].boxes) == 1

    class _FakeSegSession:
        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="input")]

        def run(self, _out: Any, _feed: dict[str, Any]) -> list[np.ndarray]:
            arr = np.zeros((1, 2, 32, 32), dtype=np.float32)
            arr[:, 1] = 3.0
            return [arr]

    onnx_s = ONNXSegmentationAdapter(_FakeSegSession())
    assert (
        int(
            onnx_s.predict([SegmentationInput("os.png", _dummy_pil())])[
                0
            ].semantic_mask.mean()
        )
        == 1
    )


class _TinyViT(nn.Module):
    """Minimal pure-PyTorch Vision Transformer with MultiheadAttention & LayerNorm."""

    def __init__(self, image_size: int = 16, patch: int = 4, dim: int = 16) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        n_patches = (image_size // patch) ** 2
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads=2, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        seq = torch.cat([cls, tokens], dim=1) + self.pos_embed
        out, _ = self.attn(seq, seq, seq, need_weights=False)
        seq = self.norm(seq + out)
        return self.head(seq[:, 0])


def test_vit_attributions_and_drise() -> None:
    torch.manual_seed(0)
    vit = _TinyViT(image_size=16, patch=4, dim=16)
    vit.eval()

    x = torch.rand((2, 3, 16, 16), dtype=torch.float32)
    targets = torch.tensor([0, 1], dtype=torch.long)
    sids = ["v1.png", "v2.png"]

    res_cam = TokenGradCAMAttribution().explain(vit, x, targets, sids)
    assert len(res_cam) == 2
    assert res_cam[0].attribution.shape == (16, 16)

    res_roll = AttentionRolloutAttribution().explain(vit, x, targets, sids)
    assert len(res_roll) == 2
    assert res_roll[0].attribution.shape == (16, 16)

    res_occ = BatchedOcclusionAttribution(patch_size=8, stride=4).explain(
        vit, x, targets, sids
    )
    assert len(res_occ) == 2
    assert res_occ[0].attribution.shape == (16, 16)

    del_auc, ins_auc = deletion_insertion_auc(
        lambda t: torch.softmax(vit(t), dim=1)[:, 0].detach().cpu().numpy(),
        x[:1],
        [res_cam[0].attribution],
        steps=4,
    )
    assert 0.0 <= del_auc <= 1.0 and 0.0 <= ins_auc <= 1.0

    # D-RISE on a bright-quadrant box detector: heat must peak inside [16:32, 16:32].
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[18:30, 18:30] = 240
    img = Image.fromarray(arr, mode="RGB")

    def _box_fn(im: Image.Image) -> dict[str, np.ndarray]:
        a = np.asarray(im, dtype=float)
        score = float(a[18:30, 18:30].mean() / 255.0)
        return {
            "boxes": np.array([[18.0, 18.0, 30.0, 30.0]]),
            "scores": np.array([score]),
            "labels": np.array([1]),
        }

    drise = DRISEBoxAttribution(n_masks=24, grid_size=4, seed=7)
    d_res = drise.explain_adapter(
        CallableDetectorAdapter(_box_fn),
        DetectionInput("dr.png", img),
        target_box=np.array([18.0, 18.0, 30.0, 30.0]),
        target_label=1,
    )
    in_heat = float(d_res.attribution[18:30, 18:30].mean())
    out_heat = float(d_res.attribution[:14, :14].mean())
    assert in_heat > out_heat

    # Multi-layer torchvision ViT must select penultimate block so spatial
    # token gradients are non-zero (CLS at final block drops patch grads).
    from torchvision.models.vision_transformer import VisionTransformer

    ml_vit = VisionTransformer(
        image_size=16,
        patch_size=4,
        num_layers=2,
        num_heads=2,
        hidden_dim=16,
        mlp_dim=32,
        num_classes=2,
    ).eval()
    nn.init.normal_(ml_vit.heads.head.weight, std=0.1)  # torchvision zero-inits head
    ml_cam = TokenGradCAMAttribution().explain(
        ml_vit, torch.rand((1, 3, 16, 16)), torch.tensor([0]), ["ml.png"]
    )
    assert float(ml_cam[0].attribution.std()) > 1e-4


def test_top_level_evaluate_across_tasks_and_presets(tmp_path: Path) -> None:
    from torch.utils.data import DataLoader, TensorDataset

    # 1. Classification with PyTorch DataLoader
    ds = TensorDataset(
        torch.rand((8, 3, 16, 16), dtype=torch.float32),
        torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=4)
    clf_model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))
    rep_clf = vision_trust.evaluate(
        clf_model,
        loader,
        task="classification",
        suite="ci_smoke",
        output_dir=tmp_path / "clf",
        transform=lambda img: torch.from_numpy(
            np.transpose(np.asarray(img, dtype=np.float32) / 255.0, (2, 0, 1))
        ),
    )
    assert "accuracy" in rep_clf.summary()
    assert (tmp_path / "clf" / rep_clf.manifest.run_id / "report.html").exists()

    # 2. Instance segmentation via generic (image, dict_target) iterable
    m = np.zeros((24, 24), dtype=bool)
    m[4:16, 4:16] = True
    inst_data = [
        (
            Image.new("RGB", (24, 24), (20, 30, 40)),
            {
                "boxes": np.array([[4.0, 4.0, 16.0, 16.0]]),
                "labels": np.array([1]),
                "masks": m[None, ...],
            },
        )
        for _ in range(3)
    ]
    rep_det = vision_trust.evaluate(
        CallableDetectorAdapter(
            lambda _i: {
                "boxes": np.array([[4.0, 4.0, 16.0, 16.0]]),
                "scores": np.array([0.9]),
                "labels": np.array([1]),
                "masks": m[None, ...],
            }
        ),
        inst_data,
        task="detection",
        suite="ci_smoke",
        category_names={1: "box"},
        output_dir=tmp_path / "inst",
    )
    assert rep_det.summary()["mask_map"] >= 0.99

    # 3. Semantic segmentation via HuggingFace-style dict iterable
    seg_data = [
        {
            "image": Image.new("RGB", (16, 16), (10, 10, 10)),
            "label": np.ones((16, 16), dtype=np.int64),
        }
        for _ in range(3)
    ]
    rep_seg = vision_trust.evaluate(
        lambda _i: np.stack([np.zeros((16, 16)), np.ones((16, 16)) * 4.0], axis=0),
        seg_data,
        task="segmentation",
        suite="ci_smoke",
        output_dir=tmp_path / "seg",
    )
    assert rep_seg.summary()["miou"] >= 0.99


def test_plugin_discovery_conflict_and_torch_free_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snap = dict(_COMPONENTS)
    try:
        ep = SimpleNamespace(
            name="demo_plugin_ood",
            load=lambda: {
                "name": "demo_plugin_ood",
                "builder": lambda: None,
                "task": "classification",
                "cost": "cheap",
                "description": "Sample community OOD plugin.",
            },
        )

        class _EPs:
            def select(self, group: str) -> list[Any]:
                return [ep] if group == "vision_trust.methods.ood" else []

        monkeypatch.setattr(
            "vision_trust.registry.importlib_metadata.entry_points",
            lambda: _EPs(),
        )
        found = discover_plugins(groups=["vision_trust.methods.ood"])
        assert len(found) == 1
        assert found[0].source == "plugin:demo_plugin_ood"

        described = describe_component("demo_plugin_ood", kind="ood")
        assert described[0].description == "Sample community OOD plugin."

        # Duplicate registration raises ValueError when on_conflict='error'.
        with pytest.raises(ValueError, match="Component conflict"):
            discover_plugins(groups=["vision_trust.methods.ood"], on_conflict="error")
    finally:
        _COMPONENTS.clear()
        _COMPONENTS.update(snap)

    # Verify CLI works completely torch-free (`torch` blocked in subprocess).
    code = (
        "import sys; sys.modules['torch'] = None; "
        "from vision_trust.cli import main; "
        "raise SystemExit(main(['components', 'describe', 'token_grad_cam']))"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["name"] == "token_grad_cam"
