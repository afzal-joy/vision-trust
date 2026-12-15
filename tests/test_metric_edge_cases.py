"""Regression tests for mathematical and metric edge-case fixes."""

from __future__ import annotations

import builtins
import math
import sys

import numpy as np
import pytest

from vision_trust.core.types import (
    DetectionInput,
    DetectionPrediction,
    SegmentationInput,
    SegmentationPrediction,
)
from vision_trust.methods.conformal import SplitConformalClassifier
from vision_trust.metrics.calibration import (
    compute_adaptive_ece,
    compute_calibration_metrics,
    compute_classwise_ece,
)
from vision_trust.metrics.detection import compute_detection_metrics
from vision_trust.metrics.faithfulness import (
    _resize_attribution,
    deletion_insertion_auc,
    energy_in_region,
    pointing_game,
)
from vision_trust.metrics.instance_segmentation import (
    _as_bool_masks,
    compute_instance_mask_boundary_metrics,
    compute_instance_segmentation_metrics,
    compute_mask_calibration,
)
from vision_trust.metrics.ood import (
    _average_precision,
    compute_ood_metrics,
    energy_scores,
    msp_scores,
)
from vision_trust.metrics.segmentation_trust import (
    StreamingPixelCalibrationAccumulator,
    compute_segmentation_abstention,
    pixel_uncertainty_map,
)
from vision_trust.metrics.slices import (
    compute_detection_slices,
    compute_segmentation_slices,
)


def test_detection_slices_metadata_preserves_index_after_f1_sort() -> None:
    gt_day = DetectionInput(
        sample_id="day.png",
        image=None,
        boxes=np.array([[0, 0, 20, 20]], dtype=float),
        labels=np.array([1], dtype=int),
        metadata={"tod": "day"},
    )
    pred_day = DetectionPrediction(
        sample_id="day.png",
        boxes=np.array([[0, 0, 20, 20]], dtype=float),
        scores=np.array([0.9], dtype=float),
        labels=np.array([1], dtype=int),
    )
    gt_night = DetectionInput(
        sample_id="night.png",
        image=None,
        boxes=np.array([[0, 0, 20, 20]], dtype=float),
        labels=np.array([1], dtype=int),
        metadata={"tod": "night"},
    )
    pred_night = DetectionPrediction(
        sample_id="night.png",
        boxes=np.array([[50, 50, 70, 70], [80, 80, 90, 90]], dtype=float),
        scores=np.array([0.8, 0.7], dtype=float),
        labels=np.array([1, 1], dtype=int),
    )
    res = compute_detection_slices(
        [pred_day, pred_night],
        [gt_day, gt_night],
        slice_keys=["tod"],
        score_threshold=0.25,
    )
    tod = res["metadata_slices"]["tod"]
    assert tod["day"]["map50"] == pytest.approx(1.0)
    assert tod["day"]["precision"] == pytest.approx(1.0)
    assert tod["day"]["recall"] == pytest.approx(1.0)
    assert tod["night"]["map50"] == pytest.approx(0.0)
    assert tod["night"]["precision"] == pytest.approx(0.0)
    assert tod["night"]["recall"] == pytest.approx(0.0)


def test_ood_aupr_tie_invariant_and_rejects_invalid() -> None:
    m = compute_ood_metrics(np.ones(10), np.ones(10))
    assert m.aupr == pytest.approx(0.5)

    # Permuting input order must yield identical AUPR on tied scores.
    y1 = np.array([0] * 10 + [1] * 16, dtype=bool)
    s1 = np.zeros(26, dtype=float)
    y2 = np.array([1] * 16 + [0] * 10, dtype=bool)
    s2 = np.zeros(26, dtype=float)
    assert _average_precision(y1, s1) == pytest.approx(16 / 26)
    assert _average_precision(y2, s2) == pytest.approx(16 / 26)

    with pytest.raises(ValueError, match="finite"):
        compute_ood_metrics(np.array([1.0, np.nan]), np.array([0.0]))
    with pytest.raises(ValueError, match="empty"):
        compute_ood_metrics(np.array([]), np.array([0.0]))
    with pytest.raises(ValueError, match="temperature"):
        energy_scores(np.array([[1.0, 2.0]]), temperature=0.0)
    with pytest.raises(ValueError, match="finite"):
        msp_scores(np.array([[np.inf, 0.0]]))


def test_conformal_exact_quantile_and_aps() -> None:
    # Small n: ceil((n + 1) * (1 - alpha)) > n -> qhat == inf -> all classes covered.
    cp_small = SplitConformalClassifier(alpha=0.1, score="lac")
    probs_cal = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.5, 0.5]])
    targets_cal = np.array([0, 0, 0, 0, 0])
    res_small = cp_small.fit(probs_cal, targets_cal)
    assert math.isinf(res_small.qhat)
    assert cp_small.predict_sets(np.array([[0.99, 0.01]])) == [[0, 1]]

    # Exact k-th order statistic: n=19, alpha=0.1 -> k=ceil(20*0.9)=18 -> sorted[17].
    cp_19 = SplitConformalClassifier(alpha=0.1, score="lac")
    probs_19 = np.column_stack(
        [np.linspace(0.51, 0.99, 19), np.linspace(0.49, 0.01, 19)]
    )
    targets_19 = np.zeros(19, dtype=int)
    res_19 = cp_19.fit(probs_19, targets_19)
    expected_scores = 1.0 - probs_19[:, 0]
    assert res_19.qhat == pytest.approx(float(np.sort(expected_scores)[17]))

    # Non-randomized APS with qhat == 1.0 must NOT append p==0 classes.
    cp_aps = SplitConformalClassifier(alpha=0.1, score="aps", randomized=False)
    probs_perfect = np.tile(np.array([[0.9, 0.1, 0.0]]), (20, 1))
    targets_perfect = np.zeros(20, dtype=int)
    # Force two calibration points to have true class=1 so k=19/20 gives qhat == 1.0.
    targets_perfect[-2:] = 1
    res_aps = cp_aps.fit(probs_perfect, targets_perfect)
    assert res_aps.qhat == pytest.approx(1.0)
    sets = cp_aps.predict_sets(np.array([[0.9, 0.1, 0.0], [1.0, 0.0, 0.0]]))
    assert sets[0] == [0, 1]
    assert sets[1] == [0]

    # Reject NaN/Inf probs.
    with pytest.raises(ValueError, match="finite"):
        cp_aps.fit(np.array([[np.nan, 1.0]]), np.array([0]))
    with pytest.raises(ValueError, match="finite"):
        cp_aps.predict_sets(np.array([[np.inf, 0.0]]))


def test_tide_miss_no_double_counting() -> None:
    gt = DetectionInput(
        sample_id="s0.png",
        image=None,
        boxes=np.array([[0, 0, 20, 20]], dtype=float),
        labels=np.array([1], dtype=int),
    )
    # Wrong class prediction on the only GT -> cls=1, miss=0.
    pred = DetectionPrediction(
        sample_id="s0.png",
        boxes=np.array([[0, 0, 20, 20]], dtype=float),
        scores=np.array([0.9], dtype=float),
        labels=np.array([2], dtype=int),
    )
    res = compute_detection_slices([pred], [gt], score_threshold=0.25)
    counts = res["error_taxonomy"]["counts"]
    assert counts["cls"] == 1
    assert counts["miss"] == 0
    assert res["error_taxonomy"]["total_errors"] == 1


def test_calibration_detection_instance_seg_and_torch_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # calibration.py: N=0, NaN/Inf, invalid prob rows, tie-invariant adaptive ECE.
    with pytest.raises(ValueError, match="empty"):
        compute_calibration_metrics(np.zeros((0, 2)), np.zeros((0,), dtype=int))
    with pytest.raises(ValueError, match="finite"):
        compute_calibration_metrics(np.array([[np.nan, 0.5]]), np.array([0]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_calibration_metrics(np.array([[1.0001, -0.0001]]), np.array([0]))
    with pytest.raises(ValueError, match="sum to 1.0"):
        compute_classwise_ece(np.array([[0.8, 0.8]]), np.array([0]))

    p_grouped = np.array([[0.8, 0.2]] * 5 + [[0.8, 0.2]] * 5)
    t_grouped = np.array([0] * 5 + [1] * 5)
    p_interleaved = p_grouped.copy()
    t_interleaved = np.array([0, 1] * 5)
    assert compute_adaptive_ece(p_grouped, t_grouped, n_bins=2) == pytest.approx(
        compute_adaptive_ece(p_interleaved, t_interleaved, n_bins=2)
    )

    # detection.py: n_gt > 0, n_pred == 0 populates per_class_ap = 0.0; rejects NaN.
    det = compute_detection_metrics(
        [(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))],
        [(np.array([[0.0, 0.0, 10.0, 10.0]]), np.array([3]))],
    )
    assert det.per_class_ap == {3: 0.0}
    assert det.per_class_ap50 == {3: 0.0}
    with pytest.raises(ValueError, match="finite"):
        compute_detection_metrics(
            [(np.array([[0.0, 0.0, 10.0, np.nan]]), np.array([0.9]), np.array([1]))],
            [(np.array([[0.0, 0.0, 10.0, 10.0]]), np.array([1]))],
        )

    # instance_segmentation.py: float mask >= 0.5, mask calibration None check.
    bools = _as_bool_masks(np.array([[[0.1, 0.5], [0.49, 0.9]]], dtype=float))
    assert np.array_equal(bools[0], np.array([[False, True], [False, True]]))
    with pytest.raises(ValueError, match="masks is None"):
        compute_mask_calibration(
            [
                DetectionPrediction(
                    sample_id="p0",
                    boxes=np.array([[0, 0, 4, 4]], dtype=float),
                    scores=np.array([0.9], dtype=float),
                    labels=np.array([1], dtype=int),
                    masks=None,
                )
            ],
            [
                DetectionInput(
                    sample_id="p0",
                    image=None,
                    boxes=np.array([[0, 0, 4, 4]], dtype=float),
                    labels=np.array([1], dtype=int),
                    masks=np.ones((1, 8, 8), dtype=bool),
                )
            ],
        )
    with pytest.raises(ValueError, match="finite"):
        compute_instance_segmentation_metrics(
            [
                DetectionPrediction(
                    sample_id="p0",
                    boxes=np.array([[0, 0, 4, 4]], dtype=float),
                    scores=np.array([np.nan], dtype=float),
                    labels=np.array([1], dtype=int),
                    masks=np.ones((1, 8, 8), dtype=bool),
                )
            ],
            [
                DetectionInput(
                    sample_id="p0",
                    image=None,
                    boxes=np.array([[0, 0, 4, 4]], dtype=float),
                    labels=np.array([1], dtype=int),
                    masks=np.ones((1, 8, 8), dtype=bool),
                )
            ],
        )

    # segmentation_trust.py: importable & runnable with torch blocked.
    real_import = builtins.__import__

    def _block_torch(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch blocked")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.delitem(
        sys.modules, "vision_trust.metrics.segmentation_trust", raising=False
    )
    monkeypatch.setitem(sys.modules, "torch", None)  # type: ignore[arg-type]
    monkeypatch.setattr(builtins, "__import__", _block_torch)

    import vision_trust.metrics.segmentation_trust as st

    acc = st.StreamingPixelCalibrationAccumulator(n_bins=5)
    logits = np.zeros((2, 4, 4), dtype=np.float32)
    logits[0] = 2.0
    acc.update(
        np.zeros((4, 4), dtype=int), np.zeros((4, 4), dtype=int), semantic_logits=logits
    )
    assert acc.compute().n_pixels == 16

    # NaN rejection in segmentation_trust.py
    acc_bad = StreamingPixelCalibrationAccumulator(n_bins=5)
    bad_logits = logits.copy()
    bad_logits[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        acc_bad.update(
            np.zeros((4, 4), dtype=int),
            np.zeros((4, 4), dtype=int),
            semantic_logits=bad_logits,
        )
    with pytest.raises(ValueError, match="finite"):
        pixel_uncertainty_map(bad_logits, method="msp")
    with pytest.raises(ValueError, match="finite"):
        compute_segmentation_abstention(
            [
                SegmentationPrediction(
                    sample_id="s0",
                    semantic_mask=np.zeros((4, 4), dtype=int),
                    pixel_confidence=np.full((4, 4), np.nan),
                )
            ],
            [
                SegmentationInput(
                    sample_id="s0", image=None, mask=np.zeros((4, 4), dtype=int)
                )
            ],
        )


def test_coco_size_bucket_cross_boundary_match() -> None:
    # GT area = 1020 (< 1024, small); pred area = 1030 (>= 1024, medium) with ~0.99 IoU.
    gt = DetectionInput(
        sample_id="b.png",
        image=None,
        boxes=np.array([[0.0, 0.0, 32.0, 31.875]], dtype=float),
        labels=np.array([1], dtype=int),
    )
    pred = DetectionPrediction(
        sample_id="b.png",
        boxes=np.array([[0.0, 0.0, 32.0, 32.1875]], dtype=float),
        scores=np.array([0.95], dtype=float),
        labels=np.array([1], dtype=int),
    )
    res = compute_detection_slices([pred], [gt], score_threshold=0.25)
    small = res["size_buckets"]["small"]
    medium = res["size_buckets"]["medium"]
    assert small["tp"] == 1
    assert small["fn"] == 0
    assert small["ap50"] == pytest.approx(1.0)
    assert medium["fp"] == 0


def test_boundary_degeneracy_semantic_and_instance() -> None:
    # 1-class semantic mask -> boundary_pixels == 0 -> gap == 0.0.
    gt = np.zeros((8, 8), dtype=np.int64)
    pred = np.zeros((8, 8), dtype=np.int64)
    seg_slices = compute_segmentation_slices(
        [SegmentationPrediction(sample_id="m0", semantic_mask=pred)],
        [SegmentationInput(sample_id="m0", image=None, mask=gt)],
        boundary_width=2,
    )
    bvi = seg_slices["boundary_vs_interior"]
    assert bvi["has_boundaries"] is False
    assert bvi["boundary_miou"] == pytest.approx(bvi["interior_miou"])
    assert bvi["boundary_interior_gap"] == pytest.approx(0.0)

    # Thin instance mask eroded to empty interior -> gap == 0.0 (not -1.0).
    thin_mask = np.zeros((1, 8, 8), dtype=bool)
    thin_mask[0, 2:5, 1:7] = True
    inst_b = compute_instance_mask_boundary_metrics(
        [
            DetectionPrediction(
                sample_id="t0",
                boxes=np.array([[1, 2, 7, 5]], dtype=float),
                scores=np.array([0.9], dtype=float),
                labels=np.array([1], dtype=int),
                masks=thin_mask,
            )
        ],
        [
            DetectionInput(
                sample_id="t0",
                image=None,
                boxes=np.array([[1, 2, 7, 5]], dtype=float),
                labels=np.array([1], dtype=int),
                masks=thin_mask,
            )
        ],
        boundary_width=2,
    )
    assert inst_b["has_interior"] is False
    assert inst_b["mean_boundary_interior_gap"] == pytest.approx(0.0)


def test_faithfulness_float32_resize_nan_rejection_and_smooth_auc() -> None:
    # Float32 resize preserves non-peak dynamic range on skewed maps.
    skewed = np.array(
        [
            [100.0, 0.001, 0.002, 0.003],
            [0.004, 0.005, 0.006, 0.007],
            [0.008, 0.009, 0.010, 0.011],
            [0.012, 0.013, 0.014, 0.015],
        ],
        dtype=np.float32,
    )
    resized = _resize_attribution(skewed, 8, 8)
    assert resized.dtype == np.float32
    assert len(np.unique(resized[2:, 2:])) > 4

    bad_map = np.full((4, 4), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        _resize_attribution(bad_map, 8, 8)
    with pytest.raises(ValueError, match="finite"):
        energy_in_region(bad_map, box=[0, 0, 2, 2])
    with pytest.raises(ValueError, match="finite"):
        pointing_game(bad_map, box=[0, 0, 2, 2])

    torch = pytest.importorskip("torch")
    x = torch.ones(1, 1, 4, 4)
    attr = np.ones((4, 4), dtype=np.float32)
    del_auc, ins_auc = deletion_insertion_auc(
        lambda inp: np.full(len(inp), 0.5, dtype=float), x, [attr], steps=4
    )
    assert 0.0 <= del_auc <= 1.0
    assert 0.0 <= ins_auc <= 1.0
    assert del_auc == pytest.approx(0.0)
    assert ins_auc == pytest.approx(0.0)


def test_temperature_scaler_torch_free_and_convex_nll(tmp_path: object) -> None:
    import subprocess
    from pathlib import Path

    from vision_trust.methods.calibration import TemperatureScaler

    rng = np.random.default_rng(123)
    logits = rng.normal(scale=2.0, size=(200, 4))
    # Overconfident logits: true labels are noisier than raw softmax suggests.
    targets = logits.argmax(axis=1).copy()
    flip = rng.choice(200, size=60, replace=False)
    targets[flip] = (targets[flip] + 1) % 4

    scaler = TemperatureScaler()
    res = scaler.fit(logits, targets)
    assert res.temperature > 1.0
    assert scaler.temperature == pytest.approx(res.temperature)

    # Verify convexity optimality: NLL at T* <= NLL at perturbed temperatures.
    def _nll(temp: float) -> float:
        p = TemperatureScaler.logits_to_probs(logits / temp)
        return float(-np.mean(np.log(np.maximum(p[np.arange(200), targets], 1e-12))))

    assert _nll(res.temperature) <= _nll(res.temperature * 0.8) + 1e-9
    assert _nll(res.temperature) <= _nll(res.temperature * 1.2) + 1e-9

    with pytest.raises(ValueError, match="finite"):
        scaler.fit(np.array([[np.nan, 1.0]]), np.array([0]))
    with pytest.raises(ValueError, match="non-empty"):
        scaler.fit(np.zeros((0, 2)), np.zeros(0, dtype=int))

    single_class_res = TemperatureScaler().fit(
        np.zeros((5, 1), dtype=float), np.zeros(5, dtype=int)
    )
    assert single_class_res.temperature == pytest.approx(1.0)

    # Fresh subprocess with sys.modules["torch"] = None for standard cls & quick seg.
    assert isinstance(tmp_path, Path)
    out_dir = tmp_path / "torch_free_runs"
    script = f"""
import sys
sys.modules["torch"] = None
import numpy as np
from PIL import Image
import vision_trust
from vision_trust.core.types import ClassificationInput, SegmentationInput
from vision_trust.methods.calibration import TemperatureScaler

sc = TemperatureScaler()
res = sc.fit(
    np.array([[3.0, 0.1], [0.1, 3.0], [3.0, 0.1], [0.1, 3.0]]),
    np.array([0, 0, 1, 1]),
)
assert res.temperature > 1.0

cls_samples = [
    ClassificationInput(
        sample_id=f"c{{i}}.png",
        image=Image.new("RGB", (16, 16), (i * 20 % 255, 40, 80)),
        target=i % 2,
    )
    for i in range(6)
]
def cls_fn(img):
    arr = np.asarray(img, dtype=np.float32)
    m = float(arr.mean()) / 255.0
    return np.array([2.0 * m, 2.0 * (1.0 - m)], dtype=np.float32)

cls_rep = vision_trust.evaluate(
    cls_fn,
    cls_samples,
    task="classification",
    suite="standard",
    output_dir={str(out_dir / "cls")!r},
    budget="cheap",
)
assert "temperature_scaling" in cls_rep.sections["calibration"]

seg_samples = [
    SegmentationInput(
        sample_id=f"s{{i}}.png",
        image=Image.new("RGB", (16, 16), (30, 60, 90)),
        mask=np.zeros((16, 16), dtype=np.int64),
    )
    for i in range(4)
]
def seg_fn(img):
    h, w = img.size[1], img.size[0]
    logits = np.zeros((2, h, w), dtype=np.float32)
    logits[0] = 2.0
    return logits

seg_rep = vision_trust.evaluate(
    seg_fn,
    seg_samples,
    task="segmentation",
    suite="quick",
    output_dir={str(out_dir / "seg")!r},
    budget="cheap",
)
assert "temperature_scaling" in seg_rep.sections["calibration"]
print("TORCH_FREE_TEMP_SCALING_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "TORCH_FREE_TEMP_SCALING_OK" in proc.stdout
