"""External and analytical reference parity tests for vision-trust metrics."""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from vision_trust.core.types import DetectionInput, DetectionPrediction
from vision_trust.metrics.calibration import compute_calibration_metrics
from vision_trust.metrics.detection import compute_detection_metrics
from vision_trust.metrics.drift import (
    compute_confidence_drift,
    compute_embedding_drift,
    compute_prediction_drift,
)
from vision_trust.metrics.instance_segmentation import (
    compute_instance_segmentation_metrics,
)
from vision_trust.metrics.ood import compute_ood_metrics
from vision_trust.metrics.sanity import spearman_rank_correlation
from vision_trust.metrics.segmentation import compute_segmentation_metrics
from vision_trust.metrics.uncertainty import mcnemar_test


def test_analytical_reference_parity_all_core_metrics() -> None:
    rng = np.random.default_rng(1234)

    # 1. Calibration parity: independent loop over equal-width bins, Brier, NLL
    raw = rng.uniform(0.1, 1.0, size=(80, 4))
    probs = raw / raw.sum(axis=1, keepdims=True)
    targets = rng.integers(0, 4, size=80)
    cal = compute_calibration_metrics(probs, targets, n_bins=10)

    confs = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == targets).astype(float)
    edges = np.linspace(0.0, 1.0, 11)
    ref_ece, ref_mce = 0.0, 0.0
    for b in range(10):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (
            (confs >= lo) & (confs <= hi) if b == 0 else (confs > lo) & (confs <= hi)
        )
        if np.any(in_bin):
            gap = abs(float(correct[in_bin].mean()) - float(confs[in_bin].mean()))
            ref_ece += (float(in_bin.sum()) / len(confs)) * gap
            ref_mce = max(ref_mce, gap)
    oh = np.eye(4)[targets]
    ref_brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))
    ref_nll = float(
        -np.mean(np.log(np.clip(probs[np.arange(80), targets], 1e-12, 1.0)))
    )
    assert cal.ece == pytest.approx(ref_ece, abs=1e-12)
    assert cal.mce == pytest.approx(ref_mce, abs=1e-12)
    assert cal.brier == pytest.approx(ref_brier, abs=1e-12)
    assert cal.nll == pytest.approx(ref_nll, abs=1e-10)

    # 2. OOD AUROC parity via pairwise Mann-Whitney rank sum
    id_s = rng.normal(loc=2.0, scale=0.8, size=50)
    ood_s = rng.normal(loc=0.5, scale=0.8, size=40)
    ood = compute_ood_metrics(id_s, ood_s)
    pw = (id_s[:, None] > ood_s[None, :]).astype(float) + 0.5 * (
        id_s[:, None] == ood_s[None, :]
    ).astype(float)
    assert ood.auroc == pytest.approx(float(pw.mean()), abs=1e-12)

    # 3. Detection & Instance Mask AP parity on exact box + mask matches
    m1 = np.zeros((1, 8, 8), dtype=bool)
    m1[0, 1:5, 1:5] = True
    m2 = np.zeros((1, 8, 8), dtype=bool)
    m2[0, 1:4, 1:5] = True  # IoU = 12 / 16 = 0.75 exactly
    det = compute_detection_metrics(
        [(np.array([[1, 1, 5, 5]], dtype=float), np.array([0.9]), np.array([1]))],
        [(np.array([[1, 1, 5, 5]], dtype=float), np.array([1]))],
    )
    inst = compute_instance_segmentation_metrics(
        [
            DetectionPrediction(
                sample_id="a",
                boxes=np.array([[1, 1, 5, 5]], dtype=float),
                scores=np.array([0.9], dtype=float),
                labels=np.array([1], dtype=int),
                masks=m2,
            )
        ],
        [
            DetectionInput(
                sample_id="a",
                image=None,
                boxes=np.array([[1, 1, 5, 5]], dtype=float),
                labels=np.array([1], dtype=int),
                masks=m1,
            )
        ],
    )
    assert det.map == pytest.approx(1.0, abs=1e-12)
    # Mask IoU = 0.75 satisfies thresholds 0.50..0.75 (6/10 thresholds -> mask_map=0.6)
    assert inst.mask_map50 == pytest.approx(1.0, abs=1e-12)
    assert inst.mask_map75 == pytest.approx(1.0, abs=1e-12)
    assert inst.mask_map == pytest.approx(0.6, abs=1e-12)

    # 4. Semantic Segmentation confusion matrix mIoU & Dice parity
    gt_m = np.array([[0, 0, 1, 1], [0, 1, 1, 1]], dtype=np.int64)
    pr_m = np.array([[0, 1, 1, 1], [0, 0, 1, 1]], dtype=np.int64)
    # Class 0: TP=2, FP=1, FN=1 -> IoU=2/4=0.5, Dice=4/6=2/3
    # Class 1: TP=4, FP=1, FN=1 -> IoU=4/6=2/3, Dice=8/10=0.8
    seg = compute_segmentation_metrics([pr_m], [gt_m])
    assert seg.miou == pytest.approx(0.5 * (0.5 + 2.0 / 3.0), abs=1e-12)
    assert seg.dice == pytest.approx(0.5 * (2.0 / 3.0 + 0.8), abs=1e-12)

    # 5. Drift parity against analytical formulas
    cd = compute_confidence_drift([0.1, 0.3], [0.6, 0.8])
    assert cd["ks_statistic"] == pytest.approx(1.0, abs=1e-12)
    assert cd["wasserstein_1"] == pytest.approx(0.5, abs=1e-12)
    pd = compute_prediction_drift([0, 0, 1], [0, 1, 1])
    assert pd["tv_distance"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    ed = compute_embedding_drift([[0.0, 0.0]], [[3.0, 4.0]])
    assert ed["frechet_distance"] == pytest.approx(25.0, abs=1e-12)


def test_optional_sklearn_scipy_parity() -> None:
    sk_metrics = pytest.importorskip("sklearn.metrics")
    sp_stats = pytest.importorskip("scipy.stats")

    rng = np.random.default_rng(7)
    for id_s, ood_s in [
        (rng.normal(loc=1.8, scale=0.9, size=60), rng.normal(0.2, 0.9, size=60)),
        (
            np.array([0.9, 0.9, 0.5, 0.5, 0.2, 0.1]),
            np.array([0.5, 0.5, 0.3, 0.1, 0.1, 0.0]),
        ),
    ]:
        ood = compute_ood_metrics(id_s, ood_s)
        # vision-trust treats OOD as positive (1) with oodness = -scores.
        y_true = np.concatenate([np.zeros(len(id_s)), np.ones(len(ood_s))])
        oodness = -np.concatenate([id_s, ood_s])
        assert ood.auroc == pytest.approx(
            float(sk_metrics.roc_auc_score(y_true, oodness)), abs=1e-9
        )
        assert ood.aupr == pytest.approx(
            float(sk_metrics.average_precision_score(y_true, oodness)), abs=1e-9
        )

    raw_p = rng.uniform(0.05, 1.0, size=(120, 4))
    probs = raw_p / raw_p.sum(axis=1, keepdims=True)
    targets = rng.integers(0, 4, size=120)
    vt_cal = compute_calibration_metrics(probs, targets, n_bins=10)
    assert vt_cal.nll == pytest.approx(
        float(sk_metrics.log_loss(targets, probs, labels=[0, 1, 2, 3])), abs=1e-9
    )

    a = rng.uniform(0.1, 0.9, size=50)
    b = rng.uniform(0.2, 1.0, size=45)
    dr = compute_confidence_drift(a, b)
    assert dr["ks_statistic"] == pytest.approx(
        float(sp_stats.ks_2samp(a, b).statistic), abs=1e-9
    )
    assert dr["wasserstein_1"] == pytest.approx(
        float(sp_stats.wasserstein_distance(a, b)), abs=1e-9
    )

    ca = rng.random(80) < 0.8
    cb = rng.random(80) < 0.65
    a_only, b_only = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    sp_mcn = float(sp_stats.binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue)
    assert mcnemar_test(ca, cb).p_value == pytest.approx(sp_mcn, abs=1e-9)

    x1 = rng.normal(size=60)
    x2 = np.round(x1 * 0.7 + rng.normal(scale=0.5, size=60), 1)
    assert spearman_rank_correlation(x1, x2) == pytest.approx(
        float(sp_stats.spearmanr(x1, x2).statistic), abs=1e-9
    )


def test_optional_torchmetrics_pycocotools_captum_parity() -> None:
    torchmetrics = pytest.importorskip("torchmetrics")
    coco_mod = pytest.importorskip("pycocotools.coco")
    cocoeval_mod = pytest.importorskip("pycocotools.cocoeval")
    coco_mask = pytest.importorskip("pycocotools.mask")
    captum_attr = pytest.importorskip("captum.attr")
    torch = pytest.importorskip("torch")
    from torch import nn

    from vision_trust.methods.attribution import (
        IntegratedGradientsAttribution,
        SaliencyAttribution,
    )

    rng = np.random.default_rng(99)
    raw = rng.uniform(0.05, 1.0, size=(100, 4))
    probs_np = raw / raw.sum(axis=1, keepdims=True)
    targets_np = rng.integers(0, 4, size=100)
    probs = torch.from_numpy(probs_np).float()
    targets = torch.from_numpy(targets_np).long()
    vt_cal = compute_calibration_metrics(probs_np, targets_np, n_bins=10)
    tm_ece = float(
        torchmetrics.CalibrationError(
            task="multiclass", num_classes=4, n_bins=10, norm="l1"
        )(probs, targets)
    )
    tm_mce = float(
        torchmetrics.CalibrationError(
            task="multiclass", num_classes=4, n_bins=10, norm="max"
        )(probs, targets)
    )
    assert vt_cal.ece == pytest.approx(tm_ece, abs=1e-5)
    assert vt_cal.mce == pytest.approx(tm_mce, abs=1e-5)

    # Segmentation mIoU with ignore_index parity
    gt_seg = [rng.integers(0, 3, size=(24, 24), dtype=np.int64) for _ in range(3)]
    for g in gt_seg:
        g[:4, :4] = 255
    pr_seg = [rng.integers(0, 3, size=(24, 24), dtype=np.int64) for _ in range(3)]
    vt_seg = compute_segmentation_metrics(pr_seg, gt_seg, ignore_index=255)
    tm_iou = torchmetrics.JaccardIndex(
        task="multiclass", num_classes=3, ignore_index=255, average="macro"
    )
    for p_i, g_i in zip(pr_seg, gt_seg, strict=True):
        tm_iou.update(
            torch.from_numpy(p_i).unsqueeze(0), torch.from_numpy(g_i).unsqueeze(0)
        )
    assert vt_seg.miou == pytest.approx(float(tm_iou.compute()), abs=1e-5)

    # pycocotools Box + Instance Mask AP parity
    h, w = 48, 48
    gt_objs = [
        {"id": 1, "img": 0, "cat": 1, "box": [4, 4, 20, 24]},
        {"id": 2, "img": 1, "cat": 2, "box": [10, 8, 40, 36]},
    ]
    pred_objs = [
        {"img": 0, "cat": 1, "score": 0.95, "box": [4, 5, 20, 24]},
        {"img": 1, "cat": 2, "score": 0.80, "box": [12, 8, 38, 34]},
    ]

    def _mask(b: list[int]) -> np.ndarray:
        arr = np.zeros((h, w), dtype=np.uint8, order="F")
        x1, y1, x2, y2 = b
        arr[y1:y2, x1:x2] = 1
        return arr

    coco_gt_dict = {
        "images": [
            {"id": 0, "width": w, "height": h},
            {"id": 1, "width": w, "height": h},
        ],
        "categories": [{"id": 1, "name": "c1"}, {"id": 2, "name": "c2"}],
        "annotations": [],
    }
    for g in gt_objs:
        x1, y1, x2, y2 = g["box"]  # type: ignore[misc]
        rle = coco_mask.encode(_mask(g["box"]))  # type: ignore[arg-type]
        rle["counts"] = rle["counts"].decode("ascii")
        coco_gt_dict["annotations"].append(  # type: ignore[attr-defined]
            {
                "id": g["id"],
                "image_id": g["img"],
                "category_id": g["cat"],
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": float((x2 - x1) * (y2 - y1)),
                "iscrowd": 0,
                "segmentation": rle,
            }
        )
    coco_dt_list = []
    for p in pred_objs:
        x1, y1, x2, y2 = p["box"]  # type: ignore[misc]
        rle = coco_mask.encode(_mask(p["box"]))  # type: ignore[arg-type]
        rle["counts"] = rle["counts"].decode("ascii")
        coco_dt_list.append(
            {
                "image_id": p["img"],
                "category_id": p["cat"],
                "score": p["score"],
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "segmentation": rle,
            }
        )
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = coco_mod.COCO()
        coco_gt.dataset = coco_gt_dict
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(coco_dt_list)
        ev_box = cocoeval_mod.COCOeval(coco_gt, coco_dt, "bbox")
        ev_box.evaluate()
        ev_box.accumulate()
        ev_box.summarize()
        ev_seg = cocoeval_mod.COCOeval(coco_gt, coco_dt, "segm")
        ev_seg.evaluate()
        ev_seg.accumulate()
        ev_seg.summarize()

    vt_det_preds, vt_det_gts, vt_inst_preds, vt_inst_gts = [], [], [], []
    for img_id in (0, 1):
        ps = [p for p in pred_objs if p["img"] == img_id]
        gs = [g for g in gt_objs if g["img"] == img_id]
        pb = np.array([p["box"] for p in ps], dtype=float)
        psc = np.array([p["score"] for p in ps], dtype=float)
        pl = np.array([p["cat"] for p in ps], dtype=int)
        pm = np.stack([_mask(p["box"]).astype(bool) for p in ps], axis=0)  # type: ignore[arg-type]
        gb = np.array([g["box"] for g in gs], dtype=float)
        gl = np.array([g["cat"] for g in gs], dtype=int)
        gm = np.stack([_mask(g["box"]).astype(bool) for g in gs], axis=0)  # type: ignore[arg-type]
        vt_det_preds.append((pb, psc, pl))
        vt_det_gts.append((gb, gl))
        vt_inst_preds.append(
            DetectionPrediction(
                sample_id=str(img_id), boxes=pb, scores=psc, labels=pl, masks=pm
            )
        )
        vt_inst_gts.append(
            DetectionInput(
                sample_id=str(img_id), image=None, boxes=gb, labels=gl, masks=gm
            )
        )
    vt_det = compute_detection_metrics(vt_det_preds, vt_det_gts)
    vt_inst = compute_instance_segmentation_metrics(vt_inst_preds, vt_inst_gts)
    assert vt_det.map == pytest.approx(float(ev_box.stats[0]), abs=1e-5)
    assert vt_inst.mask_map == pytest.approx(float(ev_seg.stats[0]), abs=1e-5)

    # Captum Saliency & IntegratedGradients parity
    torch.manual_seed(0)
    cnn = nn.Sequential(
        nn.Conv2d(3, 6, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(6, 3),
    ).eval()
    x_in = torch.rand(1, 3, 16, 16)
    tgt = torch.tensor([1])
    vt_sal = SaliencyAttribution().explain(cnn, x_in, tgt, ["s0"])[0].attribution
    cap_sal = (
        captum_attr.Saliency(cnn)
        .attribute(x_in.clone().requires_grad_(True), target=1, abs=False)
        .abs()
        .max(dim=1)
        .values.squeeze(0)
        .detach()
        .numpy()
    )
    assert float(np.max(np.abs(vt_sal - cap_sal))) == pytest.approx(0.0, abs=1e-6)

    vt_ig = (
        IntegratedGradientsAttribution(steps=32)
        .explain(cnn, x_in, tgt, ["s0"])[0]
        .attribution
    )
    cap_ig = (
        captum_attr.IntegratedGradients(cnn)
        .attribute(
            x_in.clone(),
            baselines=torch.zeros_like(x_in),
            target=1,
            n_steps=32,
            method="riemann_right",
        )
        .abs()
        .max(dim=1)
        .values.squeeze(0)
        .detach()
        .numpy()
    )
    assert float(np.max(np.abs(vt_ig - cap_ig))) == pytest.approx(0.0, abs=1e-6)
