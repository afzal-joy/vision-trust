"""External and analytical reference parity tests for vision-trust metrics."""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from vision_trust.core.types import DetectionInput, DetectionPrediction
from vision_trust.methods.calibration import IsotonicCalibrator
from vision_trust.metrics.calibration import (
    compute_calibration_metrics,
    compute_classwise_ece,
)
from vision_trust.metrics.detection import compute_detection_metrics
from vision_trust.metrics.detection_trust import DetectionScoreCalibrator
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
from vision_trust.metrics.uncertainty import (
    mcnemar_test,
    minimum_detectable_difference,
    samples_needed,
    wilson_interval,
)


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

    # 6. Classwise ECE (Kull et al. 2019) does not fold p_c and (1 - p_c)
    p_bias = np.vstack([np.tile([0.8, 0.2], (50, 1)), np.tile([0.2, 0.8], (50, 1))])
    y_bias = np.concatenate([np.zeros(30, dtype=int), np.ones(70, dtype=int)])
    cw = compute_classwise_ece(p_bias, y_bias, n_bins=10)
    assert cw[0] == pytest.approx(0.20, abs=1e-12)
    assert cw[1] == pytest.approx(0.20, abs=1e-12)


def test_optional_sklearn_scipy_parity() -> None:
    sk_iso = pytest.importorskip("sklearn.isotonic")
    sk_metrics = pytest.importorskip("sklearn.metrics")
    sp_opt = pytest.importorskip("scipy.optimize")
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

    # IsotonicCalibrator PAV plateau parity vs sklearn.isotonic.IsotonicRegression
    p_iso = np.array([[0.55, 0.45], [0.80, 0.20], [0.90, 0.10]])
    y_iso = np.array([0, 1, 0])
    iso_vt = IsotonicCalibrator()
    iso_vt.fit(p_iso, y_iso)
    sk_ir = sk_iso.IsotonicRegression(out_of_bounds="clip").fit(
        p_iso.max(axis=1), (p_iso.argmax(axis=1) == y_iso).astype(float)
    )
    assert iso_vt._x is not None and iso_vt._y is not None
    assert float(np.interp(0.80, iso_vt._x, iso_vt._y)) == pytest.approx(
        float(sk_ir.predict([0.80])[0]), abs=1e-12
    )
    iso_big = IsotonicCalibrator()
    iso_big.fit(probs[:80], targets[:80])
    sk_big = sk_iso.IsotonicRegression(out_of_bounds="clip").fit(
        probs[:80].max(axis=1),
        (probs[:80].argmax(axis=1) == targets[:80]).astype(float),
    )
    assert iso_big._x is not None and iso_big._y is not None
    vt_big = np.interp(probs[80:].max(axis=1), iso_big._x, iso_big._y)
    assert (
        float(np.max(np.abs(vt_big - sk_big.predict(probs[80:].max(axis=1))))) < 1e-12
    )

    # Wilson interval & power analysis exact parity vs scipy.stats.norm.ppf
    for level in (0.80, 0.90, 0.95, 0.99):
        lo, hi = wilson_interval(7, 10, level=level)
        z = float(sp_stats.norm.ppf((1.0 + level) / 2.0))
        denom = 1.0 + z * z / 10.0
        ctr = 0.7 + z * z / 20.0
        margin = z * float(np.sqrt((0.7 * 0.3 + z * z / 40.0) / 10.0))
        assert lo == pytest.approx(max(0.0, (ctr - margin) / denom), abs=1e-9)
        assert hi == pytest.approx(min(1.0, (ctr + margin) / denom), abs=1e-9)

    z_a = float(sp_stats.norm.ppf(0.975))
    for pwr in (0.3, 0.5, 0.8):
        z_b = float(sp_stats.norm.ppf(pwr))
        ref_mdd = (z_a + z_b) * float(np.sqrt(2.0 * 0.5 * 0.5 / 100.0))
        assert minimum_detectable_difference(0.5, 100, power=pwr) == pytest.approx(
            ref_mdd, abs=1e-9
        )
        ref_n = int(np.ceil(2.0 * (z_a + z_b) ** 2 * 0.25 / (0.05**2)))
        assert samples_needed(0.05, p=0.5, power=pwr) == ref_n

    # DetectionScoreCalibrator convergence on extreme box scores vs BFGS
    dp_ext = [
        DetectionPrediction(
            sample_id="0",
            boxes=np.array(
                [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50], [60, 60, 70, 70]],
                dtype=float,
            ),
            scores=np.array([0.99999, 0.99999, 0.00001, 0.99999], dtype=float),
            labels=np.array([1, 1, 1, 1], dtype=int),
        )
    ]
    gt_ext = [
        DetectionInput(
            sample_id="0",
            image=None,
            boxes=np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float),
            labels=np.array([1, 1], dtype=int),
        )
    ]
    cal_det = DetectionScoreCalibrator()
    a_vt, b_vt = cal_det.fit(dp_ext, gt_ext)
    sc_arr = np.array([0.99999, 0.99999, 0.00001, 0.99999])
    y_arr = np.array([1.0, 1.0, 0.0, 0.0])
    x_logit = np.log(
        np.clip(sc_arr, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(sc_arr, 1e-6, 1.0 - 1e-6))
    )

    def _platt_obj(params: np.ndarray) -> float:
        z = np.clip(params[0] * x_logit + params[1], -40.0, 40.0)
        return float(
            np.mean(np.logaddexp(0.0, z) - y_arr * z)
            + 0.5 * 1e-3 * ((params[0] - 1.0) ** 2 + params[1] ** 2)
        )

    opt_platt = sp_opt.minimize(_platt_obj, np.array([1.0, 0.0]), method="BFGS")
    assert _platt_obj(np.array([a_vt, b_vt])) == pytest.approx(
        float(opt_platt.fun), abs=1e-6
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
        GradCAMPlusPlusAttribution,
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

    # pycocotools Box + Instance Mask AP parity (including overlapping same-class GTs)
    h, w = 48, 48
    gt_objs = [
        {"id": 1, "img": 0, "cat": 1, "box": [4, 4, 20, 24]},
        {"id": 2, "img": 0, "cat": 1, "box": [8, 4, 24, 24]},  # overlapping same-class
        {"id": 3, "img": 1, "cat": 2, "box": [10, 8, 40, 36]},
    ]
    pred_objs = [
        {"img": 0, "cat": 1, "score": 0.95, "box": [4, 4, 20, 24]},
        {"img": 0, "cat": 1, "score": 0.85, "box": [5, 4, 21, 24]},  # closer to GT1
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

    # GradCAM++ Chattopadhyay et al. (2018) Eq. (19) exact parity
    acts_cap: list[torch.Tensor] = []
    grads_cap: list[torch.Tensor] = []
    hook_h = cnn[0].register_forward_hook(
        lambda _m, _i, o: (
            (
                acts_cap.append(o),
                o.register_hook(lambda g: grads_cap.append(g)),
            )
            and None
        )
    )
    x_g = x_in.clone().detach().requires_grad_(True)
    cnn(x_g)[0, 1].backward()
    hook_h.remove()
    a_t, g_t = acts_cap[0].detach(), grads_cap[0].detach()
    g2, g3 = g_t.pow(2), g_t.pow(3)
    denom = 2.0 * g2 + a_t.sum(dim=(2, 3), keepdim=True) * g3
    denom = torch.where(denom.abs() < 1e-8, torch.ones_like(denom), denom)
    w_ref = ((g2 / denom) * torch.relu(g_t)).sum(dim=(2, 3), keepdim=True)
    cam_ref = torch.relu((w_ref * a_t).sum(dim=1))[0].numpy()
    span = float(cam_ref.max() - cam_ref.min())
    cam_ref = (cam_ref - cam_ref.min()) / span if span > 0 else np.zeros_like(cam_ref)
    vt_gcpp = GradCAMPlusPlusAttribution("0").explain(cnn, x_in, tgt, ["s0"])[0]
    assert float(np.max(np.abs(vt_gcpp.attribution - cam_ref))) == pytest.approx(
        0.0, abs=1e-6
    )
