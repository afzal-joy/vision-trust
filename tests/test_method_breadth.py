"""Tests for calibration, OOD, geometric, and adversarial methods."""

from __future__ import annotations

import numpy as np
import pytest

from vision_trust.core.cost import Cost, filter_by_budget, within_budget
from vision_trust.methods.calibration import IsotonicCalibrator
from vision_trust.methods.ood import (
    KNNMahalanobisDetector,
    feature_norm_scores,
    max_logit_scores,
    odin_preprocess,
)
from vision_trust.metrics.calibration import (
    compute_ace,
    compute_adaptive_ece,
    compute_classwise_ece,
)

# ------------------------------------------------------------------ calibration


def _probs_targets(n: int = 200, classes: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    probs = rng.dirichlet(np.ones(classes), size=n)
    targets = probs.argmax(axis=1).copy()
    # Corrupt a third of the labels so calibration is not perfect.
    flip = rng.choice(n, size=n // 3, replace=False)
    targets[flip] = (targets[flip] + 1) % classes
    return probs, targets


def test_adaptive_ece_is_bounded() -> None:
    probs, targets = _probs_targets()
    value = compute_adaptive_ece(probs, targets, n_bins=10)
    assert 0.0 <= value <= 1.0


def test_ace_equals_adaptive_ece() -> None:
    probs, targets = _probs_targets()
    assert compute_ace(probs, targets, n_bins=10) == compute_adaptive_ece(
        probs, targets, n_bins=10
    )


def test_adaptive_ece_differs_from_standard_ece() -> None:
    from vision_trust.metrics.calibration import compute_calibration_metrics

    probs, targets = _probs_targets()
    standard = compute_calibration_metrics(probs, targets, n_bins=10).ece
    adaptive = compute_adaptive_ece(probs, targets, n_bins=10)
    assert standard != pytest.approx(adaptive)


def test_classwise_ece_returns_every_class() -> None:
    probs, targets = _probs_targets(classes=5)
    result = compute_classwise_ece(probs, targets, n_bins=5)
    assert sorted(result) == [0, 1, 2, 3, 4]
    assert all(0.0 <= value <= 1.0 for value in result.values())


def test_adaptive_ece_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match=r"\[N, C\]"):
        compute_adaptive_ece(np.zeros((5,)), np.zeros((5,)))


def test_isotonic_preserves_prediction_and_normalises() -> None:
    probs, targets = _probs_targets(300)
    calibrator = IsotonicCalibrator()
    calibrator.fit(probs, targets)
    out = calibrator.transform(probs)

    assert np.allclose(out.sum(axis=1), 1.0)
    assert (out.argmax(axis=1) == probs.argmax(axis=1)).all()
    assert (out >= 0).all() and (out <= 1).all()


def test_isotonic_response_is_monotone() -> None:
    probs, targets = _probs_targets(300)
    calibrator = IsotonicCalibrator()
    calibrator.fit(probs, targets)
    assert calibrator._y is not None
    assert np.all(np.diff(calibrator._y) >= -1e-9)


def test_isotonic_requires_fit_before_transform() -> None:
    with pytest.raises(RuntimeError, match="must be fitted"):
        IsotonicCalibrator().transform(np.zeros((2, 2)))


# -------------------------------------------------------------------------- ood


def test_max_logit_matches_logit_maximum() -> None:
    logits = np.array([[1.0, 5.0, 3.0], [2.0, 2.0, 2.5]])
    assert np.allclose(max_logit_scores(logits), [5.0, 2.5])


def test_feature_norm_is_positive_l2_norm() -> None:
    from vision_trust.metrics.ood import compute_ood_metrics

    embeddings = np.array([[3.0, 4.0], [0.0, 0.0]])
    scores = feature_norm_scores(embeddings)
    assert np.allclose(scores, [5.0, 0.0])
    id_emb = np.ones((10, 4)) * 5.0
    ood_emb = np.ones((10, 4)) * 0.5
    m = compute_ood_metrics(feature_norm_scores(id_emb), feature_norm_scores(ood_emb))
    assert m.auroc == 1.0


def test_knn_scores_near_bank_members_highly() -> None:
    bank = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    detector = KNNMahalanobisDetector(k=1)
    detector.fit(bank)
    near = detector.score(np.array([[0.01, 0.01]]))[0]
    far = detector.score(np.array([[50.0, 50.0]]))[0]
    assert near > far


def test_knn_requires_fit() -> None:
    with pytest.raises(RuntimeError, match="must be fitted"):
        KNNMahalanobisDetector().score(np.zeros((1, 2)))


def test_knn_rejects_bad_k() -> None:
    with pytest.raises(ValueError, match="k must be > 0"):
        KNNMahalanobisDetector(k=0)


def test_odin_without_gradient_is_temperature_scaled_msp() -> None:
    logits = np.array([[1.0, 2.0], [3.0, 1.0]])
    scores = odin_preprocess(logits, temperature=10.0)
    assert scores.shape == (2,)
    assert ((scores > 0) & (scores <= 1)).all()


def test_odin_rejects_gradient_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="input_gradient must match"):
        odin_preprocess(np.zeros((3, 4)), input_gradient=np.zeros((3, 5)))


# --------------------------------------------------------------------- geometric


def test_geometric_perturbations_preserve_size() -> None:
    from PIL import Image

    from vision_trust.methods.geometric import GEOMETRIC_NAMES, apply_geometric

    image = Image.new("RGB", (32, 32), (200, 100, 50))
    for name in GEOMETRIC_NAMES:
        assert apply_geometric(image, name, 3).size == (32, 32)


def test_geometric_rejects_bad_severity() -> None:
    from PIL import Image

    from vision_trust.methods.geometric import apply_geometric

    image = Image.new("RGB", (8, 8))
    with pytest.raises(ValueError, match="severity must be between"):
        apply_geometric(image, "rotation", 6)


def test_geometric_rejects_unknown_name() -> None:
    from PIL import Image

    from vision_trust.methods.geometric import apply_geometric

    with pytest.raises(KeyError, match="Unknown geometric"):
        apply_geometric(Image.new("RGB", (8, 8)), "nope", 1)


def test_flip_is_visibly_different() -> None:
    from PIL import Image

    from vision_trust.methods.geometric import horizontal_flip

    image = Image.new("RGB", (4, 1))
    image.putpixel((0, 0), (255, 0, 0))
    image.putpixel((3, 0), (0, 0, 255))
    flipped = horizontal_flip(image)
    assert flipped.getpixel((0, 0)) == (0, 0, 255)
    assert flipped.getpixel((3, 0)) == (255, 0, 0)


# ------------------------------------------------------------------- adversarial


def test_fgsm_perturbation_respects_epsilon() -> None:
    torch = pytest.importorskip("torch")
    from torch import nn

    from vision_trust.methods.adversarial import fgsm_perturb

    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 4))
    images = torch.rand(4, 3, 8, 8)
    labels = torch.tensor([0, 1, 2, 3])
    epsilon = 0.05
    perturbed = fgsm_perturb(model, images, labels, epsilon=epsilon)
    delta = (perturbed - images).abs().max().item()
    assert delta <= epsilon + 1e-5


def test_pgd_perturbation_respects_epsilon() -> None:
    torch = pytest.importorskip("torch")
    from torch import nn

    from vision_trust.methods.adversarial import pgd_perturb

    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 4))
    images = torch.rand(4, 3, 8, 8)
    labels = torch.tensor([0, 1, 2, 3])
    epsilon = 0.04
    perturbed = pgd_perturb(model, images, labels, epsilon=epsilon, steps=5)
    assert (perturbed - images).abs().max().item() <= epsilon + 1e-5
    assert (perturbed >= 0).all() and (perturbed <= 1).all()


def test_adversarial_accuracy_reports_all_keys() -> None:
    torch = pytest.importorskip("torch")
    from torch import nn

    from vision_trust.methods.adversarial import adversarial_accuracy

    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 4))
    images = torch.rand(8, 3, 8, 8)
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    result = adversarial_accuracy(model, images, labels, method="fgsm", epsilon=0.05)
    assert set(result) == {"clean_accuracy", "adversarial_accuracy", "relative_drop"}


def test_adversarial_rejects_bad_epsilon() -> None:
    torch = pytest.importorskip("torch")
    from torch import nn

    from vision_trust.methods.adversarial import fgsm_perturb

    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 4))
    with pytest.raises(ValueError, match="epsilon must be > 0"):
        fgsm_perturb(model, torch.rand(2, 3, 8, 8), torch.tensor([0, 1]), epsilon=0.0)


# -------------------------------------------------------------------------- cost


def test_cost_ordering() -> None:
    assert within_budget(Cost.CHEAP, Cost.CHEAP)
    assert within_budget(Cost.CHEAP, Cost.EXPENSIVE)
    assert not within_budget(Cost.EXPENSIVE, Cost.CHEAP)


def test_budget_filter_selects_allowed_methods() -> None:
    methods = [
        ("saliency", Cost.CHEAP),
        ("grad_cam_pp", Cost.MODERATE),
        ("occlusion", Cost.EXPENSIVE),
    ]
    assert filter_by_budget(methods, Cost.MODERATE) == ["saliency", "grad_cam_pp"]
    assert filter_by_budget(methods, Cost.EXPENSIVE) == [
        "saliency",
        "grad_cam_pp",
        "occlusion",
    ]


def test_unknown_cost_is_excluded() -> None:
    assert not within_budget("nonsense", Cost.EXPENSIVE)
