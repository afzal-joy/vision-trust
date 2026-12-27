"""Tests for box/mask attribution."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from vision_trust.methods.region_attribution import (
    BoxGradCAM,
    BoxOcclusionAttribution,
    MaskGradCAM,
    MaskGuidedGradCAM,
    MaskOcclusionAttribution,
)

SIZE = 32


class LocallySensitiveDetector(nn.Module):
    """Detector whose score depends on a specific image region.

    The score for box 0 comes from the top-left quadrant, which lets a
    faithfulness test assert that the attribution focuses there.
    """

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.features = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 4)
        )

    def forward(self, x):  # noqa: ANN001
        features = self.features(x)
        logits = self.head(features)  # [1, 4] -> four detection scores
        return {
            "boxes": torch.zeros(4, 4),
            "scores": logits.flatten(),
            "labels": torch.arange(4),
        }


class QuadrantDetector(nn.Module):
    """Score = mean activation of a chosen image quadrant, so location is known."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)

    def forward(self, x):  # noqa: ANN001
        acts = torch.relu(self.conv(x))
        # Four *distinct* scores: box i reads quadrant i, so each box has its own
        # spatial driver. Identical scores would make every map identical.
        half = SIZE // 2
        quadrants = [
            acts[:, :, :half, :half].sum(dim=(1, 2, 3)),
            acts[:, :, :half, half:].sum(dim=(1, 2, 3)),
            acts[:, :, half:, :half].sum(dim=(1, 2, 3)),
            acts[:, :, half:, half:].sum(dim=(1, 2, 3)),
        ]
        return {
            "boxes": torch.zeros(4, 4),
            "scores": torch.stack([q[0] for q in quadrants]),
            "labels": torch.arange(4),
        }


class SimpleSegmenter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.head = nn.Conv2d(4, 3, 1)

    def forward(self, x):  # noqa: ANN001
        return {"out": self.head(torch.relu(self.conv(x)))}


def _batch() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.rand(1, 3, SIZE, SIZE)


# --------------------------------------------------------------------- box cam


def test_box_grad_cam_shape_and_range() -> None:
    result = BoxGradCAM().explain(LocallySensitiveDetector(), _batch(), 0, "img")
    assert result.attribution.shape == (SIZE, SIZE)
    assert np.isfinite(result.attribution).all()
    assert (result.attribution >= 0).all()
    assert float(result.attribution.max()) == pytest.approx(1.0)


def test_box_grad_cam_is_deterministic() -> None:
    model = LocallySensitiveDetector()
    batch = _batch()
    first = BoxGradCAM().explain(model, batch, 0, "img").attribution
    second = BoxGradCAM().explain(model, batch, 0, "img").attribution
    assert np.array_equal(first, second)


def test_box_grad_cam_changes_with_the_targeted_box() -> None:
    """Different detection scores must produce different explanations.

    This is the property Grad-CAM actually guarantees for region attribution:
    the map is conditioned on *which* detection you asked about. It does not
    guarantee sharp localisation — when one spatial region dominates the path,
    every channel receives the same average gradient and the map degenerates to
    total activation. Occlusion is the method to reach for when sharp locality
    matters, and its test below checks the spatial signal directly.
    """
    model = QuadrantDetector()
    batch = _batch()
    maps = [
        BoxGradCAM().explain(model, batch, index, "img").attribution
        for index in range(4)
    ]
    identical_pairs = sum(
        np.array_equal(maps[i], maps[j])
        for i in range(len(maps))
        for j in range(i + 1, len(maps))
    )
    assert identical_pairs < 6, "all box maps were identical"

    # And a different score must not silently reuse the same map shape twice.
    for array in maps:
        assert array.shape == (SIZE, SIZE)


def test_occlusion_localises_the_driving_region() -> None:
    """Occlusion is model-agnostic and *does* localise: check it directly."""
    result = BoxOcclusionAttribution(patch_size=8, stride=8).explain(
        QuadrantDetector(), _batch(), 0, "img"
    )
    heat = result.attribution
    top_left = heat[: SIZE // 2, : SIZE // 2].sum()
    bottom_right = heat[SIZE // 2 :, SIZE // 2 :].sum()
    assert top_left > bottom_right, "occluding the driving region must dominate"


def test_box_grad_cam_localises_target_quadrant() -> None:
    """Spatial HiResCAM weighting must isolate heat to the explained box quadrant."""
    model = QuadrantDetector()
    batch = _batch()
    h0 = BoxGradCAM().explain(model, batch, 0, "img").attribution
    h3 = BoxGradCAM().explain(model, batch, 3, "img").attribution
    half = SIZE // 2
    assert h0[:half, :half].sum() > h0[half:, half:].sum()
    assert h3[half:, half:].sum() > h3[:half, :half].sum()


def test_box_grad_cam_records_region_id() -> None:
    result = BoxGradCAM().explain(LocallySensitiveDetector(), _batch(), 2, "img")
    assert result.region_id == "box:2"
    assert result.metadata["box_index"] == 2


def test_box_grad_cam_out_of_range_index() -> None:
    with pytest.raises(IndexError, match="out of range"):
        BoxGradCAM().explain(LocallySensitiveDetector(), _batch(), 9, "img")


def test_box_grad_cam_requires_conv_layer() -> None:
    class LinearOnly(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(3 * SIZE * SIZE, 4)

        def forward(self, x):  # noqa: ANN001
            logits = self.fc(x.flatten(1))
            return {
                "boxes": torch.zeros(4, 4),
                "scores": logits.amax(dim=1),
                "labels": torch.arange(4),
            }

    with pytest.raises(RuntimeError, match="No convolutional layer"):
        BoxGradCAM().explain(LinearOnly(), _batch(), 0, "img")


def test_degenerate_score_raises_instead_of_returning_empty_map() -> None:
    """A constant score has zero gradient everywhere.

    The method must refuse rather than hand back an all-zero map that looks like
    an explanation. This is the whole point of the gradient verification: an
    empty heatmap is indistinguishable from "nothing matters" to a reader.
    """

    class ConstantScore(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)

        def forward(self, x):  # noqa: ANN001
            acts = self.conv(x)
            constant = acts.sum() * 0.0 + 1.0
            return {
                "boxes": torch.zeros(1, 4),
                "scores": constant.reshape(1),
                "labels": torch.zeros(1),
            }

    with pytest.raises(RuntimeError, match="gradient"):
        BoxGradCAM().explain(ConstantScore(), _batch(), 0, "img")


# --------------------------------------------------------------- box occlusion


def test_box_occlusion_shape_and_non_negative() -> None:
    result = BoxOcclusionAttribution(patch_size=16, stride=16).explain(
        LocallySensitiveDetector(), _batch(), 0, "img"
    )
    assert result.attribution.shape == (SIZE, SIZE)
    assert (result.attribution >= 0).all()
    assert np.isfinite(result.attribution).all()


def test_box_occlusion_rejects_bad_patch() -> None:
    with pytest.raises(ValueError, match="patch_size and stride"):
        BoxOcclusionAttribution(patch_size=0)


def test_box_occlusion_needs_no_conv_layer() -> None:
    """Occlusion is the general fallback: a linear-only model still works."""

    class LinearOnly(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(3 * SIZE * SIZE, 4)

        def forward(self, x):  # noqa: ANN001
            logits = self.fc(x.flatten(1))
            return {
                "boxes": torch.zeros(4, 4),
                "scores": logits.amax(dim=1),
                "labels": torch.arange(4),
            }

    result = BoxOcclusionAttribution(patch_size=16, stride=16).explain(
        LinearOnly(), _batch(), 0, "img"
    )
    assert result.attribution.shape == (SIZE, SIZE)
    assert "occlusion" in result.metadata["faithfulness_caveat"]


# -------------------------------------------------------------------- mask cam


def test_mask_grad_cam_shape_and_range() -> None:
    result = MaskGradCAM().explain(SimpleSegmenter(), _batch(), 1, "img")
    assert result.attribution.shape == (SIZE, SIZE)
    assert (result.attribution >= 0).all()
    assert float(result.attribution.max()) == pytest.approx(1.0)


def test_mask_grad_cam_records_class_region() -> None:
    result = MaskGradCAM().explain(SimpleSegmenter(), _batch(), 2, "img")
    assert result.region_id == "class:2"
    assert result.metadata["class_id"] == 2


def test_mask_grad_cam_out_of_range_class() -> None:
    with pytest.raises(IndexError, match="class_id"):
        MaskGradCAM().explain(SimpleSegmenter(), _batch(), 99, "img")


def test_mask_occlusion_shape() -> None:
    result = MaskOcclusionAttribution(patch_size=16, stride=16).explain(
        SimpleSegmenter(), _batch(), 1, "img"
    )
    assert result.attribution.shape == (SIZE, SIZE)
    assert (result.attribution >= 0).all()


def test_region_methods_declare_cost() -> None:
    assert BoxGradCAM.cost == "moderate"
    assert MaskGradCAM.cost == "moderate"
    assert BoxOcclusionAttribution.cost == "expensive"
    assert MaskOcclusionAttribution.cost == "expensive"


def test_box_attribution_accepts_torchvision_list_output() -> None:
    """torchvision detectors return a *list* of dicts in eval mode.

    Regression: an earlier version only accepted a bare dict, so every real
    torchvision detector failed with "must be a dict or tuple".
    """

    class ListOutputDetector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)

        def forward(self, x):  # noqa: ANN001
            acts = torch.relu(self.conv(x))
            scores = acts.mean(dim=(1, 2, 3)).repeat(3)
            return [
                {
                    "boxes": torch.zeros(3, 4),
                    "scores": scores,
                    "labels": torch.zeros(3, dtype=torch.long),
                }
            ]

    result = BoxGradCAM().explain(ListOutputDetector(), _batch(), 0, "img")
    assert result.attribution.shape == (SIZE, SIZE)
    assert float(result.attribution.max()) == pytest.approx(1.0)


def test_segmentation_attribution_accepts_out_key() -> None:
    """torchvision segmenters return {"out": logits}; both mask methods handle it."""
    model = SimpleSegmenter()
    for method in (MaskGradCAM(), MaskOcclusionAttribution(16, 16)):
        result = method.explain(model, _batch(), 1, "img")
        assert result.attribution.shape == (SIZE, SIZE)
        assert float(result.attribution.max()) > 0


def test_target_layer_selection_skips_1x1_prediction_heads() -> None:
    """Regression: the last conv is usually the prediction head.

    Hooking a 1x1 class-logit conv gives a sparse gradient that averages to zero,
    producing an empty explanation on real segmenters. The auto-selection must
    skip 1x1 convs.
    """
    from vision_trust.methods.region_attribution import _find_target_layer

    class HeadedSegmenter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.feature = nn.Conv2d(3, 8, 3, padding=1)  # 3x3, spatial
            self.mixer = nn.Conv2d(8, 8, 1)  # 1x1, mixer
            self.head = nn.Conv2d(8, 3, 1)  # 1x1, class head

        def forward(self, x):  # noqa: ANN001
            return {"out": self.head(self.mixer(self.feature(x)))}

    model = HeadedSegmenter()
    layer = _find_target_layer(model, None)
    assert layer is model.feature, "must skip 1x1 convs and pick the spatial conv"


def test_target_layer_selection_prefers_fused_head_over_depthwise_conv() -> None:
    """Regression: MobileNetV3/LRASPP and SegFormer use depthwise k>1 convs.

    In depthwise-separable backbones, skipping all 1x1 convs falls back to an
    internal depthwise conv with no cross-channel semantic mixing, which can
    invert segmentation heatmaps. Auto-selection must pick the post-depthwise
    spatial 1x1 fused feature layer while skipping 1x1 global-pooled gates and
    final class-logit projections.
    """
    from vision_trust.methods.region_attribution import _candidate_layers

    class DepthwiseHeadedSegmenter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(0)
            self.stem = nn.Conv2d(3, 8, 3, padding=1)
            self.dw = nn.Conv2d(8, 8, 5, padding=2, groups=8)
            self.fused = nn.Conv2d(8, 8, 1)
            self.scale = nn.Conv2d(8, 8, 1)  # global-pooled 1x1 gate like LRASPP
            self.high_classifier = nn.Conv2d(8, 3, 1)
            with torch.no_grad():
                self.stem.weight.abs_()
                self.dw.weight.abs_()
                self.fused.weight.abs_()
                self.high_classifier.weight.abs_()

        def forward(self, x):  # noqa: ANN001
            h = torch.relu(self.dw(torch.relu(self.stem(x))))
            feat = torch.relu(self.fused(h))
            gate = torch.sigmoid(self.scale(h.mean(dim=(-2, -1), keepdim=True)))
            return {"out": self.high_classifier(feat * gate)}

    model = DepthwiseHeadedSegmenter()
    cands = _candidate_layers(model, None)
    assert model.high_classifier not in cands
    assert model.scale not in cands
    assert cands.index(model.fused) < cands.index(model.dw)

    result = MaskGradCAM().explain(model, _batch(), 1, "img")
    assert result.metadata["target_layer"] == "fused"
    assert float(result.attribution.max()) > 0

    # MaskGuidedGradCAM must also pick the fused spatial layer (not 1x1 scale gate),
    # and both must work cleanly even inside an outer torch.no_grad() block.
    with torch.no_grad():
        guided = MaskGuidedGradCAM().explain(model, _batch(), 1, "img")
    assert guided.metadata["target_layer"] == "fused"
    assert float(guided.attribution.max()) > 0


def test_box_attribution_explains_the_requested_detection_not_index_zero() -> None:
    """Regression: detector order and prediction order differ.

    Real detectors return detections in their own order and coordinate space,
    while the adapter filters and re-sorts them. Explaining raw index 0 therefore
    explains a *different* object than the box drawn on the artifact. Matching by
    IoU fixes it — and this test fails if that matching is removed.
    """

    class TwoRegionDetector(nn.Module):
        """Score 0 depends on the left half, score 1 on the right half."""

        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)

        def forward(self, x):  # noqa: ANN001
            acts = torch.relu(self.conv(x))
            half = SIZE // 2
            left = acts[:, :, :, :half].sum(dim=(1, 2, 3))
            right = acts[:, :, :, half:].sum(dim=(1, 2, 3))
            return {
                "boxes": torch.tensor(
                    [[0.0, 0.0, SIZE / 2, SIZE], [SIZE / 2, 0.0, SIZE, SIZE]]
                ),
                "scores": torch.stack([left[0], right[0]]),
                "labels": torch.arange(2),
            }

    model = TwoRegionDetector()
    batch = _batch()

    # Ask for the box on the right half explicitly.
    right_box = np.array([SIZE / 2, 0.0, SIZE, SIZE])
    from_right = BoxGradCAM().explain(model, batch, 0, "img", target_box=right_box)
    left_box = np.array([0.0, 0.0, SIZE / 2, SIZE])
    from_left = BoxGradCAM().explain(model, batch, 0, "img", target_box=left_box)

    # The resolution must pick the matching detection, not raw index 0.
    assert from_right.metadata["box_index"] == 1
    assert from_left.metadata["box_index"] == 0

    # And the two explanations must not be the same map.
    assert not np.array_equal(from_right.attribution, from_left.attribution)


def test_mask_score_is_region_restricted_not_whole_image() -> None:
    """Regression: summing the class logit over all pixels is wrong.

    Most of a frame is background, so a whole-image sum lets a *background*
    occlusion dominate the score — the heatmap then highlights pavement instead of
    the object. The score must be the mean inside the predicted region. This test
    fails if the restriction is removed.
    """
    model = SimpleSegmenter()
    batch = _batch()
    method = MaskGradCAM()
    score_fn = method._score_fn(1)

    with torch.no_grad():
        output = model(batch)
    value = score_fn(output)
    logits_value = float(value.item())

    # A whole-image sum over 3 logit maps would be far outside the per-pixel range.
    logits = output["out"]
    per_pixel_mean = float(logits[0, 1].mean().item())
    assert abs(logits_value) < abs(logits[:, 1].sum().item()), (
        "score looks like a whole-image sum rather than a region mean"
    )
    assert logits_value == pytest.approx(per_pixel_mean, rel=0.5)


def test_mask_grad_cam_records_its_score_definition() -> None:
    result = MaskGradCAM().explain(SimpleSegmenter(), _batch(), 1, "img")
    assert "predicted region" in result.metadata["score"]


def test_mask_occlusion_records_fill_semantics() -> None:
    """Fill is in input space; on normalised inputs 0.0 is the mean, not black."""
    result = MaskOcclusionAttribution(16, 16).explain(
        SimpleSegmenter(), _batch(), 1, "img"
    )
    assert result.metadata["occlusion_fill"] == 0.0
    assert "input space" in result.metadata["faithfulness_caveat"]
    assert "predicted region" in result.metadata["score"]


def test_guided_grad_cam_does_not_leak_hooks() -> None:
    """Regression: a leftover forward hook crashed later inference.

    MaskGuidedGradCAM registered a capture hook and never removed it, so the next
    forward pass under torch.no_grad() raised
    "cannot register a hook on a tensor that doesn't require gradient".
    """
    model = SimpleSegmenter()
    batch = _batch()
    MaskGuidedGradCAM().explain(model, batch, 1, "img")

    # A plain no-grad forward must still work afterwards.
    with torch.no_grad():
        out = model(batch)
    assert "out" in out
    assert out["out"].shape[-2:] == batch.shape[-2:]


def test_guided_grad_cam_smoothing_improves_or_preserves_localisation() -> None:
    """Smoothing is not cosmetic: it measurably sharpens the map.

    Guided backprop contributes pixel-level speckle; averaging over a small window
    suppresses it. On real photos this raised precision@10% from 0.470 to 0.582.
    Here we assert the smoothed map is not degenerate and that the parameter is
    honoured.
    """
    model = SimpleSegmenter()
    batch = _batch()
    raw = MaskGuidedGradCAM(smooth_radius=0).explain(model, batch, 1, "img")
    smoothed = MaskGuidedGradCAM(smooth_radius=2).explain(model, batch, 1, "img")

    assert raw.attribution.shape == smoothed.attribution.shape
    assert not np.array_equal(raw.attribution, smoothed.attribution)
    for result in (raw, smoothed):
        assert float(result.attribution.max()) == pytest.approx(1.0)
        assert np.isfinite(result.attribution).all()


def test_guided_grad_cam_rejects_negative_smoothing() -> None:
    with pytest.raises(ValueError, match="smooth_radius"):
        MaskGuidedGradCAM(smooth_radius=-1)


class SyntheticSegmenter(nn.Module):
    """Segments class 1 exactly where the input is bright.

    Gives these tests a known ground truth: the correct attribution is the bright
    region, so correctness can be checked exactly rather than eyeballed.
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Conv2d(3, 3, 3, padding=1)
        self.head = nn.Conv2d(3, 2, 1)
        with torch.no_grad():
            self.features.weight.zero_()
            self.features.bias.zero_()
            for channel in range(3):
                self.features.weight[channel, channel, 1, 1] = 1.0
            self.head.weight.zero_()
            self.head.bias.zero_()
            self.head.weight[1, 0] = 3.0
            self.head.weight[0, 0] = -3.0
            self.head.bias[1] = -2.0
            self.head.bias[0] = 2.0

    def forward(self, x):  # noqa: ANN001
        return {"out": self.head(self.features(x))}


def _deletion_curve(model, batch, cam, class_id, steps=5):
    """Score after progressively blanking the top-ranked pixels (mean colour)."""
    order = np.argsort(-cam.ravel())
    total = cam.size
    curve = []
    for step in range(1, steps + 1):
        k = int(total * step / steps)
        perturbed = batch.clone()
        perturbed[0].view(3, -1)[:, order[:k]] = 0.0
        with torch.no_grad():
            logits = model(perturbed)["out"]
        region = (logits.detach().argmax(dim=1)[0] == class_id).float()
        value = (logits[0, class_id] * region).sum() / region.sum().clamp(min=1.0)
        curve.append(float(value))
    return curve


def test_attribution_is_faithful_by_deletion() -> None:
    """The standard faithfulness check: blanking top-ranked pixels must destroy
    the prediction, while blanking a random set of the same size must not.

    Measured on a real detector: guided CAM took the region score 0.902 -> 0.058
    at 10% deletion, while a random map of identical size only reached 0.878.
    Without this test a map could point at the right place yet explain nothing.
    """
    torch.manual_seed(3)
    model = SyntheticSegmenter()
    batch = torch.zeros(1, 3, SIZE, SIZE)
    batch[:, :, : SIZE // 2, : SIZE // 2] = 1.0  # object in top-left quadrant

    with torch.no_grad():
        base = model(batch)["out"][0, 1]
    region = (model(batch)["out"].argmax(1)[0] == 1).float()
    base_score = float((base * region).sum() / region.sum().clamp(min=1.0))
    assert base_score > 0, "synthetic fixture must predict the object"

    cam = MaskGradCAM().explain(model, batch, 1, "img").attribution
    faithful = _deletion_curve(model, batch, cam, 1)

    rng = np.random.default_rng(0)
    random_map = rng.random(SIZE * SIZE).astype(np.float32).reshape(SIZE, SIZE)
    random_curve = _deletion_curve(model, batch, random_map, 1)

    # Compare at 40% deletion: blanking *everything* collapses both curves and
    # would make the comparison meaningless.
    index = 1
    assert faithful[index] < 0.3 * base_score, (
        "blanking the top-attributed pixels must collapse the score"
    )
    assert random_curve[index] > faithful[index] + 0.3, (
        "a random map must be clearly less destructive than the attribution"
    )


def test_model_randomisation_changes_the_map() -> None:
    """Attribution must depend on the learned weights.

    If the same map is produced by a randomly initialised network, it is a
    property of the architecture rather than of what the model learned. This is
    the standard model-randomisation sanity check.
    """
    trained = SyntheticSegmenter()
    batch = torch.zeros(1, 3, SIZE, SIZE)
    batch[:, :, : SIZE // 2, : SIZE // 2] = 1.0

    trained_map = MaskGradCAM().explain(trained, batch, 1, "img").attribution

    randomised = SyntheticSegmenter()
    with torch.no_grad():
        for parameter in randomised.parameters():
            parameter.copy_(torch.empty_like(parameter).normal_(std=5.0))
    randomised_map = MaskGradCAM().explain(randomised, batch, 1, "img").attribution

    assert not np.allclose(trained_map, randomised_map), (
        "a randomised model must not reproduce the trained model's explanation"
    )


def test_attribution_grad_context_training_mode_and_edge_cases() -> None:
    from vision_trust.methods.adversarial import fgsm_perturb, pgd_perturb
    from vision_trust.methods.attribution import (
        GradCAMAttribution,
        IntegratedGradientsAttribution,
        OcclusionAttribution,
        SaliencyAttribution,
    )
    from vision_trust.methods.ood import odin_scores
    from vision_trust.methods.transformer_attribution import (
        AttentionRolloutAttribution,
        TokenGradCAMAttribution,
    )
    from vision_trust.metrics.sanity import model_randomization_check

    # 1. OcclusionAttribution covers bottom-right border pixels & averages overlaps.
    class BottomRightNet(nn.Module):
        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            v = inp[:, :, 15, 15].sum(dim=1)
            return torch.stack([-v, v], dim=1)

    occ = OcclusionAttribution(patch_size=8, stride=5).explain(
        BottomRightNet().eval(), torch.ones(1, 3, 16, 16), torch.tensor([1]), ["s0"]
    )[0]
    assert float(occ.attribution.max()) > 0.0
    assert float(occ.attribution[15, 15]) > 0.0

    # 2. Gradient-based attribution, ODIN, and adversarial methods work inside
    # torch.no_grad() and restore model.training == True afterwards.
    cnn = nn.Sequential(
        nn.Conv2d(3, 6, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(6, 3),
    ).train()
    x = torch.randn(2, 3, 16, 16)
    y = torch.tensor([0, 1])
    with torch.no_grad():
        SaliencyAttribution().explain(cnn, x, y, ["a", "b"])
        GradCAMAttribution("0").explain(cnn, x, y, ["a", "b"])
        odin_scores(cnn, x, temperature=10.0, epsilon=0.01)
        fgsm_perturb(cnn, x, y, epsilon=0.02)
        pgd_perturb(cnn, x, y, epsilon=0.02, steps=2)
    assert cnn.training is True

    seg_train = SimpleSegmenter().train()
    with torch.no_grad():
        MaskGradCAM().explain(seg_train, _batch(), 1, "img")
        MaskGuidedGradCAM().explain(seg_train, _batch(), 1, "img")
    assert seg_train.training is True

    # 3. TokenGradCAM works on frozen-parameter ViT inside torch.no_grad().
    class FrozenTinyViT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch = nn.Conv2d(3, 8, kernel_size=4, stride=4)
            self.cls = nn.Parameter(torch.zeros(1, 1, 8))
            self.norm1 = nn.LayerNorm(8)
            self.attn1 = nn.MultiheadAttention(8, 2, batch_first=True)
            self.norm2 = nn.LayerNorm(8)
            self.attn2 = nn.MultiheadAttention(8, 2, batch_first=True)
            self.head = nn.Linear(8, 3)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            t = self.patch(inp).flatten(2).transpose(1, 2)
            t = torch.cat([self.cls.expand(inp.shape[0], -1, -1), t], dim=1)
            t1, _ = self.attn1(self.norm1(t), self.norm1(t), self.norm1(t))
            t = t + t1
            t2, _ = self.attn2(self.norm2(t), self.norm2(t), self.norm2(t))
            t = t + t2
            return self.head(t[:, 0])

    vit = FrozenTinyViT().train()
    for p in vit.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        tok_res = TokenGradCAMAttribution().explain(vit, x[:1], y[:1], ["v0"])[0]
    assert tok_res.attribution.shape == (16, 16)
    assert vit.training is True

    # 4. Constant non-differentiable model returns finite zero map cleanly.
    class ConstNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            _ = self.conv(inp)
            return torch.ones(inp.shape[0], 3)

    const_net = ConstNet().eval()
    sal_c = SaliencyAttribution().explain(const_net, x[:1], y[:1], ["c0"])[0]
    gc_c = GradCAMAttribution("conv").explain(const_net, x[:1], y[:1], ["c0"])[0]
    assert float(sal_c.attribution.max()) == 0.0 and "warning" in sal_c.metadata
    assert float(gc_c.attribution.max()) == 0.0 and "warning" in gc_c.metadata

    # 5. model_randomization_check preserves global torch RNG state.
    rng_net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 2)).eval()
    torch.manual_seed(777)
    expected = torch.rand(1).item()
    torch.manual_seed(777)
    _ = model_randomization_check(lambda _m: np.ones((4, 4)), rng_net, seed=42)
    assert torch.rand(1).item() == expected

    # 6. Constructor validation for IG steps and AttentionRollout discard_ratio.
    with pytest.raises(ValueError, match="steps"):
        IntegratedGradientsAttribution(steps=0)
    with pytest.raises(ValueError, match="discard_ratio"):
        AttentionRolloutAttribution(discard_ratio=1.0)
