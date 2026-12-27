# Methods reference

Every method available in `vision-trust` with its definition, reference, and cost.
`vision-trust components list` prints all registered adapters, attribution,
calibration, and feature-based OOD components from the live registry (lightweight
logit/probability OOD scorers such as `msp`, `energy`, `max_logit`, `entropy`,
`feature_norm`, and `odin` are built directly into the evaluators and
`vision_trust.metrics.ood` / `vision_trust.methods.ood`).

Cost is a coarse planning class — `cheap` (one forward/backward), `moderate`
(a few passes), `expensive` (many passes / quadratic in image area). It is not a
runtime promise; measure on your own hardware.

Filter by budget:

```bash
vision-trust components list --kind attribution --budget cheap
```

Set a suite budget in config:

```yaml
runtime:
  budget: moderate    # excludes expensive methods from every family
```

---

## Attribution

| Method | Cost | Definition | Reference |
|---|:--:|---|---|
| `saliency` | cheap | Absolute input gradient, max over channels | Simonyan et al., *Deep Inside Convolutional Networks* (2014) |
| `guided_backprop` | cheap | Backprop that keeps only positive gradients into positive activations | Springenberg et al., *Striving for Simplicity* (2015) |
| `grad_cam` | cheap | Gradient-weighted channel sum, ReLU'd and normalised | Selvaraju et al., *Grad-CAM* (2017) |
| `grad_cam_pp` | moderate | Pixel-wise weights from higher-order gradients | Chattopadhyay et al., *Grad-CAM++* (2018) |
| `integrated_gradients` | moderate | Path integral of gradients from a baseline, times input delta (`16` steps in evaluator runner; `32` standalone default) | Sundararajan et al., *Axiomatic Attribution* (2017) |
| `occlusion` | expensive | Sliding grey patch; score drop where the patch sits | Zeiler & Fergus, *Visualizing and Understanding CNNs* (2014) |
| `batched_occlusion` | moderate | Batched sliding-patch occlusion sensitivity for CNNs and ViTs | Zeiler & Fergus (2014) |
| `score_cam` | expensive | Each activation channel masks the input; resulting score is its weight; no gradients | Wang et al., *Score-CAM* (2020) |
| `token_grad_cam` | cheap | Gradient × activation CAM over Vision Transformer / Swin spatial token grids | ViT/Swin token-grid Grad-CAM |
| `attention_rollout` | cheap | Multi-layer attention flow rolled out from input patches to the CLS token | Abnar & Zuidema, *Quantifying Attention Flow in Transformers* (ACL 2020) |

### Behaviour notes that matter

- **`occlusion` can legitimately return an all-zero map.** It measures *drops* in
  target probability; if no patch occlusion lowers the score (common with an
  untrained or very confident model), there is nothing to highlight. It is not a
  bug, and the metric is non-negative by construction.
- **`grad_cam`, `grad_cam_pp`, `score_cam` require `model.target_layer`.** Without
  it the report marks the method `skipped` with a reason instead of guessing.
- **`score_cam` and `occlusion` are excluded by `budget: cheap`.** They run many
  forward passes per image.

### Region attribution (detection & segmentation)

Classification attribution answers "which pixels support class c". Detection and
segmentation need a different question answered, so they have their own methods
and their own contract.

| Method | Task | Cost | Definition |
|---|---|:--:|---|
| `box_grad_cam` | detection | moderate | Spatial HiResCAM / Grad-CAM of one detection's score (detection default) |
| `box_occlusion` | detection | expensive | Patch occlusion (`32px` default patch) of one detection's score; model-agnostic |
| `d_rise` | detection | expensive | Randomized input masking (`D-RISE`) for any black-box `DetectorAdapter` (Petsiuk et al., CVPR 2021) |
| `mask_guided_grad_cam` | segmentation | moderate | Seg-Grad-CAM multiplied by guided backprop over the mean class logit inside the predicted region |
| `mask_grad_cam` | segmentation | moderate | Spatial Grad-CAM of the mean class logit inside the predicted region |
| `mask_occlusion` | segmentation | expensive | Patch occlusion (`32px` default patch) of the mean class probability inside the predicted region |

**What "region" means.** For detection the region is a box index in the model's
output — you explain the third detection, not "class 3". For segmentation it is a
class id; the scripted runners explain the foreground class covering the most
pixels in the predicted mask.

**Occlusion is the general case.** Grad-CAM needs a conv feature layer and a
non-vanishing gradient. Occlusion needs neither, so it works on any black-box
detector. When Grad-CAM finds no conv layer it raises rather than silently
returning nothing.

**Two honest failure modes, both reported in `metadata`:**
- *Grad-degenerate score.* If the differentiated score has zero gradient (a
  softmax whose components sum to a constant is the classic case), Grad-CAM
  returns an all-zero map. The record says `grad-degenerate` so you do not mistake
  an empty map for an explanation.
- *No occlusion signal.* Occluding a patch can never raise a score in this
  formulation, so a box nothing in the patch grid reaches gives an all-zero map.
  That is reported, not rescaled into false signal.

**Localisation, measured rather than assumed.** Real Penn-Fudan photos, scored by
precision of the top-10% hottest pixels against ground-truth person masks. A random
map scores ~0.08, so anything well above that is genuine signal.

| Method | precision@10% | recall@10% | note |
|---|---|---|---|
| random noise (control) | 0.080 | 0.100 | chance |
| `mask_grad_cam` | 0.439 | 0.503 | coarse: comes from a 28x28 feature map |
| `mask_guided_grad_cam` (default) | **0.582** | — | CAM x guided backprop, smoothed r=2 |
| `box_grad_cam` (default) | 0.69–0.93 in-box | — | spatial HiResCAM over FPN/backbone features |
| `box_occlusion` (`32px` default) | 0.62 in-box | — | black-box occlusion fallback |
| model's own probability map | 0.734 | 0.918 | reference upper bound |

Two things worth knowing before you read these maps:

1. **They are region explanations, not segmentations.** Even a good map (0.58) is
   well below the model's own probability map (0.73), because attribution answers
   "which pixels drive this score" while the probability map *is* the output. Use
   attribution to see what the model leaned on, never as a mask.
2. **The overlays draw the predicted region in cyan** so you can judge alignment
   yourself instead of trusting the colour.

**Correctness, checked three ways rather than asserted:**

1. **Controlled construction.** A synthetic segmenter whose answer is known
   exactly receives 100% of heat inside the true region, peak at its corner. If
   the implementation were wrong, this could not pass.
2. **Faithfulness by deletion (the standard check).** On real photos, blanking the
   top 10% of pixels by attribution dropped the region score 0.902 -> 0.058; a
   random map of identical size only reached 0.878. The top-ranked pixels are
   causally responsible for the prediction, not merely near it.
3. **Model randomisation.** Re-initialising the weights produces a different map,
   so the explanation reflects what the model learned rather than the
   architecture.

All three are enforced as tests — a map that stops being faithful fails CI rather
than merely looking wrong.

**Three bugs found while getting here, all caught by measurement rather than
inspection:**
- The mask score summed the class logit over every pixel. Most of a frame is
  background, so occluding pavement reduced the score more than occluding the
  person, and the heat pointed at the ground. The score is now the **mean logit
  inside the region the model predicted**.
- `MaskGuidedGradCAM` leaked its forward hook, crashing every later forward pass
  (even plain `no_grad` inference). Now removed in a `finally` block, with a
  regression test.
- Occlusion fill was interpreted in input space where `0.0` is the mean colour on
  normalised inputs, not black. The value used is now recorded in metadata.

### Sanity check

Attribution runs include a **model-randomisation negative control** in
`sections.attribution_sanity`: attributions are recomputed after re-initialising
the weights, and Spearman correlation between the two is reported. High
correlation means the method may not depend on the learned weights. See
[statistics.md](statistics.md).

---

## Calibration

| Method | Cost | Definition | Reference |
|---|:--:|---|---|
| `temperature_scaling` | cheap | Single temperature fitted by NLL on a held-out split | Guo et al., *On Calibration of Modern Neural Networks* (2017) |
| `isotonic` | cheap | Monotone piecewise-constant map from confidence to accuracy | Zadrozny & Elkan, *Transforming Classifier Scores* (2002) |
| `conformal` | cheap | Distribution-free split conformal prediction sets (`lac` and `aps`) with finite-sample coverage | Angelopoulos & Bates (2021); Romano et al. (2020) |

### Metrics

| Metric | Definition | Reference |
|---|---|---|
| `ece` | Weighted gap between confidence and accuracy over equal-width bins | Naeini et al. (2015) |
| `adaptive_ece` / `ace` | Same gap over **equal-mass** bins; robust to empty bins at small n | Nixon et al., *Measuring Calibration in Deep Learning* (2019) |
| `classwise_ece` | One-vs-rest ECE per class | Kull et al., *Beyond Temperature Scaling* (2019) |
| `mce` | Worst single-bin gap | — |
| `brier` | Mean squared error between probability vector and one-hot target | Brier (1950) |
| `nll` | Negative log-likelihood of the true class | — |

### Behaviour notes

- **`isotonic` never changes the predicted class.** The calibrated confidence
  replaces the top-class probability and the remainder is redistributed; the top
  class is kept above the runner-up, and rows are renormalised. Calibration should
  not silently flip decisions.
- **Equal-width ECE and adaptive ECE give different numbers** on the same data.
  That is expected — they answer slightly different questions. Prefer adaptive ECE
  when your evaluation set is small (under ~1000 samples), where equal-width bins
  go empty.

---

## OOD detection

All OOD scores are returned as **ID-likeness**: higher means "more in-distribution".
AUROC, AUPR, and FPR@95TPR are computed on the negated score.

| Method | Cost | Definition | Reference |
|---|:--:|---|---|
| `msp` | cheap | Maximum softmax probability | Hendrycks & Gimpel (2017) |
| `energy` | cheap | Negative log-sum-exp of logits (returned negated) | Liu et al., *Energy-based OOD Detection* (2020) |
| `max_logit` | cheap | Largest raw logit, no softmax squashing | Hendrycks & Gimpel (2017) |
| `entropy` | cheap | Negated predictive Shannon entropy (pixel-level for segmentation OOD) | Standard uncertainty baseline |
| `mahalanobis` | moderate | Distance to class-conditional Gaussians fitted on ID features | Lee et al. (2018) |
| `knn` | cheap | Negative mean distance to the k nearest ID feature vectors | Sun et al., *Deep Nearest Neighbors* (2022) |
| `odin` | moderate | Input-gradient perturbation + temperature-scaled max softmax | Liang et al. (2018) |
| `feature_norm` | cheap | Positive feature L2 norm (higher = more ID-like) | Lee et al. (2018) baselines |

### Behaviour notes

- **`mahalanobis`, `knn`, and `feature_norm` need embeddings** (an `embedding_hook`
  on the adapter). Without them the report records a `skipped` entry with the
  reason, never a fabricated score.
- **`odin` requires a differentiable PyTorch model** (input-gradient perturbation)
  rather than `embedding_hook`; when only logits are available, `odin_preprocess()`
  provides the temperature-scaled fallback.
- **`knn` needs a feature bank fitted on ID data** and is non-parametric, so it
  makes no Gaussian assumption. It is cheap at query time but stores the bank.

---

## Robustness

### Corruptions (`methods/robustness.py`)

`gaussian_noise`, `shot_noise`, `impulse_noise`, `defocus_blur`, `motion_blur`,
`brightness`, `contrast`, `jpeg_compression`, each at severity 1–5.

> **Caveat:** the severity mapping follows the common convention but is **not
> bit-identical** to the `imagecorruptions` benchmark package. Numbers are
> comparable within this library, not to published corruption tables.

### Geometric perturbations (`methods/geometric.py`)

A deliberately separate family from corruptions — these model viewpoint and
framing, not sensor damage.

`rotation`, `scale`, `translate`, `crop`, `flip`, severity 1–5 (flip is binary).

### Adversarial (opt-in, defensive only, `methods/adversarial.py`)

| Method | Definition | Reference |
|---|---|---|
| `fgsm` | Single-step sign-gradient perturbation, clipped to `epsilon` | Goodfellow et al. (2015) |
| `pgd` | Iterative projected gradient descent, L-inf ball `epsilon` | Madry et al. (2018) |

**These are off by default everywhere and are not exposed in the CLI.** They exist
so you can *measure* brittleness. `adversarial_accuracy()` returns clean vs
adversarial accuracy and the drop; the module exports `DEFENSIVE_NOTICE` stating
this in every report that uses it.

Verified in tests: the perturbation never exceeds `epsilon` (L-inf), and outputs
stay in the valid input range.

---

## Adding a method

1. Implement it with a `name` and `cost` class attribute and a docstring defining
   the math.
2. Add a citation here and in `builtins.py`.
3. Add a unit test **and** a parity test where a reference definition exists.
4. Register it in `builtins.py`.

A method without a test is not merged, because method
sprawl is the main long-term maintenance risk.
