# vision-trust

[![PyPI](https://img.shields.io/pypi/v/vision-trust.svg)](https://pypi.org/project/vision-trust/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/afzal-joy/vision-trust/blob/main/examples/quickstart_colab.ipynb)
[![CI](https://github.com/afzal-joy/vision-trust/actions/workflows/ci.yml/badge.svg)](https://github.com/afzal-joy/vision-trust/actions/workflows/ci.yml)

Standard validation metrics like accuracy, mAP, and mIoU only tell you how a computer vision model scored on clean test images. In production, models fail quietly: giving 95% confidence on wrong answers, missing small objects or empty masks, breaking under blur or lighting changes, guessing confidently on unfamiliar inputs, or latching onto background shortcuts instead of the actual object.

**`vision-trust`** audits image classifiers, object detectors, instance segmenters, and semantic segmenters in one Python call or CLI command. It produces a single offline HTML report (`report.html`) that flags **what failed first** and then helps you inspect **why** with visual heatmaps, overlays, and failure cases, plus pass/fail CI gates to catch regressions and data drift before you ship.

![Example offline report overview showing risk alerts and summary metrics](https://raw.githubusercontent.com/afzal-joy/vision-trust/main/docs/assets/report_overview.png)

## Quickstart

`vision_trust.evaluate()` detects your model and dataset format automatically — image folders, COCO `(annotations.json, images/)` tuples, PyTorch `Dataset` / `DataLoader`, or `(image, target)` lists:

```python
import vision_trust

report = vision_trust.evaluate(
    model=my_model,
    dataset=val_dataset,
    task="classification",  # "classification" | "detection" | "segmentation" (instance masks use "detection")
    suite="quick",          # "ci_smoke" | "quick" | "standard" | "thorough"
    ood_dataset=ood_images, # optional unseen/OOD images
    output_dir="runs",
    save_html=True,
)
print(report.summary())
```

### What you get back

A real ResNet-20 run on CIFAR-10 looks fine on clean accuracy (`0.90`), until `report.summary()` shows the blur/noise drop and overconfident errors:

```python
{
    "n_samples": 100,
    "accuracy": 0.90,
    "ece": 0.087,                      # confidence is ~8.7% off from true accuracy
    "high_confidence_error_rate": 0.06,# wrong answers predicted at >= 80% confidence
    "worst_class_accuracy": 0.80,
    "mean_corruption_accuracy": 0.634, # accuracy drops under noise & lighting shifts
    "conformal_coverage": 0.90,
    "conformal_avg_set_size": 1.02,
}
```

And a real Faster R-CNN run on street pedestrian images flags background false positives (`bkg`) and miscalibrated box scores even when `mAP@50` is `0.99`:

```python
{
    "n_samples": 20,
    "map": 0.824,
    "map50": 0.992,
    "mean_corruption_map": 0.790,
    "d_ece": 0.224,                    # box scores are strongly overconfident
    "abstention_precision": 0.696,
    "tide_dominant_error": "bkg",      # most errors are confident boxes on empty background
}
```

Open `runs/<run_id>/report.html` in any browser to browse the full interactive report (Overview → Slices & Failures → Calibration & OOD → Robustness → Explainability → Provenance, with an optional plain-English guide toggle in the top bar).

### CLI

```bash
vision-trust init --out . --template classification
vision-trust evaluate --config trust.yaml
vision-trust report --run runs/<run_id> --html runs/<run_id>/report.html
```

## What It Checks (Failures First, Then Why)

Reports walk through model debugging in the order you actually triage a model:

1. **What failed & where edge cases hide:** Automatic risk alerts, a visual Failure Gallery pairing worst mistakes side-by-side with their attribution heatmaps, per-class breakdowns, custom metadata slices, COCO small/medium/large object buckets, TIDE error taxonomy (`loc`, `cls`, `bkg`, `miss`, `dupe`), empty-target false-positive checks (background-only images with zero objects/masks), and boundary-vs-interior IoU for segmentation.
2. **Is its confidence honest? (Calibration & abstention):** ECE, Brier score, NLL, Box/Mask D-ECE, streaming Pixel ECE, Temperature Scaling, Isotonic calibration, Conformal Prediction (`LAC` / `APS`), and selective abstention curves.
3. **Does it hold up under blur, noise, and shifts? (Robustness):** Built-in level 1–5 corruptions (`defocus_blur`, `motion_blur`, `gaussian_noise`, `impulse_noise`, `shot_noise`, `brightness`, `contrast`, `jpeg_compression`), synchronized geometric perturbations (flips, rotations, scale, crops with matching masks/boxes), and prediction stability.

   ![Built-in level 1 to 5 image stress tests](https://raw.githubusercontent.com/afzal-joy/vision-trust/main/docs/assets/corruptions_grid.png)

4. **Does it recognize unfamiliar inputs? (OOD detection):** AUROC, AUPR, and FPR@95%TPR via MSP, Energy, Max-Logit, Feature Norm, KNN, Mahalanobis, ODIN, and pixel Entropy (segmentation).
5. **Why did it predict that? (Attribution):** Grad-CAM, Grad-CAM++, Score-CAM, Integrated Gradients, Saliency, ViT Attention Rollout and Token-CAM, `box_grad_cam` / `d_rise` for individual detections, and `mask_grad_cam` / `mask_guided_grad_cam` for segmentation — paired with deletion/insertion faithfulness scores and model-randomization sanity checks.

   ![Counterfactual BoxGradCAM and MaskGradCAM region heatmaps](https://raw.githubusercontent.com/afzal-joy/vision-trust/main/docs/assets/counterfactual_attribution.png)

## Supported Tasks & Backends

![Real predictions across classification, object detection, instance segmentation, and semantic segmentation](https://raw.githubusercontent.com/afzal-joy/vision-trust/main/docs/assets/tasks_overview.png)

| Task | `task=` argument | Core metrics & diagnostics |
|---|---|---|
| Classification | `"classification"` | Accuracy, calibration & conformal sets, OOD, corruptions, attribution heatmaps, confusion pairs |
| Object Detection | `"detection"` | COCO mAP / AP50 / AP75, D-ECE, box OOD, TIDE error taxonomy, COCO size buckets, `box_grad_cam` / `d_rise` |
| Instance Segmentation | `"detection"` (with instance masks) | COCO Mask mAP / AP50 / AP75, Mask D-ECE, boundary-vs-interior IoU, mask overlays, `box_grad_cam` / `d_rise` |
| Semantic Segmentation | `"segmentation"` | mIoU / Dice / pixel accuracy, streaming Pixel ECE, pixel OOD, per-class & boundary IoU, `mask_grad_cam` |

Works with **PyTorch / torchvision**, **timm**, **Hugging Face `transformers`**, **Ultralytics YOLO**, **ONNX Runtime**, or any plain Python function (`fn(image)`). The base install does not pull in PyTorch.

## Examples (Popular Models & Datasets)

Ready-to-run scripts under [`examples/`](https://github.com/afzal-joy/vision-trust/tree/main/examples):

| Example | Model / Framework | Dataset Format | Task |
|---|---|---|---|
| [`quickstart_colab.ipynb`](https://github.com/afzal-joy/vision-trust/blob/main/examples/quickstart_colab.ipynb) | Pretrained CIFAR-10 ResNet-20 (zero-setup Colab) | Auto-downloaded CIFAR-10 | Classification |
| [`timm_cifar10.py`](https://github.com/afzal-joy/vision-trust/blob/main/examples/timm_cifar10.py) | `timm` (`resnet18`, `convnext_tiny`, etc.) | CIFAR-10 / ImageNet folder | Classification |
| [`torchvision_coco_detection.py`](https://github.com/afzal-joy/vision-trust/blob/main/examples/torchvision_coco_detection.py) | `torchvision` Faster R-CNN & Mask R-CNN | COCO `(annotations.json, images/)` | Detection & Instance Seg |
| [`ultralytics_yolo_coco.py`](https://github.com/afzal-joy/vision-trust/blob/main/examples/ultralytics_yolo_coco.py) | Ultralytics YOLOv8 / YOLO11 (`.pt`) | COCO `(annotations.json, images/)` | Detection & Instance Seg |
| [`huggingface_segmentation.py`](https://github.com/afzal-joy/vision-trust/blob/main/examples/huggingface_segmentation.py) | Hugging Face `transformers` (SegFormer / DeepLabV3) | Pascal VOC / `images/` + `masks/` | Semantic Segmentation |
| [`onnx_classification.py`](https://github.com/afzal-joy/vision-trust/blob/main/examples/onnx_classification.py) | ONNX Runtime (no PyTorch required) | Image folder | Classification |
| [`classification_quickstart.py`](https://github.com/afzal-joy/vision-trust/blob/main/examples/classification_quickstart.py) | Minimal `torchvision` ResNet-18 | 2-class image folder | Classification |

## Install

```bash
# Lightweight base install (no PyTorch; works with ONNX and Python callables)
pip install vision-trust

# With PyTorch + torchvision
pip install "vision-trust[torch]"

# All optional backends (torch, timm, hf, ultralytics, onnx)
pip install "vision-trust[all]"
```

Individual extras: `[torch]`, `[timm]`, `[hf]`, `[ultralytics]`, `[onnx]`, `[all]`. For the latest commit from GitHub: `pip install "git+https://github.com/afzal-joy/vision-trust.git"`. Run `vision-trust doctor` anytime to inspect your hardware and installed backends.

## Compare Runs, Monitor Drift & Gate CI

Save a known-good run as your baseline, check for confidence/prediction/embedding drift without labels, print a diff table (or Markdown PR comment), and fail CI (`exit 2`) if accuracy, calibration, or drift regresses:

```bash
vision-trust baseline set runs/<baseline_id> --name prod
vision-trust drift --baseline prod --run runs/<candidate_id> --out drift.json
vision-trust compare prod runs/<candidate_id> --markdown pr_diff.md --drift drift.json
vision-trust gate --run runs/<candidate_id> --policy gate.yaml --baseline prod --drift drift.json
```

Example `vision-trust compare` output (clean baseline vs. noisy candidate run):

```text
metric                              baseline     current       delta  verdict
accuracy                              1.0000      0.5000     -0.5000  worse
ece                                   0.0173      0.4050      0.3878  worse
brier                                 0.0027      0.7482      0.7455  worse
nll                                   0.0180      2.4599      2.4419  worse
mean_corruption_accuracy              0.3250      0.2083     -0.1167  worse
abstention_selective_risk             0.0000      0.5000      0.5000  worse
```

Example `gate.yaml`:

```yaml
gates:
  min_accuracy: 0.75
  max_ece: 0.05
  fail_on_significant_regression: true
  max_confidence_psi: 0.20
  required_sections: [calibration, robustness]
```

And the JSON failure payload returned when a CI gate trips (`exit 2`):

```json
{
  "passed": false,
  "failures": [
    {
      "name": "fail_on_significant_regression",
      "message": "significant regression on: accuracy (-0.5000, p=0.0005), ece (+0.3878), brier (+0.7455, p=0.0000)"
    },
    {
      "name": "max_ece",
      "message": "max_ece: actual=0.4050 expected <= 0.05"
    }
  ]
}
```

A reusable GitHub Action is included at [`.github/actions/vision-trust-action`](https://github.com/afzal-joy/vision-trust/blob/main/.github/actions/vision-trust-action/action.yml):

```yaml
- uses: ./.github/actions/vision-trust-action
  with:
    config: configs/trust.yaml
    policy: configs/gate.yaml
    baseline: prod
```

## Good to Know

- **Confidence ranges and small-sample warnings:** Every headline score includes a 95% confidence range and an `UNDERPOWERED` badge when fewer than `30` images are evaluated, so small smoke tests are never mistaken for final proof.
- **Verified against standard libraries:** Built-in metrics are cross-checked against `scikit-learn`, `scipy`, `torchmetrics`, `pycocotools`, and `captum`, and heatmaps run automatic sanity checks to confirm they actually depend on the trained model.
- **Built-in blur and noise tests (levels 1–5):** Stress tests need zero extra packages and stay consistent across your own `vision-trust` runs, though their filter formulas differ slightly from external `imagecorruptions` benchmark tables. Compare your models against each other inside `vision-trust`.
- **Speed vs. sharpness defaults:** Heatmap defaults are tuned to finish quickly on a standard CPU (such as `16` steps for Integrated Gradients in the evaluator runner — `32` standalone — and `32px` patches for Box/Mask Occlusion). Pass more steps or smaller patches whenever you want finer detail.

## Documentation

- Guides: [Quickstart](https://github.com/afzal-joy/vision-trust/blob/main/docs/quickstart.md) · [Adapters](https://github.com/afzal-joy/vision-trust/blob/main/docs/adapter_guide.md) · [Object Detection](https://github.com/afzal-joy/vision-trust/blob/main/docs/detection_guide.md) · [Segmentation](https://github.com/afzal-joy/vision-trust/blob/main/docs/segmentation_guide.md) · [Concepts](https://github.com/afzal-joy/vision-trust/blob/main/docs/concepts.md)
- Reference: [Methods](https://github.com/afzal-joy/vision-trust/blob/main/docs/methods.md) · [Statistical Notes](https://github.com/afzal-joy/vision-trust/blob/main/docs/statistics.md) · [CLI Reference](https://github.com/afzal-joy/vision-trust/blob/main/docs/cli_reference.md) · [Config Reference](https://github.com/afzal-joy/vision-trust/blob/main/docs/config_reference.md) · [Changelog](https://github.com/afzal-joy/vision-trust/blob/main/CHANGELOG.md)

## Development

```bash
pip install -e ".[dev,torch]"
pytest -q && ruff check src tests examples && mypy src/vision_trust
```
