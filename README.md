# vision-trust

Standard validation metrics like accuracy, mAP, and mIoU only tell you how a computer vision model scored on clean test images. In production, models fail quietly: giving 95% confidence on wrong answers, breaking under blur or lighting changes, guessing confidently on unfamiliar inputs, or latching onto background shortcuts instead of the actual object.

**`vision-trust`** audits image classifiers, object detectors, instance segmenters, and semantic segmenters in one Python call or CLI command. It produces a single offline HTML report (`report.html`) with visual heatmaps, overlays, and failure cases, plus pass/fail CI gates to catch regressions and data drift before you ship.

## What It Checks

- **Why did it predict this? (Attribution & failure slices):** Grad-CAM, Grad-CAM++, Score-CAM, Integrated Gradients, Saliency, ViT Attention Rollout and Token-CAM, `box_grad_cam` / `d_rise` for detections, and `mask_grad_cam` / `mask_guided_grad_cam` for segmentation. Includes faithfulness scores, model-randomization sanity checks, TIDE error breakdowns, boundary-vs-interior IoU, and a visual Failure Gallery.
- **Is its confidence honest? (Calibration & abstention):** ECE, Brier score, NLL, Box/Mask D-ECE, streaming Pixel ECE, Temperature Scaling, Isotonic calibration, Conformal Prediction (`LAC` / `APS`), and selective abstention curves.
- **Does it recognize unfamiliar inputs? (OOD detection):** AUROC, AUPR, and FPR@95%TPR via MSP, Energy, Max-Logit, Feature Norm, KNN, Mahalanobis, ODIN, and pixel Entropy (segmentation).
- **Does it hold up under real-world shifts? (Robustness):** Built-in level 1–5 corruptions (`gaussian_noise`, `defocus_blur`, `brightness`, `jpeg_compression`, and more), geometric perturbations (flips, rotations, crops), and prediction stability.

## Supported Tasks & Backends

| Task | `task=` argument | Core metrics & diagnostics |
|---|---|---|
| Classification | `"classification"` | Accuracy, calibration & conformal sets, OOD, corruptions, attribution heatmaps, confusion pairs |
| Object Detection | `"detection"` | COCO mAP / AP50 / AP75, D-ECE, box OOD, TIDE error taxonomy, COCO size buckets, `box_grad_cam` / `d_rise` |
| Instance Segmentation | `"detection"` (with instance masks) | COCO Mask mAP / AP50 / AP75, Mask D-ECE, boundary-vs-interior IoU, mask overlays, `box_grad_cam` / `d_rise` |
| Semantic Segmentation | `"segmentation"` | mIoU / Dice / pixel accuracy, streaming Pixel ECE, pixel OOD, per-class & boundary IoU, `mask_grad_cam` |

Works with **PyTorch / torchvision**, **timm**, **Hugging Face `transformers`**, **Ultralytics YOLO**, **ONNX Runtime**, or any plain Python function (`fn(image)`). The base install does not require PyTorch.

## Install

```bash
# Lightweight base install (no PyTorch; works with ONNX and Python callables)
pip install "git+https://github.com/afzal-joy/vision-trust.git"

# With PyTorch + torchvision
pip install "vision-trust[torch] @ git+https://github.com/afzal-joy/vision-trust.git"

# All optional backends (torch, timm, hf, ultralytics, onnx)
pip install "vision-trust[all] @ git+https://github.com/afzal-joy/vision-trust.git"
```

Individual extras: `[torch]`, `[timm]`, `[hf]`, `[ultralytics]`, `[onnx]`, `[all]`. Run `vision-trust doctor` anytime to see your hardware and installed backends.

## Quickstart

### Python API

`vision_trust.evaluate()` detects your model type and dataset format automatically (image folder, COCO `(annotations, images)` tuple, PyTorch `Dataset` / `DataLoader`, or `(image, target)` list):

```python
import vision_trust

report = vision_trust.evaluate(
    model=my_model,
    dataset=val_dataset,
    task="classification",  # "classification" | "detection" | "segmentation" (instance masks use "detection")
    suite="quick",  # "ci_smoke" | "quick" | "standard" | "thorough"
    ood_dataset=ood_images,  # optional unseen/OOD images
    output_dir="runs",
    save_html=True,
)
print(report.summary())
```

Open `runs/<run_id>/report.html` in any browser. Everything is embedded in one offline file with six tabs, automated risk callouts, visual overlays, and a top-bar toggle for plain-English beginner guides.

### CLI

```bash
vision-trust init --out . --template classification
vision-trust evaluate --config trust.yaml
vision-trust report --run runs/<run_id> --html runs/<run_id>/report.html
```

## Compare Runs, Monitor Drift & Gate CI

Save a known-good run as your baseline, check for confidence, prediction, or embedding drift without waiting for labels, generate a Markdown pull request summary with paired statistical tests, and fail CI (`exit 2`) if quality or calibration regresses:

```bash
vision-trust baseline set runs/<baseline_id> --name prod
vision-trust drift --baseline prod --run runs/<candidate_id> --out drift.json
vision-trust compare prod runs/<candidate_id> --markdown pr_diff.md --drift drift.json
vision-trust gate --run runs/<candidate_id> --policy gate.yaml --baseline prod --drift drift.json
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

You can also use the included GitHub Action ([`.github/actions/vision-trust-action`](.github/actions/vision-trust-action/action.yml)):

```yaml
- uses: ./.github/actions/vision-trust-action
  with:
    config: configs/trust.yaml
    policy: configs/gate.yaml
    baseline: prod
```

## Good to Know

- **Confidence ranges and small-sample warnings:** Every headline score includes a 95% confidence range and an `UNDERPOWERED` badge when fewer than `30` images are evaluated, so small tests are never mistaken for final proof.
- **Verified against standard libraries:** Built-in metrics are cross-checked against `scikit-learn`, `scipy`, `torchmetrics`, `pycocotools`, and `captum`, and heatmaps run automatic sanity checks to confirm they actually depend on the trained model.
- **Built-in blur and noise tests (levels 1–5):** Stress tests need zero extra packages and stay consistent across your own `vision-trust` runs, though their filter formulas differ slightly from external `imagecorruptions` benchmark tables. Compare your models against each other inside `vision-trust`.
- **Speed vs. sharpness defaults:** Heatmap defaults are tuned to finish quickly on a standard CPU (such as `32` steps for Integrated Gradients and `64px` patches for Box Occlusion). Pass more steps or smaller patches whenever you want finer detail.

## Documentation

- Guides: [Quickstart](docs/quickstart.md) · [Adapters](docs/adapter_guide.md) · [Object Detection](docs/detection_guide.md) · [Segmentation](docs/segmentation_guide.md) · [Concepts](docs/concepts.md)
- Reference: [Methods](docs/methods.md) · [Statistical Notes](docs/statistics.md) · [CLI Reference](docs/cli_reference.md) · [Config Reference](docs/config_reference.md) · [Changelog](CHANGELOG.md)

## Development

```bash
pip install -e ".[dev,torch]"
pytest -q && ruff check src tests examples && mypy src/vision_trust
```

## License

[MIT](LICENSE)
