# Changelog

All notable changes to `vision-trust` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-27

### Added
- **Side-by-side Failure + Heatmap cards in `report.html`:** Failure Gallery cards automatically pair each worst mistake with its matching attribution heatmap (`What failed` | `Why`) across classification, object detection, and semantic segmentation. Detection and segmentation runners also prioritize the worst-failing images when generating attribution overlays.
- **Empty-target false-positive slice:** `compute_detection_slices` and `compute_segmentation_slices` now report `empty_targets` (false-positive rate, spurious box counts, and false foreground area on background-only images with zero real objects/masks), rendered in `report.html` alongside an automated Overview risk callout.
- **Zero-setup Colab notebook & popular-model examples:** Added `examples/quickstart_colab.ipynb` (1-click Colab demo) and runnable scripts for `timm`, `torchvision` COCO detection/instance segmentation, Ultralytics YOLO, Hugging Face segmentation, and torch-free ONNX Runtime.

### Fixed
- **Depthwise segmentation Grad-CAM layer selection:** `MaskGradCAM` now selects fused post-depthwise `1×1` semantic feature layers (such as `classifier.cbr.0` on `LRASPP` and `decode_head.linear_fuse` on `SegFormer`) instead of internal depthwise convolutions or `1×1` global-pooled scale gates.
- **Jupyter/Colab Matplotlib backend isolation:** `vision_trust.reporting.plots` now uses `Figure` + `FigureCanvasAgg` directly without calling global `matplotlib.use("Agg")`, preserving inline `plt.show()` rendering in notebooks.
- **PyPI README visuals:** Updated `README.md` screenshots to absolute raw GitHub URLs so images render cleanly on PyPI as well as GitHub.

## [1.0.0] - 2026-12-16

### Added

#### Core Evaluation
- Unified 4-pillar trust evaluation across **Classification**, **Object Detection**, **Instance Segmentation**, and **Semantic Segmentation** via `vision_trust.evaluate()`, `TrustEvaluator`, and the `vision-trust` CLI (`init`, `evaluate`, `report`, `compare`, `gate`, `protocol`, `components`, `doctor`).
- Frequentist uncertainty estimates on headline metrics (`estimates` with sample count `n`, 95% Wilson score / seeded percentile-bootstrap intervals, and `n < 30` underpowered warnings).
- Report schema migration helper (`vision_trust.storage.migration.migrate_report`) supporting `v1 -> v2` loading across `load_report`, `load_baseline`, and CLI commands.

#### Calibration & OOD
- Classification calibration (`ece`, `adaptive_ece`, `classwise_ece`, Brier score, NLL, temperature scaling, isotonic calibration), Detection/Instance ECE (`d_ece`, `mask_d_ece`), and streaming Pixel ECE for semantic segmentation.
- Conformal prediction (`lac`, `aps`) and selective prediction / abstention curves across tasks.
- Out-of-distribution (OOD) scoring and AUROC/AUPR/FPR@95%TPR evaluation (`msp`, `energy`, `max_logit`, `entropy`, `feature_norm`, `knn`, `mahalanobis`, `odin`, box/pixel OOD).

#### Robustness & Slices
- Severity 1–5 image corruptions (`gaussian_noise`, `shot_noise`, `defocus_blur`, `brightness`, `contrast`, `fog`, `jpeg`) and geometric perturbations (`flip`, `rotation`, `scale`, `translate`, `crop`, `perspective`) with stability/flip tracking.
- Slice and failure analysis: per-class breakdowns, confusion pairs, COCO object size buckets, TIDE error taxonomy, and boundary-vs-interior segmentation IoU.

#### Explainability
- Attribution methods across CNNs, ViTs, detectors, and segmenters (`saliency`, `integrated_gradients`, `grad_cam`, `grad_cam_pp`, `guided_backprop`, `score_cam`, `occlusion`, `token_grad_cam`, `attention_rollout`, `box_grad_cam`, `box_occlusion`, `d_rise`, `mask_grad_cam`, `mask_guided_grad_cam`, `mask_occlusion`).
- Quantitative deletion, insertion, pointing, and energy faithfulness metrics plus model-randomization sanity checks.

#### Backends & Plugins
- Zero-PyTorch base package (`numpy`, `pillow`, `pydantic`, `pyyaml`, `rich`, `matplotlib`) with optional backend extras (`[torch]`, `[timm]`, `[hf]`, `[ultralytics]`, `[onnx]`).
- Turnkey adapters for `torchvision`, `timm`, Hugging Face `transformers`, Ultralytics YOLO, `onnxruntime`, and Python callables, plus entry-point plugin discovery.

#### Drift & CI Reporting
- Pure-NumPy distribution drift engine (`metrics/drift.py`: KS, 1D Wasserstein-1, PSI, JS2, TV, Fréchet, RBF-MMD, and per-slice drift) and local baseline pointer registry (`vision-trust baseline set/show`).
- Paired statistical regression gates (`mcnemar_test`, `paired_bootstrap_test`, `fail_on_significant_regression`) and drift threshold gates in `vision-trust gate`.
- Self-contained offline HTML Evidence Pack (`report.html`), PR Markdown Trust Diff (`compare --markdown`), and reusable GitHub Action (`.github/actions/vision-trust-action`).
