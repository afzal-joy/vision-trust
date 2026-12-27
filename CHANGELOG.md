# Changelog

All notable changes to `vision-trust` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.1] - 2026-12-27

### Fixed
- **Exact reference parity across calibration, detection, and instance segmentation:**
  - `compute_classwise_ece` now bins per-class probabilities `p_c` directly over `[0, 1]` following Kull et al. (2019) instead of folding `p_c` and `1 - p_c` through top-label confidence.
  - `IsotonicCalibrator.fit` preserves both left and right endpoints of merged Pool-Adjacent-Violators plateaus so `np.interp` matches `scikit-learn`'s `IsotonicRegression` exactly.
  - `compute_detection_metrics` and `compute_instance_segmentation_metrics` filter unmatched same-class ground truths before `argmax` IoU matching, matching `pycocotools` exactly on crowded overlapping scenes.
  - `_validate_probs_targets` and `StreamingPixelCalibrationAccumulator` clip inputs within the `1e-6` boundary tolerance into `[0, 1]`, eliminating `NaN` log-loss and dropped high-confidence bins.
- **Robustness, conformal, uncertainty & OOD edge cases:**
  - Non-randomized APS in `SplitConformalClassifier` now preserves finite-sample coverage when `qhat == 1.0` and true classes carry zero probability.
  - `DetectionScoreCalibrator.fit` uses damped 2×2 Newton-Raphson with backtracking line search so Platt scaling converges reliably even on extreme box scores (`0.99999` / `0.00001`).
  - `compute_segmentation_abstention` now reports `selective_risk = 0.0` at zero coverage (consistent with classification `threshold_abstention`), and `compute_segmentation_metrics` preserves `n_images` on all-ignore masks.
  - `wilson_interval`, `minimum_detectable_difference`, and `samples_needed` use exact `math.erf` and `_inverse_normal(power)` (eliminating 4-decimal z-table drift and silent `power <= 0.5` substitution).
  - Added strict `NaN`/`Inf`/empty/`n_bins <= 0` validation across secondary helpers and restored `torch.enable_grad()`, `model.training`, and `torch` RNG state cleanly across gradient-based OOD, attribution, adversarial, and sanity methods.
- **Attribution accuracy & frozen-model support:**
  - `MaskGuidedGradCAM` now excludes `1×1` global-pooling gates (`scale`/`se`) and delegates CAM extraction to `_cam_from_hooks()` with multi-layer fallback and zero-gradient checks (fixing LRASPP foreground localization).
  - `GradCAMPlusPlusAttribution` matches Chattopadhyay et al. (2018) Eq. (19) exactly, `OcclusionAttribution` / region `_occlusion_map` cover trailing right/bottom edges and normalize by overlap count, and `TokenGradCAMAttribution` works on frozen-parameter ViTs.
- **HTML report, plots & examples:**
  - Fixed Detection and Instance Segmentation *Selective Prediction Trade-Off Curve* in `report.html` to compute false-discovery risk (`1 - precision`) instead of printing `0.0000`.
  - Fixed `save_per_class_bar` right-spine label overflow, `save_corruption_plot` legend overlap, `save_score_histogram` bin alignment, `save_reliability_diagram` sparse-bin legend/footnote layout, KPI hint mid-parenthetical truncation, instance overlay palette contrast, and added plain-English glossary entries for 13 secondary metrics.
  - Fixed COCO-80 vs. COCO-91 class-ID remapping in `examples/ultralytics_yolo_coco.py`, aligned `examples/quickstart_colab.ipynb` to `suite="standard"`, converted all `README.md` links to absolute GitHub URLs for PyPI, anchored `.gitignore` run paths, and made the GitHub Action PR comment idempotent.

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
- Unified 4-pillar trust evaluation across **Classification**, **Object Detection**, **Instance Segmentation**, and **Semantic Segmentation** via `vision_trust.evaluate()`, `TrustEvaluator`, and the `vision-trust` CLI (`init`, `evaluate`, `report`, `compare`, `gate`, `baseline`, `drift`, `protocol`, `components`, `doctor`).
- Frequentist uncertainty estimates on headline metrics (`estimates` with sample count `n`, 95% Wilson score / seeded percentile-bootstrap intervals, and `n < 30` underpowered warnings).
- Report schema migration helper (`vision_trust.storage.migration.migrate_report`) supporting `v1 -> v2` loading across `load_report`, `load_baseline`, and CLI commands.

#### Calibration & OOD
- Classification calibration (`ece`, `adaptive_ece`, `classwise_ece`, Brier score, NLL, temperature scaling, isotonic calibration), Detection/Instance ECE (`d_ece`, `mask_d_ece`), and streaming Pixel ECE for semantic segmentation.
- Conformal prediction (`lac`, `aps`) and selective prediction / abstention curves across tasks.
- Out-of-distribution (OOD) scoring and AUROC/AUPR/FPR@95%TPR evaluation (`msp`, `energy`, `max_logit`, `entropy`, `feature_norm`, `knn`, `mahalanobis`, `odin`, box/pixel OOD).

#### Robustness & Slices
- Severity 1–5 image corruptions (`gaussian_noise`, `shot_noise`, `impulse_noise`, `defocus_blur`, `motion_blur`, `brightness`, `contrast`, `jpeg_compression`) and geometric perturbations (`flip`, `rotation`, `scale`, `translate`, `crop`) with stability/flip tracking.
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
