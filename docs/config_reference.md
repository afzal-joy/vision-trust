# Config reference

`vision-trust init` writes a starter config. Unknown fields are rejected.

## `task`

One of `classification` (default), `detection`, `segmentation`. The task selects
which evaluator and which metrics apply (instance segmentation uses `detection`
with instance masks); unsupported combinations raise `UnsupportedForTask` instead
of returning a number.

## `model`

- `adapter`: one of the 17 built-in adapter names (or a registered plugin):
  - Classification: `torch_classifier`, `torchvision_classifier`, `timm_classifier`, `hf_classifier`, `onnx_classifier`, `callable_classifier`
  - Detection / Instance Segmentation: `torch_detector`, `torchvision_detector`, `hf_detector`, `ultralytics_detector`, `onnx_detector`, `callable_detector`
  - Semantic Segmentation: `torch_segmentation`, `torchvision_segmentation`, `hf_segmentation`, `onnx_segmentation`, `callable_segmentation`
- `builder`: import path like `my_pkg.models:build_model`
- `checkpoint`: optional `state_dict` or checkpoint path
- `class_names`: list of class labels
- `num_classes`: fallback when class names are absent; used for segmentation checks
- `target_layer`: layer name for Grad-CAM / Token-CAM
- `embedding_hook`: layer name used to expose embeddings for Mahalanobis / KNN / Feature-Norm OOD

## `dataset`

- `kind`: `image_folder` (classification), `coco` (detection), `masks` (segmentation)
- `root`: dataset root path
- `batch_size`: inference batch size (default: `32`)
- `resize`: optional square resize for CLI default transform
- `normalize`: optional CLI normalization (`none`, `imagenet`, `cifar10`)

## `ood_dataset`

Optional dataset used for OOD scoring (same schema as `dataset`).

## `suite`

- `attribution`:
  - classification: `saliency`, `integrated_gradients`, `grad_cam`, `grad_cam_pp`, `guided_backprop`, `score_cam`, `occlusion`, `batched_occlusion`, `token_grad_cam`, `attention_rollout`
  - detection / instance seg: `box_grad_cam`, `box_occlusion`, `d_rise`
  - segmentation: `mask_guided_grad_cam`, `mask_grad_cam`, `mask_occlusion`
- `calibration`: `ece`, `adaptive_ece`, `ace`, `classwise_ece`, `temperature_scaling`, `isotonic`, `conformal`
- `ood`: `msp`, `energy`, `max_logit`, `entropy` (segmentation), `mahalanobis`, `knn`, `feature_norm`, `odin`
- `robustness`: list of corruption names (`gaussian_noise`, `shot_noise`, `impulse_noise`, `defocus_blur`, `motion_blur`, `brightness`, `contrast`, `jpeg_compression`); when non-empty, small translation/resize/brightness stability checks are also included
- `geometric`: list of geometric shifts (`rotation`, `scale`, `translate`, `crop`, `flip`)
- `abstention`: enable threshold abstention (default: `false`)
- `abstention_threshold`: confidence threshold in `[0.0, 1.0]` (default: `0.5`)
- `slice_keys`: optional list of sample metadata keys for custom metadata slices (default: `[]`)
- `failure_gallery_k`: max worst-case failure cards saved in the HTML Failure Gallery (default: `8`)

## `calibration`

- `fit_split`: fraction used to fit post-hoc calibration and conformal quantiles (default: `0.5`)
- `n_bins`: number of reliability bins (default: `15`)

## `runtime`

- `seed`: integer seed for all randomness (default: `42`)
- `device`: `auto`, `cpu`, `cuda` (default: `auto`)
- `num_workers`: dataloader workers (default: `0`)
- `output_dir`: where run folders are written (default: `runs`)
- `save_artifacts`: `none` | `summary` | `standard` | `full` (default: `standard`)
  - `none` — metrics only, no predictions or attribution images
  - `summary` — metrics + plots, no per-sample predictions
  - `standard` — metrics + plots + predictions + attribution gallery
  - `full` — everything, including raw attribution arrays
- `save_predictions`: write per-sample predictions (default: `true`)
- `max_samples_per_method`: optional cap on samples per attribution method (default: `None` — uses evaluator defaults)
- `bootstrap_resamples`: number of bootstrap draws for confidence intervals (default: `200`)
- `ci_level`: confidence interval level in `(0, 1)` (default: `0.95`)
- `budget`: method cost filter: `cheap` | `moderate` | `expensive` (default: `expensive`)

## Retention levels in practice

| Level | predictions | plots | attribution | raw arrays |
|---|:--:|:--:|:--:|:--:|
| `none` | — | — | — | — |
| `summary` | — | ✔ | — | — |
| `standard` | ✔ | ✔ | ✔ | — |
| `full` | ✔ | ✔ | ✔ | ✔ |
