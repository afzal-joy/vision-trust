# Config reference

`vision-trust init` writes a starter config. Unknown fields are rejected.

## `task`

One of `classification` (default), `detection`, `segmentation`. The task selects
which evaluator and which metrics apply; unsupported combinations raise
`UnsupportedForTask` instead of returning a number.

## `model`

- `adapter`: `torch_classifier` | `torch_detector` | `torch_segmentation`
- `builder`: import path like `my_pkg.models:build_model`
- `checkpoint`: optional state_dict or checkpoint path
- `class_names`: list of class labels (classification)
- `num_classes`: fallback when class names are absent; required for segmentation checks
- `target_layer`: layer name for Grad-CAM
- `embedding_hook`: layer name used to expose embeddings for Mahalanobis OOD

## `dataset`

- `kind`: `image_folder` (classification), `coco` (detection), `masks` (segmentation)
- `root`: dataset root path
- `batch_size`: inference batch size
- `resize`: optional square resize for CLI default transform
- `normalize`: optional CLI normalization (`none`, `imagenet`, `cifar10`)

## `ood_dataset`

Optional dataset used for OOD scoring.

## `suite`

- `attribution`: classification (`saliency`, `integrated_gradients`, `grad_cam`, `grad_cam_pp`, `guided_backprop`, `score_cam`, `occlusion`), detection (`box_grad_cam`, `box_occlusion`), segmentation (`mask_guided_grad_cam`, `mask_grad_cam`, `mask_occlusion`)
- `calibration`: `ece`, `adaptive_ece`, `ace`, `classwise_ece`, `temperature_scaling`, `isotonic`
- `ood`: `msp`, `energy`, `max_logit`, `mahalanobis`, `knn`, `feature_norm`, `odin`
- `robustness`: list of corruption names; when non-empty, small translation/resize/brightness stability checks are also included
- `geometric`: list of geometric shifts (`rotation`, `scale`, `translate`, `crop`, `flip`)
- `abstention`: enable threshold abstention
- `abstention_threshold`: confidence threshold

## `calibration`

- `fit_split`: fraction used to fit temperature scaling
- `n_bins`: number of reliability bins

## `runtime`

- `seed`: integer seed for all randomness
- `device`: `auto`, `cpu`, `cuda`
- `num_workers`: dataloader workers
- `output_dir`: where run folders are written
- `save_artifacts`: `none` | `summary` | `standard` | `full`
  - `none` — metrics only, no predictions or attribution images
  - `summary` — metrics + plots, no per-sample predictions
  - `standard` — metrics + plots + predictions + attribution gallery (default)
  - `full` — everything, including raw attribution arrays
- `save_predictions`: write per-sample predictions
- `max_samples_per_method`: cap samples used by attribution (default: 10)

## Retention levels in practice

| Level | predictions | plots | attribution | raw arrays |
|---|:--:|:--:|:--:|:--:|
| `none` | — | — | — | — |
| `summary` | — | ✔ | — | — |
| `standard` | ✔ | ✔ | ✔ | — |
| `full` | ✔ | ✔ | ✔ | ✔ |
