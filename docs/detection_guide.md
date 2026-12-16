# Detection guide

`vision-trust` evaluates object detectors with COCO-style metrics and corruption
robustness.

## Adapter contract

`TorchDetectorAdapter` accepts a model whose output is either:

- a dict with `boxes`, `scores`, `labels` (and optionally `masks`), or
- a tuple `(boxes, scores, labels[, masks])`.

Boxes must be **absolute pixel coordinates in `xyxy` order**. Models that emit
`xywh` (e.g. raw YOLO/COCO bbox format) must convert before returning:

```python
x1, y1, w, h = box
box_xyxy = [x1, y1, x1 + w, y1 + h]
```

```python
from vision_trust.adapters.torch_detector import TorchDetectorAdapter

adapter = TorchDetectorAdapter(
    model=my_detector,  # nn.Module or callable
    transform=preprocess,
    device="cpu",
    score_threshold=0.05,  # drop low-confidence boxes
    max_detections=100,
)
```

The adapter validates:

- boxes, scores, and labels have equal length
- boxes are valid `xyxy` (rejects `x2 < x1` / `y2 < y1`, i.e. likely `xywh`)
- output is a dict or 3/4-tuple

## Dataset

Use COCO-format annotations:

```python
from vision_trust.data.coco_detection import load_coco_detection

samples, category_names = load_coco_detection(
    "annotations/instances_val.json",
    "images/val",
    categories=["person", "car"],  # optional filter
)
```

## Running an evaluation

```python
from vision_trust.config import EvaluationConfig
from vision_trust.runner.detection import DetectionEvaluator

config = EvaluationConfig.model_validate(
    {
        "task": "detection",
        "model": {"adapter": "torch_detector"},
        "dataset": {"kind": "coco", "root": "demo", "batch_size": 4},
        "suite": {"robustness": ["gaussian_noise", "brightness"]},
        "runtime": {"seed": 1, "device": "cpu", "output_dir": "runs/det"},
    }
)
report = DetectionEvaluator(config).evaluate(
    adapter=adapter,
    annotations_path="annotations/instances_val.json",
    images_dir="images/val",
)
print(report.summary())  # {'n_samples': ..., 'map': ..., 'map50': ...}
```

CLI equivalent:

```bash
vision-trust init --out . --template detection
vision-trust evaluate --config trust.yaml \
  --annotations annotations/instances_val.json \
  --images-dir images/val
```

## Metrics

| Metric | Meaning |
|---|---|
| `map` | mAP averaged over IoU 0.50:0.05:0.95, macro over classes |
| `map50` | mAP at IoU 0.50 only |
| `per_class_ap` | per-category AP for both aggregations |

Implementation notes that matter:

- **Precision envelope.** AP uses COCO's 101-point interpolation. A false positive
  that ranks *below* a true positive does not reduce AP, because the precision
  envelope is monotone. This is correct COCO behaviour, not a bug.
- **Duplicate detections** only cost AP when they outrank the matching true positive.
- **Classes absent from ground truth** are excluded from the macro average.
- **Empty predictions** yield `map = 0.0` with a non-zero ground-truth count.

## Robustness

Corruptions are applied to the images and mAP is recomputed per severity:

```python
report.sections["robustness"]["by_corruption"]["gaussian_noise"]
# {1: 1.0, 2: 0.98, 3: 0.9, 4: 0.85, 5: 0.8}
```

The same severity-semantics caveat as classification applies: numbers are
comparable within this library, not to published corruption benchmark tables.
