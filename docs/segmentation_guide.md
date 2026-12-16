# Segmentation guide

`vision-trust` evaluates semantic segmentation with mIoU, Dice, pixel accuracy,
and corruption robustness.

## Adapter contract

`TorchSegmentationAdapter` accepts:

- a `[C, H, W]` or `[1, C, H, W]` **logits** tensor → argmax + softmax confidence
- a `[H, W]` or `[1, H, W]` **integer** mask (pre-argmaxed) → used directly
- a dict with a `logits`, `out`, or `output` key

```python
from vision_trust.adapters.torch_segmentation import TorchSegmentationAdapter

adapter = TorchSegmentationAdapter(
    model=my_unet,
    transform=preprocess,
    device="cpu",
    num_classes=21,
    ignore_index=255,
)
```

The adapter validates:

- the output has a valid rank (`[C,H,W]`, `[1,C,H,W]`, or `[H,W]`)
- class count matches `num_classes` when supplied
- the predicted mask shape matches the target mask shape, per sample

## Dataset

Masks are single-channel integer PNGs paired by filename stem:

```python
from vision_trust.data.segmentation_folder import load_segmentation_folder

samples = load_segmentation_folder(
    "images/val",
    "masks/val",
    mask_suffix=".png",
    ignore_index=255,
)
```

## Running an evaluation

```python
from vision_trust.config import EvaluationConfig
from vision_trust.runner.segmentation import SegmentationEvaluator

config = EvaluationConfig.model_validate(
    {
        "task": "segmentation",
        "model": {"adapter": "torch_segmentation", "num_classes": 2},
        "dataset": {"kind": "masks", "root": "demo", "batch_size": 2},
        "suite": {"robustness": ["brightness"]},
        "runtime": {"seed": 1, "device": "cpu", "output_dir": "runs/seg"},
    }
)
report = SegmentationEvaluator(config).evaluate(
    adapter=adapter,
    images_dir="images/val",
    masks_dir="masks/val",
)
print(report.summary())  # {'n_samples': ..., 'miou': ..., 'dice': ...}
```

CLI equivalent:

```bash
vision-trust init --out . --template segmentation
vision-trust evaluate --config trust.yaml \
  --images-dir images/val --masks-dir masks/val
```

## Metrics

| Metric | Meaning |
|---|---|
| `miou` | mean IoU across classes present in prediction or ground truth |
| `dice` | mean Dice coefficient across the same classes |
| `pixel_accuracy` | fraction of scored pixels correctly classified |
| `per_class_iou` / `per_class_dice` | per-class breakdown |

Implementation notes that matter:

- **`ignore_index` pixels are excluded from every count**, so a mask padded with
  255 does not dilute the score.
- **Classes absent from both prediction and ground truth are skipped**, rather
  than counted as zero IoU (which would unfairly depress mIoU).
- Images where every pixel is ignored contribute nothing and are effectively
  skipped.

## Robustness

mIoU is recomputed after each corruption/severity:

```python
report.sections["robustness"]["by_corruption"]["brightness"]
# {1: 0.94, 2: 0.94, ...}
```
