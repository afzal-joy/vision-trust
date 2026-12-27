# Adapter guide

Adapters normalize model-specific behavior into canonical `vision-trust` predictions
(`ClassificationPrediction`, `DetectionPrediction`, `SegmentationPrediction`). When
you pass a raw model to `vision_trust.evaluate()`, the top-level API auto-detects
most PyTorch, `torchvision`, `timm`, Hugging Face, Ultralytics, ONNX, and callable
models automatically; instantiate an adapter directly whenever you need custom
transforms, thresholds, class remapping, or embedding hooks.

## Built-in adapters

| Backend | Classification | Detection / Instance Seg | Semantic Segmentation |
|---|---|---|---|
| PyTorch (`nn.Module`) | `TorchClassifierAdapter` | `TorchDetectorAdapter` | `TorchSegmentationAdapter` |
| `torchvision` | `TorchvisionClassifierAdapter` | `TorchvisionDetectorAdapter` | `TorchvisionSegmentationAdapter` |
| `timm` | `TimmClassifierAdapter` | — | — |
| Hugging Face `transformers` | `HuggingFaceClassifierAdapter` | `HuggingFaceDetectorAdapter` | `HuggingFaceSegmentationAdapter` |
| Ultralytics YOLO / YOLO-seg | — | `UltralyticsDetectorAdapter` | — |
| ONNX Runtime (torch-free) | `ONNXClassifierAdapter` | `ONNXDetectorAdapter` | `ONNXSegmentationAdapter` |
| Plain Python callable | `CallableClassifierAdapter` | `CallableDetectorAdapter` | `CallableSegmentationAdapter` |

All 17 adapters can be imported directly from `vision_trust.adapters`.

## Classification & embedding hooks

```python
from vision_trust.adapters import TorchClassifierAdapter

adapter = TorchClassifierAdapter(
    model=model,
    transform=transform,
    class_names=["cat", "dog"],
    device="cpu",
    embedding_hook="avgpool",  # enables Mahalanobis, KNN, and Feature-Norm OOD
)
```

Adapter responsibilities:

- move inputs to the correct device and apply preprocessing
- enforce `eval()` mode and `torch.no_grad()` inference
- convert raw outputs into canonical prediction dataclasses
- optionally capture flattened `[batch, feature_dim]` embeddings via `embedding_hook`

## Detection, Instance & Semantic Segmentation

```python
from vision_trust.adapters import (
    TorchvisionDetectorAdapter,
    UltralyticsDetectorAdapter,
    HuggingFaceSegmentationAdapter,
)

# Faster R-CNN or Mask R-CNN (automatically carries instance masks when present)
det_adapter = TorchvisionDetectorAdapter(model, score_threshold=0.25)

# Ultralytics YOLOv8 / YOLO11 with COCO-80 -> COCO-91 category remapping
yolo_adapter = UltralyticsDetectorAdapter(
    yolo_model, conf=0.25, label_remap={0: 1}
)

# Hugging Face SegFormer / DeepLabV3
seg_adapter = HuggingFaceSegmentationAdapter(model, processor)
```

## Writing a custom adapter

Subclass `ClassifierAdapter`, `DetectorAdapter`, or `SegmentationAdapter` from
`vision_trust.adapters` and implement `predict(inputs)`:

```python
import numpy as np
from vision_trust.adapters import ClassifierAdapter
from vision_trust.core.types import ClassificationInput, ClassificationPrediction


class MyAPIAdapter(ClassifierAdapter):
    name = "my_api_classifier"

    def predict(
        self, inputs: list[ClassificationInput]
    ) -> list[ClassificationPrediction]:
        out = []
        for item in inputs:
            probs = np.asarray(call_my_service(item.image), dtype=float)
            pred = int(np.argmax(probs))
            out.append(
                ClassificationPrediction(
                    sample_id=item.sample_id,
                    probs=probs,
                    pred_label=pred,
                    confidence=float(probs[pred]),
                )
            )
        return out
```
