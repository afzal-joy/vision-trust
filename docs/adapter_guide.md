# Adapter guide

Adapters normalize model-specific behavior into canonical task outputs.

## Classification

`TorchClassifierAdapter` wraps a PyTorch classifier:

```python
from vision_trust.adapters.torch_classifier import TorchClassifierAdapter

adapter = TorchClassifierAdapter(
    model=model,
    transform=transform,
    class_names=["a", "b"],
    device="cpu",
)
```

Adapter responsibilities:

- move inputs to the correct device
- apply preprocessing/transform
- enforce eval mode and no-grad inference
- convert logits/probs into `ClassificationPrediction`
- optionally expose embeddings for Mahalanobis OOD

## Embedding hook

Pass the name of a forward layer:

```python
adapter = TorchClassifierAdapter(model, embedding_hook="backbone")
```

The hook output is flattened to `[batch, feature_dim]`.
