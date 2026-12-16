# Quickstart

Install:

```bash
pip install vision-trust            # base install (torch-free)
pip install "vision-trust[torch]"   # with PyTorch and torchvision
```

Create a starter config:

```bash
vision-trust init --out .
```

Run:

```bash
vision-trust evaluate --config trust.yaml --target-layer layer4
```

Inspect the generated `runs/<run_id>/report.html`.

## Python API

```python
from vision_trust.config import EvaluationConfig
from vision_trust.runner.evaluator import TrustEvaluator

config = EvaluationConfig.model_validate({...})
report = TrustEvaluator(config).evaluate(model=model, transform=transform)
print(report.summary())
```

## CI gate

```bash
vision-trust gate --run runs/<run_id> --policy gate.yaml
```
