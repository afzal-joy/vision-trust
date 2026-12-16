# Concepts

`vision-trust` is a defensive evaluation layer for vision models. It answers:

- **Attribution** — what influenced a prediction?
- **Calibration** — is the model's confidence honest?
- **OOD** — is the input outside the model's training distribution?
- **Robustness** — does the model stay stable under corruptions?
- **Abstention** — when should the model say "I don't know"?

## Core objects

- `EvaluationConfig` validates a run.
- `TrustEvaluator` orchestrates adapters, methods, metrics, and artifacts.
- `TrustReport` stores sections and summary metrics.
- `RunManifest` records provenance and environment metadata.
- `GateResult` reports CI gate outcomes.

## Data flow

1. Load config.
2. Instantiate adapter/model.
3. Run batched inference.
4. Evaluate selected methods.
5. Write report, metrics, artifacts, predictions, and manifest.
