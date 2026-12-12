"""Shared run lifecycle and provenance utilities for all task evaluators."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from vision_trust.config import EvaluationConfig
from vision_trust.core.protocol import EvaluationProtocol
from vision_trust.reporting.report import TrustReport
from vision_trust.storage.run_store import RunManifest, config_hash, create_run_manifest


def resolve_device(device: str) -> str:
    """Resolve `auto` to `cuda` when available, else `cpu`."""
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def model_fingerprint(model: Any) -> str:
    """Create a stable SHA-256 fingerprint for PyTorch models with a state_dict."""
    state_dict = getattr(model, "state_dict", None)
    if not callable(state_dict):
        return "unknown"
    try:
        hasher = hashlib.sha256()
        for name, tensor in sorted(state_dict().items()):
            hasher.update(name.encode("utf-8"))
            hasher.update(tensor.detach().cpu().numpy().tobytes())
        return hasher.hexdigest()
    except Exception:
        return "unknown"


class RunContext:
    """Shared directory, manifest, retention, and report-saving context."""

    def __init__(
        self,
        *,
        config: EvaluationConfig,
        manifest: RunManifest,
    ) -> None:
        self.config = config
        self.manifest = manifest
        self.out_dir = Path(config.runtime.output_dir) / manifest.run_id
        self.metrics_dir = self.out_dir / "metrics"
        self.plots_dir = self.out_dir / "artifacts" / "plots"
        self.attr_dir = self.out_dir / "artifacts" / "attribution"
        self.failures_dir = self.out_dir / "artifacts" / "failures"
        self.predictions_dir = self.out_dir / "predictions"

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        if config.runtime.save_artifacts != "none":
            self.plots_dir.mkdir(parents=True, exist_ok=True)
        if config.runtime.save_artifacts in {"standard", "full"}:
            self.predictions_dir.mkdir(parents=True, exist_ok=True)

        self.sections: dict[str, Any] = {}
        self.summary: dict[str, Any] = {}
        self.artifacts: dict[str, str] = {}

    @classmethod
    def create(
        cls,
        *,
        config: EvaluationConfig,
        device: str,
        model: Any,
        adapter_name: str,
        dataset_name: str,
        size: int,
        dataset_fingerprint_value: str,
        framework: str = "torch",
    ) -> RunContext:
        resolved = config.model_dump(mode="json")
        manifest = create_run_manifest(
            task=config.task,
            config_hash_value=config_hash(resolved),
            seed=config.runtime.seed,
            device=device,
            model_name=type(model).__name__ if model is not None else "unknown",
            adapter=adapter_name,
            dataset_name=dataset_name,
            split="all",
            size=size,
            dataset_fingerprint_value=dataset_fingerprint_value,
        )
        manifest.framework = framework
        manifest.model_fingerprint = model_fingerprint(model)
        return cls(config=config, manifest=manifest)

    @property
    def retention(self) -> str:
        return self.config.runtime.save_artifacts

    @property
    def allow_plots(self) -> bool:
        return self.retention in {"summary", "standard", "full"}

    @property
    def allow_predictions(self) -> bool:
        return self.config.runtime.save_predictions and self.retention in {
            "standard",
            "full",
        }

    @property
    def allow_visuals(self) -> bool:
        return self.retention in {"standard", "full"}

    @property
    def allow_raw_arrays(self) -> bool:
        return self.retention == "full"

    def rel_path(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.out_dir))
        except ValueError:
            return str(path)

    def write_metric_file(self, filename: str, payload: Any) -> Path:
        path = self.metrics_dir / filename
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path

    def finalize(
        self,
        *,
        protocol: EvaluationProtocol,
        summary_markdown: str | None = None,
    ) -> TrustReport:
        self.manifest.protocol = protocol.to_dict()
        self.manifest.sections = {name: "ok" for name in self.sections}
        self.manifest.summary = self.summary
        self.manifest.artifacts = self.artifacts

        report = TrustReport(
            manifest=self.manifest,
            sections=self.sections,
            summary_data=self.summary,
            protocol=protocol,
        )
        report.save(self.out_dir / "report.json")
        report.save_html(self.out_dir / "report.html")
        self.manifest.save(self.out_dir / "manifest.json")
        (self.out_dir / "protocol.json").write_text(
            json.dumps(protocol.to_dict(), indent=2, default=str), encoding="utf-8"
        )
        resolved = self.config.model_dump(mode="json")
        (self.out_dir / "config.resolved.json").write_text(
            json.dumps(resolved, indent=2, default=str), encoding="utf-8"
        )
        md = summary_markdown or _default_summary_markdown(report)
        (self.out_dir / "summary.md").write_text(md, encoding="utf-8")
        return report


def _default_summary_markdown(report: TrustReport) -> str:
    summary = report.summary()
    lines = [f"# vision-trust {report.manifest.task} summary", ""]
    lines.append(f"- Run ID: `{report.manifest.run_id}`")
    lines.append(f"- Task: `{report.manifest.task}`")
    lines.append(f"- Samples: `{summary.get('n_samples', 'n/a')}`")
    for k, v in summary.items():
        if k in {"n_samples", "estimates"}:
            continue
        lines.append(f"- {k}: `{v}`")
    lines.append("")
    lines.append("## Sections")
    for name in report.sections:
        lines.append(f"- {name}")
    lines.append("")
    return "\n".join(lines)
