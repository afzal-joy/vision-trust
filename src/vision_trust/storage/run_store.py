"""Run store and versioned run manifest for vision-trust."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from vision_trust.core.schema_version import SCHEMA_VERSION
from vision_trust.core.types import TaskType


@dataclass
class RunManifest:
    """Versioned manifest for a vision-trust evaluation run."""

    schema_version: int = SCHEMA_VERSION
    run_id: str = ""
    created_at: str = ""
    task: TaskType = TaskType.CLASSIFICATION
    model_name: str = "unknown"
    adapter: str = "unknown"
    model_fingerprint: str = "unknown"
    framework: str = "unknown"
    device: str = "unknown"
    dataset_name: str = "unknown"
    split: str = "unknown"
    dataset_fingerprint: str = "unknown"
    size: int = 0
    config_hash: str = "unknown"
    seed: int = 42
    environment: dict[str, str] = field(default_factory=dict)
    sections: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    gates: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    protocol: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8"
        )
        return path


def config_hash(config: dict[str, Any]) -> str:
    """Stable hash for a resolved config dict."""
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def default_environment() -> dict[str, str]:
    """Capture the environment that produced a run."""
    env: dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        from vision_trust import __version__ as package_version

        env["vision_trust"] = package_version
    except Exception:
        env["vision_trust"] = "unknown"

    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            env["cuda"] = str(torch.version.cuda)
    except Exception:
        env["torch"] = "not-installed"

    try:
        import numpy

        env["numpy"] = numpy.__version__
    except Exception:
        pass

    return env


def create_run_manifest(
    *,
    run_id: str | None = None,
    task: TaskType = TaskType.CLASSIFICATION,
    config_hash_value: str = "",
    seed: int = 42,
    device: str = "unknown",
    environment: dict[str, str] | None = None,
    model_name: str = "unknown",
    adapter: str = "unknown",
    dataset_name: str = "unknown",
    split: str = "unknown",
    size: int = 0,
    dataset_fingerprint_value: str = "unknown",
    protocol: dict[str, Any] | None = None,
) -> RunManifest:
    """Create a versioned run manifest for a trust evaluation."""
    return RunManifest(
        run_id=run_id or str(uuid4()),
        created_at=datetime.now(UTC).isoformat(),
        task=task,
        config_hash=config_hash_value,
        seed=seed,
        device=device,
        environment=environment or default_environment(),
        model_name=model_name,
        adapter=adapter,
        dataset_name=dataset_name,
        split=split,
        size=size,
        dataset_fingerprint=dataset_fingerprint_value,
        protocol=protocol or {},
    )
