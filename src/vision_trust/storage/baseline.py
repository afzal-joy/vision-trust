"""Local baseline pointer storage for CLI drift monitoring and CI gating."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_BASELINE_STORE = Path(".vision-trust/baselines.json")


def _load_store(store_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    path = Path(store_path) if store_path is not None else DEFAULT_BASELINE_STORE
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Baseline store must be a JSON object")
    return {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}


def _save_store(
    data: dict[str, dict[str, Any]], store_path: str | Path | None = None
) -> Path:
    path = Path(store_path) if store_path is not None else DEFAULT_BASELINE_STORE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    return path


def set_baseline(
    run_dir: str | Path,
    *,
    name: str = "default",
    store_path: str | Path | None = None,
) -> dict[str, Any]:
    """Register `run_dir` under `name` in the local baseline store."""
    resolved = Path(run_dir).resolve()
    report_path = resolved / "report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"report.json not found in {resolved}")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = report.get("manifest", {}) or {}
    entry: dict[str, Any] = {
        "name": name,
        "run_dir": str(resolved),
        "run_id": str(manifest.get("run_id", resolved.name)),
        "task": str(manifest.get("task", "unknown")),
        "model_name": str(manifest.get("model_name", "unknown")),
        "dataset_fingerprint": str(manifest.get("dataset_fingerprint", "unknown")),
        "set_at": datetime.now(UTC).isoformat(),
    }
    store = _load_store(store_path)
    store[name] = entry
    _save_store(store, store_path)
    return entry


def get_baseline(
    name: str = "default", *, store_path: str | Path | None = None
) -> dict[str, Any]:
    """Return stored baseline metadata for `name`, raising KeyError if absent."""
    store = _load_store(store_path)
    if name not in store:
        raise KeyError(f"Baseline {name!r} is not registered")
    return store[name]


def list_baselines(
    *, store_path: str | Path | None = None
) -> dict[str, dict[str, Any]]:
    """Return all registered baselines."""
    return _load_store(store_path)


def resolve_baseline_path(
    ref: str | Path, *, store_path: str | Path | None = None
) -> Path:
    """Resolve `ref` as an existing path or look it up as a named baseline."""
    cand = Path(ref)
    if cand.exists():
        return cand
    entry = get_baseline(str(ref), store_path=store_path)
    return Path(entry["run_dir"])
