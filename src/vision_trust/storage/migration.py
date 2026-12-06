"""Report schema migration helpers (v1 -> v2)."""

from __future__ import annotations

import copy
from typing import Any

from vision_trust.core.schema_version import SCHEMA_VERSION


def is_supported_schema(version: int) -> bool:
    """Return True when `version` can be read or migrated cleanly."""
    return 1 <= int(version) <= SCHEMA_VERSION


def migrate_report(
    data: dict[str, Any],
    *,
    target_version: int = SCHEMA_VERSION,
) -> dict[str, Any]:
    """Upgrade a saved v1 report dict to the current schema version (`v2`)."""
    if not isinstance(data, dict):
        raise ValueError("Report payload must be a mapping")
    if target_version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported target schema version {target_version}; "
            f"expected {SCHEMA_VERSION}"
        )

    out = copy.deepcopy(data)
    manifest = out.get("manifest")
    if not isinstance(manifest, dict):
        manifest = {}
        out["manifest"] = manifest

    raw_version = manifest.get("schema_version", out.get("schema_version", 1))
    if raw_version is None or isinstance(raw_version, bool):
        raise ValueError(f"Invalid schema_version {raw_version!r}")
    try:
        version = int(raw_version)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid schema_version {raw_version!r}") from exc

    if version < 1 or version > target_version:
        raise ValueError(
            f"Unsupported report schema_version={version}; "
            f"supported range is [1, {target_version}]"
        )

    if version == 1:
        env = manifest.get("environment")
        if not isinstance(env, dict):
            env = {}
            manifest["environment"] = env
        env["migrated_from_schema"] = "1"
        manifest["schema_version"] = 2
        out.setdefault("sections", {})
        out.setdefault("summary", {})
        out.setdefault("gates", {})
        out.setdefault("artifacts", {})
        if not isinstance(out.get("protocol"), dict):
            out["protocol"] = {
                "id_dataset": {
                    "root": str(manifest.get("dataset_name", "unknown")),
                    "size": int(manifest.get("size", 0) or 0),
                    "fingerprint": str(manifest.get("dataset_fingerprint", "unknown")),
                }
            }
        # Normalize legacy detection summary key names if present.
        summary = out["summary"]
        if isinstance(summary, dict):
            if "box_map" in summary and "map" not in summary:
                summary["map"] = summary["box_map"]
            if "mAP" in summary and "map" not in summary:
                summary["map"] = summary["mAP"]
        version = 2

    out.setdefault("sections", {})
    out.setdefault("summary", {})
    out.setdefault("gates", {})
    out.setdefault("artifacts", {})
    out.setdefault("protocol", {})
    manifest["schema_version"] = version
    return out
