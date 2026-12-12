"""Environment, hardware, and backend diagnostics for `vision-trust doctor`."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import sys
from pathlib import Path
from typing import Any

from vision_trust import __version__


def _read_linux_meminfo_gb() -> tuple[float | None, float | None]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None, None
    total_kb: int | None = None
    avail_kb: int | None = None
    for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                total_kb = int(parts[1])
        elif line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                avail_kb = int(parts[1])
    total_gb = round(total_kb / (1024 * 1024), 2) if total_kb is not None else None
    avail_gb = round(avail_kb / (1024 * 1024), 2) if avail_kb is not None else None
    return total_gb, avail_gb


def _probe_module(mod_name: str) -> dict[str, Any]:
    if sys.modules.get(mod_name, object()) is None:
        return {"installed": False, "version": None, "note": "blocked in sys.modules"}
    try:
        mod = importlib.import_module(mod_name)
        ver = getattr(mod, "__version__", None)
        if ver is None:
            try:
                ver = importlib.metadata.version(mod_name)
            except Exception:
                ver = "installed"
        return {"installed": True, "version": str(ver)}
    except Exception as exc:
        return {"installed": False, "version": None, "note": str(exc)}


def run_doctor() -> dict[str, Any]:
    """Inspect Python, PyTorch, CUDA, CPU/RAM, optional extras, and plugins."""
    cpu_count = os.cpu_count() or 1
    total_ram_gb, avail_ram_gb = _read_linux_meminfo_gb()

    torch_info = _probe_module("torch")
    cuda_available = False
    cuda_version: str | None = None
    mps_available = False
    gpus: list[dict[str, Any]] = []
    if torch_info["installed"]:
        try:
            torch_mod = importlib.import_module("torch")
            cuda_available = bool(torch_mod.cuda.is_available())
            cuda_version = getattr(torch_mod.version, "cuda", None)
            if cuda_available:
                for idx in range(int(torch_mod.cuda.device_count())):
                    props = torch_mod.cuda.get_device_properties(idx)
                    gpus.append(
                        {
                            "index": idx,
                            "name": str(props.name),
                            "total_vram_gb": round(
                                float(props.total_memory) / (1024**3), 2
                            ),
                        }
                    )
            mps_backend = getattr(getattr(torch_mod, "backends", None), "mps", None)
            mps_available = bool(mps_backend and mps_backend.is_available())
        except Exception:
            pass

    extras = {
        pkg: _probe_module(pkg)
        for pkg in (
            "numpy",
            "pillow",
            "yaml",
            "torchvision",
            "timm",
            "transformers",
            "ultralytics",
            "onnxruntime",
            "matplotlib",
            "scipy",
        )
    }
    # Normalize friendly package keys (pillow -> PIL, yaml -> PyYAML)
    extras["pillow"] = _probe_module("PIL")
    extras["pyyaml"] = extras.pop("yaml")

    plugins: list[str] = []
    try:
        from vision_trust.registry import discover_plugins

        discovered = discover_plugins(on_conflict="replace")
        plugins = [c.name for c in discovered]
    except Exception:
        plugins = []

    recommendations: list[str] = []
    if not torch_info["installed"]:
        recommendations.append(
            "PyTorch is not active; callable and ONNX adapters still run cleanly."
        )
    if torch_info["installed"] and not cuda_available and not mps_available:
        recommendations.append(
            "Running on CPU only; use budget='moderate' or max_side=448 for "
            "large detectors."
        )
    if avail_ram_gb is not None and avail_ram_gb < 2.0:
        recommendations.append(
            f"Low available RAM ({avail_ram_gb:.2f} GB); keep batch_size small."
        )

    suitability = "gpu_ready" if (cuda_available or mps_available) else "cpu_ok"
    if avail_ram_gb is not None and avail_ram_gb < 1.0:
        suitability = "memory_constrained"

    return {
        "vision_trust": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": int(cpu_count),
        "ram_total_gb": total_ram_gb,
        "ram_available_gb": avail_ram_gb,
        "torch": {
            **torch_info,
            "cuda_available": cuda_available,
            "cuda_version": cuda_version,
            "mps_available": mps_available,
            "gpus": gpus,
        },
        "extras": extras,
        "plugins": plugins,
        "suitability": suitability,
        "recommendations": recommendations,
    }


def format_doctor_text(info: dict[str, Any]) -> str:
    """Format `run_doctor()` diagnostics cleanly for terminal display."""
    t = info["torch"]
    ram_str = (
        f"{info['ram_available_gb']:.2f} / {info['ram_total_gb']:.2f} GB free"
        if info.get("ram_total_gb") is not None
        else "unknown"
    )
    lines = [
        (
            f"vision-trust {info['vision_trust']} | Python {info['python']} | "
            f"{info['platform']}"
        ),
        (
            f"CPU cores: {info['cpu_count']} | RAM: {ram_str} | "
            f"Status: {info['suitability']}"
        ),
        (
            f"PyTorch: {t.get('version') or 'not available'} | "
            f"CUDA: {t['cuda_available']} (cuda={t.get('cuda_version')}) | "
            f"MPS: {t['mps_available']}"
        ),
    ]
    if t.get("gpus"):
        for g in t["gpus"]:
            lines.append(
                f"  GPU[{g['index']}]: {g['name']} ({g['total_vram_gb']:.2f} GB)"
            )
    lines.append("Extras:")
    for pkg, status in info["extras"].items():
        mark = status.get("version") if status.get("installed") else "missing"
        lines.append(f"  - {pkg:<14} {mark}")
    if info["plugins"]:
        lines.append(f"Plugins discovered: {', '.join(info['plugins'])}")
    else:
        lines.append("Plugins discovered: none")
    if info["recommendations"]:
        lines.append("Notes:")
        for rec in info["recommendations"]:
            lines.append(f"  * {rec}")
    return "\n".join(lines)
