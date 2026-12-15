"""Base-install test: the package must import without torch installed.

This test cannot uninstall torch, so it instead verifies that the top-level
package import does not require torch and that optional imports are guarded.
"""

from __future__ import annotations

import builtins
import importlib
import sys


def test_imports_without_torch(monkeypatch) -> None:
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch blocked for base-install test")
        return real_import(name, *args, **kwargs)

    for module in [
        m for m in list(sys.modules) if m == "torch" or m.startswith("torch.")
    ]:
        monkeypatch.delitem(sys.modules, module, raising=False)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    for name in [
        "vision_trust",
        "vision_trust.core",
        "vision_trust.config",
        "vision_trust.reporting",
        "vision_trust.reporting.gates",
        "vision_trust.reporting.compare",
        "vision_trust.storage",
        "vision_trust.metrics.calibration",
        "vision_trust.metrics.ood",
        "vision_trust.metrics.robustness",
        "vision_trust.metrics.abstention",
    ]:
        module = importlib.import_module(name)
        assert module is not None

    package = importlib.import_module("vision_trust")
    assert hasattr(package, "TrustEvaluator")
    assert hasattr(package, "EvaluationConfig")
    assert hasattr(package, "GateOutcome")


def test_core_modules_have_no_top_level_torch_import() -> None:
    """Modules reachable during a base import must not import torch at module scope.

    `vision_trust.data.datasets` is intentionally torch-only and is reached lazily
    through `vision_trust.data.__getattr__`, so it is excluded here.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src" / "vision_trust"
    targets = ["core", "reporting", "config.py", "cli.py", "registry.py"]
    targets += [
        "data/__init__.py",
        "data/image_folder.py",
        "runner/__init__.py",
        "runner/evaluator.py",
        "runner/classification.py",
    ]
    offenders: list[str] = []
    for target in targets:
        path = root / target
        files = [path] if path.is_file() else sorted(path.rglob("*.py"))
        for file in files:
            for line in file.read_text(encoding="utf-8").splitlines():
                # Only column-0 imports are module-scope; indented imports are lazy.
                if not line or line[0].isspace():
                    continue
                if line.startswith("import torch") or line.startswith("from torch"):
                    offenders.append(str(file.relative_to(root)))
    assert offenders == [], f"torch imported at module scope in: {offenders}"
