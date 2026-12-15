"""Packaging tests: every source subpackage must be present in the built wheel.

Regression for a real bug: an unanchored `data/` line in `.gitignore` caused
`src/vision_trust/data/` to be excluded from wheels, producing an installed package
that failed to import.
"""

from __future__ import annotations

from pathlib import Path

from vision_trust import __version__

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "vision_trust"


def test_every_source_subpackage_has_init() -> None:
    """Every package directory under src/vision_trust must have an __init__.py."""
    missing = [
        str(directory.relative_to(SRC))
        for directory in SRC.rglob("*")
        if directory.is_dir()
        and "__pycache__" not in directory.parts
        and not (directory / "__init__.py").exists()
    ]
    assert missing == [], f"package directories missing __init__.py: {missing}"


def test_gitignore_does_not_exclude_source_packages() -> None:
    """The data/ ignore rule must be anchored so it cannot hide a source package."""
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    offenders = [
        line
        for line in gitignore
        if line.strip() in {"data/", "data", "*data*"}
        and not line.strip().startswith("/")
    ]
    assert offenders == [], (
        f"unanchored data ignore rule would exclude src/vision_trust/data: {offenders}"
    )


def test_data_subpackage_exists() -> None:
    """Guard the specific subpackage that the gitignore bug removed."""
    assert (SRC / "data" / "__init__.py").exists()
    assert (SRC / "data" / "image_folder.py").exists()


def test_version() -> None:
    assert __version__ == "1.0.0"
