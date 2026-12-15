"""Tests for attribution artifact rendering."""

from __future__ import annotations

import numpy as np
from PIL import Image

from vision_trust.reporting.artifacts import overlay_heatmap


def test_overlay_heatmap_preserves_original_resolution() -> None:
    image = Image.new("RGB", (32, 32), color=(20, 40, 60))
    attribution = np.zeros((8, 8), dtype=np.float32)
    attribution[3:5, 3:5] = 1.0

    overlay = overlay_heatmap(image, attribution)

    assert overlay.size == image.size
