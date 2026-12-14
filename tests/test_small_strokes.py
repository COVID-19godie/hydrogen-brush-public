"""Tests for small-size brush rendering reliability and real changed_pixels tracking."""
from __future__ import annotations

import numpy as np
import pytest

from engine.mypaint_canvas import MyPaintCanvas


@pytest.mark.parametrize("size_px", [1.0, 2.0, 2.7, 4.0])
def test_calligraphy_small_sizes_render_pixels(size_px: float) -> None:
    canvas = MyPaintCanvas(width=128, height=128)
    canvas.create_layer("detail")
    drawn = canvas.draw_brush_strokes(
        layer="detail",
        stage="detail",
        brush_type="calligraphy",
        strokes=[{"points": [[0.2, 0.5, 0.85], [0.8, 0.5, 0.85]]}],
        size_px=size_px,
        opacity=0.9,
        color=[20, 20, 20],
    )
    rgba = canvas._get_layer_rgba(canvas.layers[canvas._find_idx("detail")])
    alpha_pixels = int(np.sum(rgba[:, :, 3] > 0))
    assert drawn == 1
    assert alpha_pixels > 0
    assert canvas._last_changed_pixels >= alpha_pixels


def test_zero_opacity_emits_warning_and_zero_changed_pixels() -> None:
    canvas = MyPaintCanvas(width=64, height=64)
    canvas.create_layer("detail")
    drawn = canvas.draw_brush_strokes(
        layer="detail",
        stage="detail",
        brush_type="calligraphy",
        strokes=[{"points": [[0.2, 0.5, 0.85], [0.8, 0.5, 0.85]]}],
        size_px=2.0,
        opacity=0.0,
        color=[20, 20, 20],
    )
    warns = canvas.pop_brush_warnings()
    assert drawn == 1
    assert canvas._last_changed_pixels == 0
    assert any("0 changed pixels" in w for w in warns)
