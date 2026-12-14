"""Tests for Step 1: Rich per-point stroke controls and backward compatibility."""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from engine.canvas_geometry import densify_rich_stroke
from engine.daemon import app


def test_sparse_interpolation_and_explicit_priority():
    pts = [(0.1, 0.5, 0.2), (0.5, 0.5, 0.9), (0.9, 0.5, 0.1)]
    rich = densify_rich_stroke(
        pts,
        max_step_px=4.0,
        w=400,
        h=400,
        speed=[0.2, 0.5, 1.0],
        ink=[1.0, 0.6, 0.15],
        water=[0.8, 0.5, 0.2],
        tilt=[[0.1, 0.2], [0.8, -0.4]],
        rotation=[10.0, 35.0, 80.0],
        width=[6.0, 24.0, 3.0],
        color=[[10, 10, 10], [180, 30, 40]],
    )
    arr = rich["points_6"]
    assert len(arr) > 20
    # Explicit speed overrides bell-curve dt: faster end has smaller dt than slower start
    assert arr[0, 3] > arr[-1, 3]
    # Explicit 2D tilt preserved at endpoints
    assert np.isclose(arr[0, 4], 0.1, atol=1e-3)
    assert np.isclose(arr[0, 5], 0.2, atol=1e-3)
    assert np.isclose(arr[-1, 4], 0.8, atol=1e-3)
    assert np.isclose(arr[-1, 5], -0.4, atol=1e-3)
    # Explicit ink/water/rotation/width/color interpolated monotonically
    assert np.isclose(rich["ink"][0], 1.0, atol=1e-3)
    assert np.isclose(rich["ink"][-1], 0.15, atol=1e-3)
    assert np.isclose(rich["water"][0], 0.8, atol=1e-3)
    assert np.isclose(rich["water"][-1], 0.2, atol=1e-3)
    assert np.isclose(rich["rotation"][0], 10.0, atol=1e-2)
    assert np.isclose(rich["rotation"][-1], 80.0, atol=1e-2)
    assert np.isclose(rich["width_px"][0], 6.0, atol=1e-2)
    assert np.isclose(rich["width_px"][len(arr) // 2], 24.0, atol=1.5)
    assert np.isclose(rich["width_px"][-1], 3.0, atol=1e-2)
    assert rich["color_rgb"][0, 0] < 20 and rich["color_rgb"][-1, 0] > 170
    assert all(rich["explicit"].values())


def test_stroke_single_and_batch_api_compat(tmp_path):
    client = TestClient(app)
    sid = "rich_stroke_test"
    r = client.post("/sessions/init", json={
        "session_id": sid,
        "ai_name": "codex",
        "style": "chinese_ink",
        "paper_style": "raw_xuan",
        "width": 256,
        "height": 256,
        "out_dir": str(tmp_path / sid),
    })
    assert r.status_code == 200

    # 1. New single-stroke convenience form
    r1 = client.post(f"/sessions/{sid}/stroke", json={
        "brush": "langhao",
        "points": [[0.1, 0.2, 0.3], [0.5, 0.3, 0.8], [0.9, 0.2, 0.1]],
        "speed": [0.2, 0.6, 1.0],
        "ink": [1.0, 0.5, 0.15],
        "water": [0.8, 0.5, 0.2],
        "rotation": [10, 35, 80],
        "width": [6, 18, 3],
        "color": [[15, 15, 18], [160, 40, 40]],
    })
    assert r1.status_code == 200
    assert r1.json()["ok"] is True
    assert r1.json()["strokes"] == 1

    # 2. Legacy batch strokes form
    r2 = client.post(f"/sessions/{sid}/stroke", json={
        "layer": "midground",
        "brush_type": "langhao",
        "strokes": [{"points": [[0.1, 0.7, 0.4], [0.9, 0.7, 0.6]]}],
        "size_px": 10.0,
    })
    assert r2.status_code == 200
    assert r2.json()["ok"] is True
    assert r2.json()["strokes"] == 1

    # 3. Dry endpoint
    r3 = client.post(f"/sessions/{sid}/dry", json={"seconds": 25.0})
    assert r3.status_code == 200
    assert r3.json()["dried_seconds"] == 25.0
    assert r3.json()["total_dry_seconds"] == 25.0
