"""Tests for Step 2: C++ multi-bristle ink brush physics and continuous feibai."""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from engine.canvas_geometry import densify_rich_stroke
from engine.daemon import app
from engine.ink_brush import render_ink_stroke_buffers
from engine.xuan_physics import build_xuan_paper_maps


def test_kubi_continuous_feibai_wide_footprint():
    w, h = 320, 160
    maps = build_xuan_paper_maps(h, w, paper_type="raw_xuan")
    pts = [(0.1, 0.5, 0.9), (0.9, 0.5, 0.9)]
    rich = densify_rich_stroke(
        pts,
        max_step_px=2.0,
        w=w,
        h=h,
        ink=[0.75, 0.25],
        water=[0.18, 0.08],
        base_size_px=34.0,
    )
    p_buf, _, _ = render_ink_stroke_buffers(w, h, "kubi", rich, grain=maps["grain"], seed=42)
    mask = p_buf > 0.08
    ys, xs = np.where(mask)
    assert len(xs) > 200
    # Heavy pressure dry brush retains wide vertical span (> 18 px)
    span_y = int(ys.max() - ys.min())
    assert span_y >= 18
    # Natural flying-white: inside the bounding box of the stroke, there are un-inked white gaps!
    bbox = mask[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    fill_ratio = float(bbox.mean())
    assert 0.15 < fill_ratio < 0.90
    # Continuous filaments: horizontal neighbor continuity is high (not isolated 1px dots)
    horiz_pairs = np.logical_and(bbox[:, :-1], bbox[:, 1:]).sum()
    assert horiz_pairs > 0.65 * bbox.sum()


def test_langhao_tip_convergence_and_tilt_side_brush():
    w, h = 256, 256
    pts = [(0.1, 0.5, 0.08), (0.5, 0.5, 0.95), (0.9, 0.5, 0.08)]
    rich = densify_rich_stroke(pts, max_step_px=2.0, w=w, h=h, base_size_px=28.0, taper=False)
    p_buf, _, _ = render_ink_stroke_buffers(w, h, "langhao", rich, seed=7)
    # Middle heavy-pressure band is significantly wider than start/end light-pressure tips
    left_band = p_buf[:, 24:44] > 0.05
    mid_band = p_buf[:, 118:138] > 0.05
    assert mid_band.any(axis=1).sum() > left_band.any(axis=1).sum() * 1.8

    # Side-brush tilt test
    rich_up = densify_rich_stroke([(0.5, 0.2, 0.8), (0.5, 0.8, 0.8)], max_step_px=2.0, w=w, h=h, tilt=[[0.95, 0.0], [0.95, 0.0]], base_size_px=22.0)
    rich_flat = densify_rich_stroke([(0.5, 0.2, 0.8), (0.5, 0.8, 0.8)], max_step_px=2.0, w=w, h=h, tilt=[[0.0, 0.0], [0.0, 0.0]], base_size_px=22.0)
    p_tilt, _, _ = render_ink_stroke_buffers(w, h, "yanghao", rich_up, seed=9)
    p_flat, _, _ = render_ink_stroke_buffers(w, h, "yanghao", rich_flat, seed=9)
    w_tilt = np.where(p_tilt.any(axis=0))[0]
    w_flat = np.where(p_flat.any(axis=0))[0]
    assert (w_tilt.max() - w_tilt.min()) > (w_flat.max() - w_flat.min())


def test_all_four_core_ink_brushes_via_daemon(tmp_path):
    client = TestClient(app)
    sid = "ink_brushes_4"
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
    for idx, bname in enumerate(["langhao", "yanghao", "jianhao", "kubi"]):
        y = 0.2 + idx * 0.2
        resp = client.post(f"/sessions/{sid}/stroke", json={
            "brush": bname,
            "points": [[0.15, y, 0.2], [0.5, y + 0.04, 0.9], [0.85, y, 0.1]],
            "size_px": 22.0,
        })
        assert resp.status_code == 200
        assert resp.json()["ok"] is True
        assert resp.json()["strokes"] == 1
