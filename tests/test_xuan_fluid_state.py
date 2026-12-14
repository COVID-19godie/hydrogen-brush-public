"""Tests for Step 3: PyTorch MPS Xuan paper fluid state, 3 paper types, and dry()."""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from engine.daemon import app
from engine.xuan_physics import XuanFluidState


def _dot_buffers(h: int, w: int, cy: int, cx: int, rad: int, p_val: float, w_val: float):
    yy, xx = np.ogrid[:h, :w]
    mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= rad ** 2
    p = np.zeros((h, w), dtype=np.float32)
    wat = np.zeros((h, w), dtype=np.float32)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    p[mask] = p_val
    wat[mask] = w_val
    rgb[mask] = [0.08, 0.08, 0.10]
    return p, wat, rgb


def test_three_xuan_papers_distinct_spread():
    h, w = 160, 160
    p0, w0, rgb0 = _dot_buffers(h, w, 80, 80, 10, 0.85, 0.90)
    areas = {}
    for pt in ("raw_xuan", "semi_sized_xuan", "sized_xuan"):
        st = XuanFluidState(h, w, paper_type=pt)
        st.deposit_and_step(p0, w0, rgb0)
        rgba = st.to_rgba8()
        areas[pt] = int((rgba[:, :, 3] > 6).sum())
    assert areas["raw_xuan"] > areas["semi_sized_xuan"] > areas["sized_xuan"]


def test_wet_on_wet_water_breaks_ink_and_dry():
    h, w = 160, 160
    st = XuanFluidState(h, w, paper_type="raw_xuan")
    # 1. Heavy ink stroke
    p1, w1, rgb1 = _dot_buffers(h, w, 80, 80, 14, 0.90, 0.70)
    st.deposit_and_step(p1, w1, rgb1, steps=6)
    s_wet = st.state_summary()
    assert s_wet["mean_water"] > 0.0
    assert s_wet["dryness"] < 1.0

    # 2. Water-breaks-ink: pure water drop on wet ink reduces peak mobile density
    p_mob_before = float(st.P_mob.max().item())
    p_wat, w_wat, rgb_wat = _dot_buffers(h, w, 80, 80, 8, 0.0, 0.95)
    st.deposit_and_step(p_wat, w_wat, rgb_wat, steps=4)
    p_mob_after = float(st.P_mob.max().item())
    assert p_mob_after < p_mob_before

    # 3. Physical dry(seconds=120) evaporates water & settles pigment
    s_dry = st.dry(seconds=120.0)
    assert s_dry["mean_water"] < s_wet["mean_water"] * 0.15
    assert s_dry["dryness"] > 0.95
    assert s_dry["deposited_area"] > 0


def test_semi_sized_xuan_daemon_end_to_end(tmp_path):
    client = TestClient(app)
    sid = "semi_xuan_e2e"
    r = client.post("/sessions/init", json={
        "session_id": sid,
        "ai_name": "codex",
        "style": "chinese_ink",
        "paper_style": "semi_sized_xuan",
        "width": 256,
        "height": 256,
        "out_dir": str(tmp_path / sid),
    })
    assert r.status_code == 200
    r1 = client.post(f"/sessions/{sid}/stroke", json={
        "brush": "yanghao",
        "points": [[0.2, 0.5, 0.3], [0.5, 0.5, 0.9], [0.8, 0.5, 0.2]],
        "ink": [0.9, 0.5, 0.2],
        "water": [0.8, 0.7, 0.5],
        "size_px": 24.0,
    })
    assert r1.status_code == 200
    r2 = client.post(f"/sessions/{sid}/dry", json={"seconds": 45.0})
    assert r2.status_code == 200
    data = r2.json()
    assert data["ok"] is True
    assert "midground" in data["layers"]
    assert data["layers"]["midground"]["paper_type"] == "semi_sized_xuan"
