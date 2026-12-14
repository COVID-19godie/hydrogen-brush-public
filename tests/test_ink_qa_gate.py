"""Tests for Step 5: 3-layer anti-laziness check & whitespace-preserving finish gate."""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from engine.daemon import app
from engine.daemon_state import _get_session
from engine.ink_qa import detect_completion_anomalies


def test_whitespace_xieyi_passes_without_blocking(tmp_path):
    client = TestClient(app)
    sid = "xieyi_whitespace"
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
    # Draw a single expressive orchid leaf stroke with large intentional whitespace
    r_st = client.post(f"/sessions/{sid}/stroke", json={
        "brush": "langhao",
        "points": [[0.15, 0.80, 0.25], [0.40, 0.50, 0.90], [0.75, 0.20, 0.08]],
        "size_px": 18.0,
    })
    assert r_st.status_code == 200
    # Should finish cleanly without being penalized for whitespace
    r_fin = client.post(f"/sessions/{sid}/finish", json={"title": "orchid_leaf", "close_session": True})
    assert r_fin.status_code == 200


def test_missing_subject_blocked_then_confirmed(tmp_path):
    client = TestClient(app)
    sid = "ref_missing_subject"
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
    st = _get_session(sid)

    # Synthetic reference with subjects in top-left AND bottom-right, whitespace elsewhere
    ref = np.full((256, 256, 3), 244, dtype=np.uint8)
    ref[20:60, 20:60] = 30     # top-left subject
    ref[190:235, 190:235] = 25 # bottom-right subject
    st.canvas._ref_rgb = ref

    # Artist only paints top-left, forgets bottom-right
    r_st = client.post(f"/sessions/{sid}/stroke", json={
        "brush": "langhao",
        "points": [[0.08, 0.15, 0.8], [0.22, 0.18, 0.8]],
        "size_px": 24.0,
    })
    assert r_st.status_code == 200

    # Layer 1 & 2: finish blocks and flags bottom-right missing subject
    r_fin1 = client.post(f"/sessions/{sid}/finish", json={"title": "incomplete", "close_session": False})
    assert r_fin1.status_code == 422
    detail = r_fin1.json()["detail"]
    assert detail["error"] == "review_required"
    assert any(a["reason"] == "missing_subject" and a["tile"][0] >= 2 and a["tile"][1] >= 2 for a in detail["anomaly_regions"])

    # Layer 3: Artist reviews and either paints or confirms with artistic justification
    r_fin2 = client.post(f"/sessions/{sid}/finish", json={
        "title": "confirmed",
        "confirm_review": "刻意省略右下角，强化留白构图",
        "close_session": True,
    })
    assert r_fin2.status_code == 200


def test_detect_completion_anomalies_unit():
    bg = (244, 238, 224)
    blank = np.full((128, 128, 3), bg, dtype=np.uint8)
    res_blank = detect_completion_anomalies(blank, bg_color=bg)
    assert not res_blank["ok"]
    assert res_blank["anomalies"][0]["reason"] == "near_blank"
