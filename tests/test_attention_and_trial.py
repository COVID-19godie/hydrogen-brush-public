"""Tests for Step 4: Minimal attention-saving outputs and isolated scratchpad."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from engine.daemon import app
from engine.daemon_state import _get_session


def test_minimal_init_and_stroke_payloads(tmp_path):
    client = TestClient(app)
    sid = "minimal_io_test"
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
    d = r.json()
    assert "summary" in d
    assert "生宣" in d["summary"]
    assert "presets" not in d
    assert "style_guide" not in d
    assert "layers" not in d

    r_st = client.post(f"/sessions/{sid}/stroke", json={
        "brush": "langhao",
        "points": [[0.1, 0.2, 0.3], [0.8, 0.8, 0.7]],
    })
    assert r_st.status_code == 200
    assert r_st.json() == {"ok": True, "strokes": 1}


def test_trial_scratchpad_isolation_and_clear(tmp_path):
    client = TestClient(app)
    sid = "scratch_test"
    r = client.post("/sessions/init", json={
        "session_id": sid,
        "ai_name": "codex",
        "style": "chinese_ink",
        "paper_style": "semi_sized_xuan",
        "width": 192,
        "height": 192,
        "out_dir": str(tmp_path / sid),
    })
    assert r.status_code == 200
    st = _get_session(sid)
    frames_before = len(st.canvas.timeline)
    trace_before = len(st.trace)

    # Scratch stroke inherits paper_style & draws without touching formal timeline/trace
    r_sc = client.post(f"/sessions/{sid}/trial_region", json={
        "action": "scratch",
        "brush": "kubi",
        "points": [[0.15, 0.5, 0.8], [0.85, 0.5, 0.6]],
    })
    assert r_sc.status_code == 200
    sc_data = r_sc.json()
    assert sc_data["ok"] is True
    assert sc_data["paper_style"] == "semi_sized_xuan"
    assert Path(sc_data["preview_path"]).is_file()
    assert len(st.canvas.timeline) == frames_before
    assert len(st.trace) == trace_before

    # Clear removes scratchpad
    r_clr = client.post(f"/sessions/{sid}/trial_region", json={"action": "clear"})
    assert r_clr.status_code == 200
    assert not Path(sc_data["preview_path"]).exists()
