from __future__ import annotations

import numpy as np

from engine.mypaint_canvas import MyPaintCanvas
from engine.xuan_physics import build_xuan_paper_maps, simulate_xuan_ink_diffusion


def test_raw_vs_sized_xuan_permeability_and_diffusion():
    raw_maps = build_xuan_paper_maps(128, 128, paper_type="raw_xuan", seed=42)
    sized_maps = build_xuan_paper_maps(128, 128, paper_type="sized_xuan", seed=42)
    assert float(raw_maps["permeability"].mean()) > float(sized_maps["permeability"].mean()) * 2.0

    # Circular ink drop in center
    yy, xx = np.mgrid[0:128, 0:128]
    drop = (((xx - 64) ** 2 + (yy - 64) ** 2) <= 14 ** 2).astype(np.float32) * 0.85
    water = np.clip(drop * 1.35, 0.0, 1.0)

    sim_raw = simulate_xuan_ink_diffusion(drop, water, paper_type="raw_xuan", paper_maps=raw_maps)
    sim_sized = simulate_xuan_ink_diffusion(drop, water, paper_type="sized_xuan", paper_maps=sized_maps)

    raw_spread = float(np.count_nonzero(sim_raw["effective_alpha"] > 0.05))
    sized_spread = float(np.count_nonzero(sim_sized["effective_alpha"] > 0.05))

    # Raw Xuan must bleed significantly wider than Sized Xuan
    assert raw_spread > sized_spread * 1.25
    assert sim_raw["halo_ratio"] >= sim_sized["halo_ratio"]


def test_chinese_ink_brushes_and_xuan_diffuse():
    canvas = MyPaintCanvas(width=256, height=256, style="chinese_ink")
    assert canvas.paper_style == "raw_xuan"
    assert canvas._xuan_maps is not None

    for btype in ("langhao", "feibai_dry", "yanghao_wash", "sumi_pen_brush", "sumi_wet"):
        canvas.draw_brush_strokes(
            layer="mid_ink",
            stage="ink",
            brush_type=btype,
            strokes=[{"points": [[0.15, 0.25, 0.7], [0.45, 0.35, 0.9], [0.75, 0.28, 0.4]]}],
            color=[28, 30, 32],
            size_px=12.0,
            opacity=0.85,
        )

    res = canvas.xuan_diffuse(layer="mid_ink", paper_type="raw_xuan")
    assert res["paper_type"] == "raw_xuan"
    assert res["halo_ratio"] >= 1.0

    # Switch to sized_xuan and test ink_wash
    canvas.set_paper_style("sized_xuan")
    assert canvas.paper_style == "sized_xuan"
    canvas.ink_wash(
        layer="far_wash",
        color=[70, 74, 78],
        points=[[0.2, 0.5], [0.8, 0.5], [0.75, 0.85], [0.25, 0.85]],
        opacity=0.45,
    )
    rendered = np.array(canvas.render(include_guides=False))
    assert rendered.shape == (256, 256, 3)
    assert rendered.std() > 5.0
    canvas.close()


def test_daemon_init_and_paper_switch(tmp_path):
    from fastapi.testclient import TestClient
    from engine.cli_parser import build_parser
    from engine.daemon import app

    parser = build_parser()
    init_args = parser.parse_args(["--ai", "test", "init", "--paper", "raw_xuan"])
    assert init_args.paper_style == "raw_xuan"
    paper_args = parser.parse_args(["--ai", "test", "paper", "sized_xuan", "--grain", "0.25"])
    assert paper_args.paper_style == "sized_xuan"
    assert paper_args.grain == 0.25

    client = TestClient(app)
    out_dir = tmp_path / "xuan_sess"
    r_init = client.post(
        "/sessions/init",
        json={
            "session_id": "xuan_sess_test",
            "out_dir": str(out_dir),
            "ai_name": "test",
            "width": 128,
            "height": 128,
            "paper_style": "raw_xuan",
        },
    )
    assert r_init.status_code == 200, r_init.text
    assert r_init.json()["paper_style"] == "raw_xuan"

    r_paper = client.post(
        "/sessions/xuan_sess_test/paper",
        json={"paper_style": "sized_xuan", "grain": 0.22},
    )
    assert r_paper.status_code == 200, r_paper.text
    data = r_paper.json()
    assert data["paper_style"] == "sized_xuan"
    assert abs(data["grain"] - 0.22) < 1e-6

    r_bad = client.post(
        "/sessions/xuan_sess_test/paper",
        json={"paper_style": "unknown_paper"},
    )
    assert r_bad.status_code == 400

    client.post("/sessions/xuan_sess_test/close")
