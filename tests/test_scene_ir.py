"""Tests for SceneIR, sub-pixel Curve, Gradient Mesh (scatter, coons, deformable coons, adaptive), and 4x consistency."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.mypaint_canvas import MyPaintCanvas
from engine.scene_ir import SceneIR, fit_gradient_mesh


def test_subpixel_curve_and_variable_width() -> None:
    canvas = MyPaintCanvas(width=128, height=128)
    res = canvas.draw_curve(
        layer="glasses",
        stage="detail",
        path={"cubic": {"x0": 0.1, "y0": 0.5, "x1": 0.35, "y1": 0.2, "x2": 0.65, "y2": 0.8, "x3": 0.9, "y3": 0.5}},
        width=[0.55, 1.6, 0.55],
        color=["#C8B6A2", "#FFFFFF"],
        opacity=[0.65, 0.95],
        feather=0.45,
        node_id="cv_test",
    )
    assert res["ok"] is True
    assert res["changed_pixels"] > 0
    assert len(canvas.scene_ir.nodes) == 1
    assert canvas.scene_ir.nodes[0]["id"] == "cv_test"


def test_gradient_mesh_scatter_and_coons_counts() -> None:
    canvas = MyPaintCanvas(width=128, height=128)
    r1 = canvas.draw_gradient_mesh(
        layer="skin",
        stage="underpaint",
        mesh_mode="scatter",
        control_points=[
            [0.25, 0.25, "#BD896F"],
            [0.50, 0.25, "#F8D7C7"],
            [0.75, 0.30, "#A16D51"],
            [0.50, 0.55, "#D9A88F"],
        ],
        region_poly=[[0.15, 0.15], [0.85, 0.15], [0.85, 0.65], [0.15, 0.65]],
        feather=0.03,
        node_id="gm_forehead",
    )
    assert r1["ok"] is True
    assert r1["control_points"] == 4
    assert r1["changed_pixels"] > 0

    r2 = canvas.draw_gradient_mesh(
        layer="bg_panel",
        stage="underpaint",
        mesh_mode="coons",
        control_points=[
            ["#101018", "#303048", "#404060"],
            ["#202030", "#505070", "#606090"],
        ],
        region_poly=[[0.0, 0.7], [1.0, 0.7], [1.0, 1.0], [0.0, 1.0]],
        feather=0.01,
        node_id="gm_coons",
    )
    assert r2["ok"] is True
    assert r2["rows"] == 2
    assert r2["cols"] == 3
    assert r2["control_points"] == 6
    assert r2["changed_pixels"] > 0


def test_regular_coons_grid_rejects_excessive_density() -> None:
    canvas = MyPaintCanvas(width=128, height=128)
    huge_grid = [["#808080" for _ in range(20)] for _ in range(20)]  # 400 > 256
    with pytest.raises(ValueError, match="exceeds limit"):
        canvas.draw_gradient_mesh(
            layer="skin",
            mesh_mode="coons",
            control_points=huge_grid,
        )


def test_deformable_coons_patch() -> None:
    canvas = MyPaintCanvas(width=128, height=128)
    deformed_grid = [
        [[0.20, 0.20, "#302018"], [0.50, 0.12, "#805844"], [0.80, 0.20, "#302018"]],
        [[0.15, 0.50, "#604030"], [0.50, 0.45, "#F0C8B0"], [0.85, 0.50, "#604030"]],
        [[0.25, 0.80, "#201814"], [0.50, 0.88, "#A07058"], [0.75, 0.80, "#201814"]],
    ]
    res = canvas.draw_gradient_mesh(
        layer="nose",
        mesh_mode="coons",
        control_points=deformed_grid,
        region_poly=[[0.15, 0.12], [0.85, 0.12], [0.85, 0.88], [0.15, 0.88]],
        feather=0.02,
        node_id="gm_deform",
    )
    assert res["ok"] is True
    assert res["rows"] == 3 and res["cols"] == 3 and res["control_points"] == 9
    assert res["changed_pixels"] > 0


def test_adaptive_mesh_fitting_and_rendering() -> None:
    h, w = 128, 128
    ref = np.full((h, w, 3), 210, dtype=np.uint8)
    # Sharp diagonal feature + bright highlight circle
    cv2.circle(ref, (64, 64), 24, (60, 45, 40), -1)
    cv2.circle(ref, (56, 56), 6, (250, 240, 230), -1)

    fitted = fit_gradient_mesh(ref, max_points=48, min_spacing_px=6, mode="adaptive")
    assert fitted["mesh_mode"] == "adaptive"
    assert 3 <= fitted["count"] <= 48

    canvas = MyPaintCanvas(width=w, height=h)
    res = canvas.draw_gradient_mesh(
        layer="skin",
        mesh_mode="adaptive",
        control_points=fitted["control_points"],
        node_id="gm_adaptive",
    )
    assert res["ok"] is True
    assert res["changed_pixels"] > 0


def test_4x_rerender_consistency(tmp_path: Path) -> None:
    w, h = 120, 140
    canvas = MyPaintCanvas(width=w, height=h)
    canvas.draw_gradient_mesh(
        layer="skin",
        mesh_mode="coons",
        control_points=[
            ["#BD896F", "#F8D7C7", "#A16D51"],
            ["#9A6A52", "#E4B8A0", "#7D523E"],
            ["#6E4836", "#B0826B", "#523426"],
        ],
        region_poly=[[0.15, 0.15], [0.85, 0.15], [0.85, 0.85], [0.15, 0.85]],
        feather=0.025,
        node_id="gm_coons",
    )
    canvas.draw_gradient_mesh(
        layer="detail_mesh",
        mesh_mode="adaptive",
        control_points=[
            [0.2, 0.2, "#403028"],
            [0.8, 0.2, "#E0B8A0"],
            [0.5, 0.5, "#F8D8C8"],
            [0.2, 0.8, "#604838"],
            [0.8, 0.8, "#907060"],
        ],
        node_id="gm_adapt",
    )
    canvas.draw_curve(
        layer="detail",
        path=[[0.2, 0.5], [0.8, 0.5]],
        width=1.2,
        color="#222222",
        node_id="cv_1",
    )
    scene_file = tmp_path / "scene.json"
    canvas.scene_ir.save(scene_file)
    loaded = SceneIR.load(scene_file)

    layers_1x = loaded.render_all(scale=1.0)
    layers_4x = loaded.render_all(scale=4.0)

    for lname in ("skin", "detail_mesh"):
        img_1x = layers_1x[lname][:, :, :3].astype(np.float32)
        img_4x_down = cv2.resize(layers_4x[lname][:, :, :3], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        mae = float(np.mean(np.abs(img_1x - img_4x_down)))
        assert mae < 1.2, f"4x vs 1x MAE too high on {lname}: {mae}"


def test_gaussian_splat_render_and_scale_consistency(tmp_path: Path) -> None:
    from engine.scene_ir import SceneIR

    ir = SceneIR(width=200, height=200)
    ir.add_or_update_node({
        "id": "gs_single",
        "type": "gaussian_splat",
        "layer": "paint",
        "center": [0.4, 0.35],
        "radius": [0.12, 0.05],
        "rotation": 32.0,
        "color": "#DDA68F",
        "opacity": 0.75,
    })
    ir.add_or_update_node({
        "id": "gs_batch",
        "type": "gaussian_splat",
        "layer": "paint",
        "splats": [
            [0.65, 0.55, 0.08, 0.03, 120.0, "#382F29", 0.80],
            [0.50, 0.70, 0.04, 0.04, 0.0, "#A99B91", 0.65],
        ],
    })
    scene_file = tmp_path / "scene.json"
    ir.save(scene_file)
    reloaded = SceneIR.load(scene_file)
    layers_1x = reloaded.render_all(scale=1.0)
    layers_4x = reloaded.render_all(scale=4.0)
    assert "paint" in layers_1x and "paint" in layers_4x
    buf1 = layers_1x["paint"]
    buf4 = layers_4x["paint"]
    assert buf1.shape == (200, 200, 4)
    assert buf4.shape == (800, 800, 4)
    assert int(buf1[:, :, 3].max()) > 150

    down4 = cv2.resize(buf4, (200, 200), interpolation=cv2.INTER_AREA)
    mae = float(np.mean(np.abs(buf1.astype(np.float32) - down4.astype(np.float32))))
    assert mae < 0.5, f"Gaussian 4x vs 1x MAE too high: {mae}"


def test_fit_gaussian_splats_reduces_error_and_replays() -> None:
    from engine.scene_ir import SceneIR, fit_gaussian_splats

    w, h = 160, 160
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    ref = np.full((h, w, 3), 245.0, dtype=np.float32)
    # Smooth gradient + dark rotated ellipse feature
    ref[:, :, 0] -= 40.0 * (xs / w)
    ref[:, :, 1] -= 55.0 * (ys / h)
    d2 = ((xs - 80.0) / 28.0) ** 2 + ((ys - 72.0) / 10.0) ** 2
    mask = np.exp(-0.5 * d2)
    ref = ref * (1.0 - mask[:, :, None]) + np.array([55.0, 40.0, 35.0]) * mask[:, :, None]
    ref_u8 = np.clip(np.rint(ref), 0, 255).astype(np.uint8)

    res = fit_gaussian_splats(ref_u8, max_splats=40, min_radius_px=1.5, refine_steps=2)
    assert 1 <= res["count"] <= 40
    assert res["mae"] < 6.0, f"Expected low MAE after 40 splats, got {res['mae']}"

    # Replay via SceneIR without ref
    ir = SceneIR(width=w, height=h)
    ir.add_or_update_node({"id": "gs_fit", "type": "gaussian_splat", "layer": "paint", "splats": res["splats"]})
    comp = np.full((h, w, 3), 255, dtype=np.uint8)
    layer = ir.render_all(scale=1.0)["paint"]
    sa = layer[:, :, 3:4].astype(np.float32) / 255.0
    comp = np.clip(np.rint(layer[:, :, :3].astype(np.float32) * sa + comp.astype(np.float32) * (1.0 - sa)), 0, 255).astype(np.uint8)
    replay_diff = float(np.mean(np.abs(comp.astype(np.float32) - res["rendered_rgb"].astype(np.float32))))
    assert replay_diff < 1.5, f"Replay vs optimizer rendered_rgb mismatch: {replay_diff}"


def test_refine_gaussian_splats_and_mesh_color_optimization() -> None:
    from engine.scene_ir import fit_gaussian_splats, fit_gradient_mesh, optimize_adaptive_mesh_colors, refine_gaussian_splats

    w, h = 140, 140
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    ref = np.full((h, w, 3), 240.0, dtype=np.float32)
    ref[:, :, 0] -= 60.0 * (xs / w)
    d2 = ((xs - 70.0) / 22.0) ** 2 + ((ys - 65.0) / 14.0) ** 2
    mask = np.exp(-0.5 * d2)
    ref = ref * (1.0 - mask[:, :, None]) + np.array([45.0, 35.0, 30.0]) * mask[:, :, None]
    ref_u8 = np.clip(np.rint(ref), 0, 255).astype(np.uint8)

    gm = fit_gradient_mesh(ref_u8, max_points=30, min_spacing_px=10, mode="adaptive")
    gm_opt = optimize_adaptive_mesh_colors(ref_u8, gm["control_points"], iterations=4)
    assert gm_opt["mae"] <= gm["mae"] + 0.5

    gs = fit_gaussian_splats(ref_u8, base_rgb=gm_opt["mesh_rgb"], max_splats=40, min_radius_px=1.4)
    refined = refine_gaussian_splats(
        ref_u8, gs["splats"], base_rgb=gm_opt["mesh_rgb"], iterations=4, prune_ratio=0.1
    )
    assert refined["pruned"] >= 1
    assert refined["count"] < gs["count"]
    assert refined["mae"] <= gs["mae"] + 0.3


def test_fiber_trace_and_texture_field_replay(tmp_path: Path) -> None:
    from engine.scene_ir import SceneIR, fit_fiber_trace, fit_texture_field

    w, h = 140, 140
    ref = np.full((h, w, 3), 210, dtype=np.uint8)
    # Draw crisp diagonal hair-like ridges
    cv2.line(ref, (30, 40), (95, 75), (40, 35, 30), 1)
    cv2.line(ref, (35, 55), (100, 90), (245, 240, 235), 1)
    base = np.full((h, w, 3), 210, dtype=np.uint8)

    ft = fit_fiber_trace(ref, base_rgb=base, max_fibers=15)
    assert ft["count"] >= 1
    assert ft["mae"] < float(np.mean(np.abs(ref.astype(np.float32) - base.astype(np.float32))))

    tf = fit_texture_field(ref, base_rgb=ft["rendered_rgb"])
    ir = SceneIR(w, h)
    ir.add_or_update_node({"id": "ft_1", "type": "fiber_trace", "layer": "detail", "fibers": ft["fibers"]})
    ir.add_or_update_node({"id": "tf_1", "type": "texture_field", "layer": "detail", **tf})
    sc_path = tmp_path / "scene_ft.json"
    ir.save(sc_path)
    reloaded = SceneIR.load(sc_path)
    layers_1x = reloaded.render_all(scale=1.0)
    layers_2x = reloaded.render_all(scale=2.0)
    assert "detail" in layers_1x and "detail" in layers_2x
    assert layers_2x["detail"].shape == (280, 280, 4)


def test_semantic_tagging_query_and_brush_group_edit(tmp_path: Path) -> None:
    from engine.mypaint_canvas import MyPaintCanvas
    from engine.scene_ir import SceneIR

    ir = SceneIR(width=120, height=120)
    ir.add_or_update_node({
        "id": "gs_all",
        "type": "gaussian_splat",
        "layer": "paint",
        "splats": [
            [0.25, 0.25, 0.08, 0.08, 0.0, "#808080", 0.9],
            [0.75, 0.75, 0.08, 0.08, 0.0, "#404040", 0.9],
        ],
    })
    top_mask = np.zeros((120, 120), dtype=np.float32)
    top_mask[:60, :] = 1.0
    bot_mask = 1.0 - top_mask
    split = ir.split_node_by_masks("gs_all", {"forehead": top_mask, "beard": bot_mask})
    assert split["split_into"] == {"gs_forehead": 1, "gs_beard": 1}

    summary = ir.query_summary()
    assert set(summary["regions"].keys()) == {"forehead", "beard"}
    assert summary["total_primitives"] == 2

    # Brighten only forehead
    ir.edit_region(tag="forehead", brightness=40.0)
    assert ir.nodes[0]["splats"][0][5] == "#A8A8A8"
    assert ir.nodes[1]["splats"][0][5] == "#404040"

    # Traditional brush_group tagging + replay on MyPaintCanvas
    canvas = MyPaintCanvas(120, 120)
    canvas.draw_brush_strokes(
        layer="midground", stage="detail", brush_type="calligraphy",
        strokes=[{"points": [[0.2, 0.2], [0.8, 0.2]]}],
        color=[30, 30, 30], size_px=4.0, opacity=0.9,
    )
    canvas.scene_ir.append_brush_op("midground", "forehead", "stroke", {
        "stage": "detail",
        "brush_type": "calligraphy",
        "strokes": [{"points": [[0.2, 0.2], [0.8, 0.2]]}],
        "color": [30, 30, 30],
        "size_px": 4.0,
        "opacity": 0.9,
    })
    before = np.asarray(canvas.render()).copy()
    res = canvas.edit_region(tag="forehead", brightness=120.0)
    assert res["needs_brush_replay"] == ["midground"]
    after = np.asarray(canvas.render())
    assert float(after.mean()) > float(before.mean()), "Brightening brush_group should lighten rendered canvas"

    del_res = canvas.edit_region(tag="forehead", delete=True)
    assert del_res["deleted"] == ["brush_midground_forehead"]
    assert float(np.asarray(canvas.render()).mean()) > float(after.mean()), "Deleting brush_group should clear its strokes"


def test_frequency_field_overlap_4x_and_cost_stats(tmp_path: Path) -> None:
    from engine.scene_ir import SceneIR, fit_frequency_field

    w, h = 128, 128
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    ref = np.full((h, w, 3), 160.0, dtype=np.float32)
    ref += (22.0 * np.sin(2.0 * np.pi * xs / 16.0) * np.cos(2.0 * np.pi * ys / 24.0))[:, :, None]
    ref_u8 = np.clip(np.rint(ref), 0, 255).astype(np.uint8)
    base_u8 = np.full((h, w, 3), 160, dtype=np.uint8)

    init_mae = float(np.mean(np.abs(ref_u8.astype(np.float32) - base_u8.astype(np.float32))))
    ff = fit_frequency_field(ref_u8, base_rgb=base_u8, max_coeffs=512, block_size=16, overlap=True, quant_step=2.0)
    assert 1 <= ff["count"] <= 512
    assert ff["mae"] < init_mae * 0.6, f"Expected strong residual reduction from {init_mae}, got {ff['mae']}"

    ir = SceneIR(w, h)
    ir.add_or_update_node({
        "id": "ff_1", "type": "frequency_field", "layer": "detail", "tags": ["skin_freq"],
        "blend_mode": "linear_light", "block_size": 16, "stride": 8, "quant_step": 2.0,
        "strength": 1.0, "overlap": True, "coefficients": ff["coefficients"],
    })
    sc_path = tmp_path / "scene_freq.json"
    ir.save(sc_path)
    reloaded = SceneIR.load(sc_path)
    comp1 = reloaded.render_composite(bg_color=(160, 160, 160), scale=1.0)
    comp4 = reloaded.render_composite(bg_color=(160, 160, 160), scale=4.0)
    down4 = cv2.resize(comp4, (w, h), interpolation=cv2.INTER_AREA)
    scale_diff = float(np.mean(np.abs(comp1.astype(np.float32) - down4.astype(np.float32))))
    assert scale_diff < 1.2, f"4x vs 1x continuous DCT mismatch: {scale_diff}"

    cost = reloaded.compute_cost_stats()
    assert cost["total_primitives"] == ff["count"]
    assert cost["gzip_bytes"] < cost["json_bytes"]


def test_auto_optimize_region_b_route() -> None:
    from engine.scene_ir import SceneIR, auto_optimize_region

    w, h = 128, 128
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    ref = np.full((h, w, 3), 220.0, dtype=np.float32)
    ref[:, :, 0] -= 70.0 * (xs / w)
    cv2.circle(ref, (64, 64), 24, (40.0, 60.0, 90.0), -1)
    ref_u8 = np.clip(np.rint(ref), 0, 255).astype(np.uint8)

    res = auto_optimize_region(ref_u8, budget=250, mode="hybrid", tag="subject")
    assert res["mae"] < 8.0
    ir = SceneIR(w, h)
    for n in res["nodes"]:
        ir.add_or_update_node(n)
    comp = ir.render_composite(scale=1.0)
    assert comp.shape == (h, w, 3)


def test_texture_dictionary_precipitation_and_cross_reuse(tmp_path: Path) -> None:
    from engine.scene_ir import (
        SceneIR,
        build_texture_dictionary,
        fit_texture_dict,
        load_texture_dictionary,
        save_texture_atom_to_dict,
    )

    dict_file = tmp_path / "test_dict.json"
    # Build dictionary from image A (synthetic diagonal foliage/hatch wave)
    ys, xs = np.mgrid[0:128, 0:128].astype(np.float32)
    img_a = np.full((128, 128, 3), 140.0, dtype=np.float32)
    img_a += (30.0 * np.sin(2.0 * np.pi * (xs + ys) / 14.0))[:, :, None]
    img_a_u8 = np.clip(np.rint(img_a), 0, 255).astype(np.uint8)
    b_res = build_texture_dictionary([img_a_u8], n_atoms=8, patch_size=16, samples_per_image=80, dict_path=dict_file)
    assert b_res["n_atoms"] == 8

    # Also precipitate a custom brush atom
    custom_patch = np.sin(np.linspace(0, 4 * np.pi, 16, dtype=np.float32))[None, :] * np.ones((16, 1), dtype=np.float32)
    s_res = save_texture_atom_to_dict(custom_patch, name="brush_hatch", tags=["foliage"], dict_path=dict_file)
    assert s_res["total_atoms"] == 9

    atoms = load_texture_dictionary(dict_file)
    assert len(atoms) == 9

    # Reuse on unseen 90-deg rotated image B
    img_b = np.full((128, 128, 3), 150.0, dtype=np.float32)
    img_b += (28.0 * np.sin(2.0 * np.pi * (xs - ys) / 14.0))[:, :, None]
    img_b_u8 = np.clip(np.rint(img_b), 0, 255).astype(np.uint8)
    base_b = np.full((128, 128, 3), 150, dtype=np.uint8)

    init_mae = float(np.mean(np.abs(img_b_u8.astype(np.float32) - base_b.astype(np.float32))))
    fitted = fit_texture_dict(img_b_u8, base_rgb=base_b, dict_atoms=atoms, max_stamps=120, stamp_size_px=16)
    assert fitted["count"] >= 1
    assert fitted["mae"] < init_mae * 0.90, f"Expected cross-photo reuse MAE drop from {init_mae}, got {fitted['mae']}"

    ir = SceneIR(128, 128)
    ir.add_or_update_node({"id": "ts_1", "type": "texture_stamp", "layer": "detail", "blend_mode": "linear_light", "stamps": fitted["stamps"]})
    comp = ir.render_composite(bg_color=(150, 150, 150), scale=1.0)
    assert comp.shape == (128, 128, 3)
