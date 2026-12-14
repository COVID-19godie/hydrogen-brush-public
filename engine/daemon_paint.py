"""Drawing, shading, wash, smudge, selection, and script routes."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
import numpy as np

from engine.mypaint_canvas import BRUSH_PRESETS, OIL_PRESETS, STYLE_PRESETS, MyPaintCanvas
from engine.qa_metrics import append_qa_history, compute_canvas_qa, mask_to_norm_bbox
from engine.style_loader import get_style_guide_path, get_style_preset_compat, list_styles
from engine.timelapse import export_timelapse_mp4
from engine.daemon_schemas import *  # noqa: F403
import engine.daemon_state as state
from engine.daemon_state import (
    DEFAULT_SESSIONS_ROOT,
    MEMORY_ONLY_INTERMEDIATES,
    SessionState,
    _CRITIQUE_CHECKLIST,
    _cancel_daemon_shutdown,
    _compute_session_qa,
    _get_session,
    _maybe_push_preview,
    _preview_load_dict,
    _prune_idle_sessions,
    _record,
    _schedule_daemon_shutdown,
    _selection_snapshot,
    sessions_map,
)

router = APIRouter()
@router.post("/sessions/{sid}/guides")
def draw_guides(sid: str, req: GuidesReq) -> dict[str, Any]:
    st = _get_session(sid)
    n = st.canvas.draw_guides(req.guides, note=req.note)
    _record(st, "guides", req.model_dump())
    return {"session_id": sid, "guides_drawn": n}


@router.post("/sessions/{sid}/wash")
def draw_wash(sid: str, req: WashReq) -> dict[str, Any]:
    st = _get_session(sid)
    d = req.model_dump()
    tag = d.pop("tag", None)
    st.canvas.draw_wash_gradient(**d)
    eff_tag = st.canvas.infer_semantic_tag([[req.x0, req.y0], [req.x1, req.y1]], tag)
    st.canvas.scene_ir.append_brush_op(req.layer, eff_tag, "wash", d)
    _save_scene_ir(st)
    _record(st, "wash", req.model_dump())
    return {"session_id": sid, "layer": req.layer, "tag": eff_tag, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/stroke")
def draw_stroke(sid: str, req: StrokeReq) -> dict[str, Any]:
    st = _get_session(sid)
    resolved_brush = req.brush or req.brush_type
    strokes_list = list(req.strokes) if req.strokes is not None else []
    if not strokes_list and req.points:
        single_st: dict[str, Any] = {"points": req.points}
        for k in ("speed", "ink", "water", "tilt", "rotation", "width", "color"):
            val = getattr(req, k)
            if val is not None:
                single_st[k] = val
        strokes_list = [single_st]
    if not strokes_list:
        raise HTTPException(status_code=400, detail="Either 'strokes' or 'points' must be provided")
    # Propagate top-level rich controls into strokes that don't override them
    for s_item in strokes_list:
        for k in ("speed", "ink", "water", "tilt", "rotation", "width"):
            val = getattr(req, k)
            if val is not None and k not in s_item:
                s_item[k] = val
    top_color = req.color if (isinstance(req.color, list) and req.color and isinstance(req.color[0], int)) else None
    if isinstance(req.color, list) and req.color and isinstance(req.color[0], list):
        for s_item in strokes_list:
            s_item.setdefault("color", req.color)
    try:
        n = st.canvas.draw_brush_strokes(
            layer=req.layer,
            stage=req.stage,
            brush_type=resolved_brush,
            strokes=strokes_list,
            color=top_color,
            size_px=req.size_px,
            opacity=req.opacity,
            note=req.note,
            capture_every=req.capture_every,
            role=req.role,
            sketch=req.sketch,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    sample_pts = strokes_list[0].get("points") if strokes_list else None
    eff_tag = st.canvas.infer_semantic_tag(sample_pts, req.tag)
    st.canvas.scene_ir.append_brush_op(req.layer, eff_tag, "stroke", {
        "stage": req.stage,
        "brush_type": resolved_brush,
        "strokes": strokes_list,
        "color": top_color,
        "size_px": req.size_px,
        "opacity": req.opacity,
        "note": req.note,
        "capture_every": req.capture_every,
        "role": req.role,
        "sketch": req.sketch,
    })
    _save_scene_ir(st)
    _record(st, "stroke", req.model_dump())
    out: dict[str, Any] = {
        "ok": True,
        "strokes": n,
        "tag": eff_tag,
        "changed_pixels": getattr(st.canvas, "_last_changed_pixels", None),
    }
    if req.verbose:
        out["session_id"] = sid
        out["strokes_drawn"] = n
        out["frames"] = len(st.canvas.timeline)
    if warns := st.canvas.pop_brush_warnings():
        out["warnings"] = warns
    return out


@router.post("/sessions/{sid}/dry")
def dry_canvas(sid: str, req: DryReq) -> dict[str, Any]:
    st = _get_session(sid)
    res = st.canvas.dry_paper(seconds=req.seconds, layer=req.layer, note=req.note)
    _record(st, "dry", req.model_dump())
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/hatch")
def draw_hatch(sid: str, req: HatchReq) -> dict[str, Any]:
    st = _get_session(sid)
    d = req.model_dump()
    tag = d.pop("tag", None)
    n = st.canvas.draw_hatch(**d)
    eff_tag = st.canvas.infer_semantic_tag([[req.x + req.w * 0.5, req.y + req.h * 0.5]], tag)
    st.canvas.scene_ir.append_brush_op(req.layer, eff_tag, "hatch", d)
    _save_scene_ir(st)
    _record(st, "hatch", req.model_dump())
    out: dict[str, Any] = {
        "session_id": sid,
        "strokes_drawn": n,
        "tag": eff_tag,
        "changed_pixels": getattr(st.canvas, "_last_changed_pixels", None),
        "frames": len(st.canvas.timeline),
    }
    if warns := st.canvas.pop_brush_warnings():
        out["warnings"] = warns
    return out


@router.post("/sessions/{sid}/strands")
def draw_strands(sid: str, req: StrandsReq) -> dict[str, Any]:
    st = _get_session(sid)
    d = req.model_dump()
    tag = d.pop("tag", None)
    n = st.canvas.draw_strands(**d)
    eff_tag = st.canvas.infer_semantic_tag([[req.x0, req.y0], [req.x1, req.y1]], tag)
    st.canvas.scene_ir.append_brush_op(req.layer, eff_tag, "strands", d)
    _save_scene_ir(st)
    _record(st, "strands", req.model_dump())
    out: dict[str, Any] = {
        "session_id": sid,
        "strokes_drawn": n,
        "tag": eff_tag,
        "changed_pixels": getattr(st.canvas, "_last_changed_pixels", None),
        "frames": len(st.canvas.timeline),
    }
    if warns := st.canvas.pop_brush_warnings():
        out["warnings"] = warns
    return out


@router.post("/sessions/{sid}/dabs")
def draw_dabs(sid: str, req: DabsReq) -> dict[str, Any]:
    st = _get_session(sid)
    d = req.model_dump()
    tag = d.pop("tag", None)
    n = st.canvas.draw_dab_cluster(**d)
    eff_tag = st.canvas.infer_semantic_tag([[req.x + req.w * 0.5, req.y + req.h * 0.5]], tag)
    st.canvas.scene_ir.append_brush_op(req.layer, eff_tag, "dabs", d)
    _save_scene_ir(st)
    _record(st, "dabs", req.model_dump())
    out: dict[str, Any] = {
        "session_id": sid,
        "strokes_drawn": n,
        "tag": eff_tag,
        "changed_pixels": getattr(st.canvas, "_last_changed_pixels", None),
        "frames": len(st.canvas.timeline),
    }
    if warns := st.canvas.pop_brush_warnings():
        out["warnings"] = warns
    return out


@router.post("/sessions/{sid}/smudge")
def draw_smudge(sid: str, req: SmudgeReq) -> dict[str, Any]:
    st = _get_session(sid)
    n = st.canvas.draw_smudge(**req.model_dump())
    _record(st, "smudge", req.model_dump())
    return {"session_id": sid, "strokes_drawn": n, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/selection")
def manage_selection(sid: str, req: SelectionReq) -> dict[str, Any]:
    st = _get_session(sid)
    if req.action == "clear":
        res = st.canvas.clear_selection()
    elif req.action == "invert":
        res = st.canvas.invert_selection()
    elif req.action == "zone":
        res = st.canvas.set_selection_zone(name=req.shape, feather_px=req.feather_px)
    else:
        res = st.canvas.set_selection(
            points=req.points,
            shape=req.shape,
            x=req.x,
            y=req.y,
            w=req.w,
            h=req.h,
            smooth=req.smooth,
            feather_px=req.feather_px,
        )
    _record(st, "selection", req.model_dump())
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/palette")
def set_palette(sid: str, req: PaletteReq) -> dict[str, Any]:
    st = _get_session(sid)
    res = st.canvas.set_palette(**req.model_dump())
    _record(st, "palette", req.model_dump())
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/fill_shape")
def fill_shape(sid: str, req: FillShapeReq) -> dict[str, Any]:
    raise HTTPException(
        status_code=400,
        detail="fill_shape is disabled to prevent flat vector cutouts. Use directional brush strokes (`dabs` or `stroke`) instead.",
    )


@router.post("/sessions/{sid}/light_volume")
def light_volume(sid: str, req: LightVolumeReq) -> dict[str, Any]:
    raise HTTPException(
        status_code=400,
        detail="light_volume is disabled to prevent 3D plastic shading. Use /set_light + /shade_region or /shade_regions.",
    )


@router.post("/sessions/{sid}/mode")
def set_mode_ep(sid: str, req: ModeReq) -> dict[str, Any]:
    st = _get_session(sid)
    res = st.canvas.set_workflow_mode(req.mode, instruction=req.instruction)
    _record(st, "mode", req.model_dump())
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/set_light")
def set_light_ep(sid: str, req: SetLightReq) -> dict[str, Any]:
    st = _get_session(sid)
    res = st.canvas.set_light(**req.model_dump())
    _record(st, "set_light", req.model_dump())
    return {"session_id": sid, "light": res}


@router.post("/sessions/{sid}/shade_region")
def shade_region_ep(sid: str, req: ShadeRegionReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.shade_region(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "shade_region", req.model_dump())
    return {"session_id": sid, **res, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/shade_regions")
def shade_regions_ep(sid: str, req: ShadeRegionsReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.shade_regions(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "shade_regions", req.model_dump())
    return {"session_id": sid, **res, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/glow")
def glow_ep(sid: str, req: GlowReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.apply_glow(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "glow", req.model_dump())
    return {"session_id": sid, **res, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/impasto")
def impasto(sid: str, req: ImpastoReq) -> dict[str, Any]:
    raise HTTPException(
        status_code=400,
        detail="impasto filter is disabled to prevent Sobel plastic emboss artifacts. Build texture with real `dry_brush` / `imp_details` strokes.",
    )


@router.post("/sessions/{sid}/watercolor_bleed")
def watercolor_bleed(sid: str, req: WatercolorBleedReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        st.canvas.apply_watercolor_bleed(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "watercolor_bleed", req.model_dump())
    return {"session_id": sid, "layer": req.layer, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/ink_wash")
def ink_wash(sid: str, req: InkWashReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        st.canvas.ink_wash(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "ink_wash", req.model_dump())
    return {"session_id": sid, "layer": req.layer, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/paper")
def set_paper(sid: str, req: PaperReq) -> dict[str, Any]:
    st = _get_session(sid)
    valid_papers = ("canvas", "watercolor", "raw_xuan", "semi_sized_xuan", "sized_xuan")
    if req.paper_style not in valid_papers:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown paper_style '{req.paper_style}'. Available: {list(valid_papers)}",
        )
    bg: tuple[int, int, int] | None = None
    if req.bg_color is not None:
        if len(req.bg_color) != 3:
            raise HTTPException(status_code=400, detail="bg_color must have 3 RGB integers")
        bg = (int(req.bg_color[0]), int(req.bg_color[1]), int(req.bg_color[2]))
    st.canvas.set_paper_style(paper_style=req.paper_style, grain=req.grain, bg_color=bg)
    _record(st, "paper", req.model_dump())
    return {
        "session_id": sid,
        "paper_style": st.canvas.paper_style,
        "grain": st.canvas.grain,
        "bg_color": list(st.canvas.bg_color),
        "frames": len(st.canvas.timeline),
    }


@router.post("/sessions/{sid}/xuan_diffuse")
def xuan_diffuse(sid: str, req: XuanDiffuseReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.xuan_diffuse(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "xuan_diffuse", req.model_dump())
    return {"session_id": sid, "layer": req.layer, "frames": len(st.canvas.timeline), **res}




@router.post("/sessions/{sid}/paint_underlay")
def paint_underlay(sid: str, req: PaintUnderlayReq) -> dict[str, Any]:
    from engine.hybrid_painter import paint_layered_oil_underpainting

    st = _get_session(sid)
    if not st.canvas._ref_path:
        raise HTTPException(status_code=400, detail="No reference image loaded. Call `reference` first.")
    res = paint_layered_oil_underpainting(
        canvas=st.canvas,
        ref_path=st.canvas._ref_path,
        fg_ids=req.fg_ids,
        mid_ids=req.mid_ids,
        max_layers=req.max_layers,
        max_size=req.max_size,
        bg_brush=req.bg_brush,
        mid_brush=req.mid_brush,
        fg_brush=req.fg_brush,
    )
    _record(st, "paint_underlay", req.model_dump())
    return {"session_id": sid, "frames": len(st.canvas.timeline), **res}


@router.post("/sessions/{sid}/pt_paint")
def pt_paint(sid: str, req: PtPaintReq) -> dict[str, Any]:
    from engine.hybrid_painter import paint_pt_region

    st = _get_session(sid)
    if not st.canvas._ref_path:
        raise HTTPException(status_code=400, detail="No reference image loaded. Call `reference` first.")
    try:
        res = paint_pt_region(
            canvas=st.canvas,
            ref_path=st.canvas._ref_path,
            **req.model_dump(),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "pt_paint", req.model_dump())
    return {"session_id": sid, "frames": len(st.canvas.timeline), **res}


@router.post("/sessions/{sid}/sketch_underdrawing")
def sketch_underdrawing_ep(sid: str, req: SketchUnderdrawingReq) -> dict[str, Any]:
    from engine.hybrid_painter import sketch_underdrawing

    st = _get_session(sid)
    if not st.canvas._ref_path:
        raise HTTPException(status_code=400, detail="No reference image loaded. Call `reference` first.")
    res = sketch_underdrawing(
        canvas=st.canvas,
        ref_path=st.canvas._ref_path,
        **req.model_dump(),
    )
    _record(st, "sketch_underdrawing", req.model_dump())
    return {"session_id": sid, "frames": len(st.canvas.timeline), **res}


@router.post("/sessions/{sid}/paint_watercolor_wash")
def paint_watercolor_wash_ep(sid: str, req: WatercolorWashReq) -> dict[str, Any]:
    from engine.hybrid_painter import paint_watercolor_wash

    st = _get_session(sid)
    if not st.canvas._ref_path:
        raise HTTPException(status_code=400, detail="No reference image loaded. Call `reference` first.")
    res = paint_watercolor_wash(
        canvas=st.canvas,
        ref_path=st.canvas._ref_path,
        **req.model_dump(),
    )
    _record(st, "paint_watercolor_wash", req.model_dump())
    return {"session_id": sid, "frames": len(st.canvas.timeline), **res}


@router.post("/sessions/{sid}/mix")
def mix_pigments(sid: str, req: MixReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        rgb = st.canvas.mix_pigments(req.recipe)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"session_id": sid, "rgb": rgb, "recipe": req.recipe}




@router.post("/sessions/{sid}/batch_script")
def batch_script(sid: str, req: BatchScriptReq) -> dict[str, Any]:
    import hashlib
    import re

    st = _get_session(sid)
    undo_before = len(st.canvas._undo_stack)
    sel_before_mask = st.canvas.selection_mask.copy() if st.canvas.selection_mask is not None else None
    sel_before = _selection_snapshot(st.canvas)
    code_sha256 = hashlib.sha256(req.code.encode("utf-8")).hexdigest()[:16]
    seeds = sorted({int(m.group(1)) for m in re.finditer(r"seed\s*[:=]\s*(-?\d+)", req.code)})
    try:
        res = st.canvas.run_paint_script(req.code)
    except Exception as e:
        undo_delta = len(st.canvas._undo_stack) - undo_before
        if undo_delta > 0:
            st.canvas.undo(undo_delta)
        st.canvas.selection_mask = sel_before_mask
        _record(
            st,
            "batch_script",
            {
                "status": "rolled_back",
                "error": str(e),
                "lines": len(req.code.splitlines()),
                "code_sha256": code_sha256,
                "seeds": seeds,
                "selection_before": sel_before,
                "selection_after": _selection_snapshot(st.canvas),
                "undo_before": undo_before,
                "undo_after": len(st.canvas._undo_stack),
            },
        )
        raise HTTPException(status_code=400, detail=str(e))
    _record(
        st,
        "batch_script",
        {
            "status": "ok",
            "lines": len(req.code.splitlines()),
            "code_sha256": code_sha256,
            "seeds": seeds,
            "selection_before": sel_before,
            "selection_after": _selection_snapshot(st.canvas),
            "undo_before": undo_before,
            "undo_after": len(st.canvas._undo_stack),
            "result": res,
        },
    )
    return {"session_id": sid, **res}


def _save_scene_ir(st: SessionState) -> Path:
    scene_path = st.out_dir / "scene.json"
    st.canvas.scene_ir.save(scene_path)
    return scene_path


@router.post("/sessions/{sid}/curve")
def draw_curve_route(sid: str, req: CurveReq) -> dict[str, Any]:
    st = _get_session(sid)
    res = st.canvas.draw_curve(**req.model_dump())
    _save_scene_ir(st)
    _record(st, "curve", req.model_dump())
    return {"session_id": sid, **res, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/gradient_mesh")
def draw_gradient_mesh_route(sid: str, req: GradientMeshReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.draw_gradient_mesh(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _save_scene_ir(st)
    _record(st, "gradient_mesh", req.model_dump())
    return {"session_id": sid, **res, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/fit_gradient_mesh")
def fit_gradient_mesh_route(sid: str, req: FitGradientMeshReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.fit_gradient_mesh_from_ref(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if req.apply:
        _save_scene_ir(st)
    _record(st, "fit_gradient_mesh", req.model_dump())
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/gaussian_splat")
def draw_gaussian_splat_route(sid: str, req: GaussianSplatReq) -> dict[str, Any]:
    st = _get_session(sid)
    res = st.canvas.draw_gaussian_splat(**req.model_dump())
    _save_scene_ir(st)
    _record(st, "gaussian_splat", {"count": res.get("count", 0), "id": res.get("id")})
    return {"session_id": sid, **res, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/fit_gaussian_splats")
def fit_gaussian_splats_route(sid: str, req: FitGaussianSplatsReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.fit_gaussian_splats_from_ref(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if req.apply:
        _save_scene_ir(st)
    _record(st, "fit_gaussian_splats", {"max_splats": req.max_splats, "apply": req.apply, "count": res.get("count", 0), "mae": res.get("mae")})
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/refine_gaussian_splats")
def refine_gaussian_splats_route(sid: str, req: RefineGaussianSplatsReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.refine_gaussian_splats_from_ref(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if req.apply:
        _save_scene_ir(st)
    _record(st, "refine_gaussian_splats", {"iterations": req.iterations, "prune_ratio": req.prune_ratio, "mae": res.get("mae")})
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/fiber_trace")
def draw_fiber_trace_route(sid: str, req: FiberTraceReq) -> dict[str, Any]:
    st = _get_session(sid)
    res = st.canvas.draw_fiber_trace(**req.model_dump())
    _save_scene_ir(st)
    _record(st, "fiber_trace", {"count": res.get("count", 0), "id": res.get("id")})
    return {"session_id": sid, **res, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/fit_fiber_trace")
def fit_fiber_trace_route(sid: str, req: FitFiberTraceReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.fit_fiber_trace_from_ref(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if req.apply:
        _save_scene_ir(st)
    _record(st, "fit_fiber_trace", {"count": res.get("count", 0), "mae": res.get("mae")})
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/texture_field")
def draw_texture_field_route(sid: str, req: TextureFieldReq) -> dict[str, Any]:
    st = _get_session(sid)
    res = st.canvas.draw_texture_field(**req.model_dump())
    _save_scene_ir(st)
    _record(st, "texture_field", {"id": res.get("id")})
    return {"session_id": sid, **res, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/fit_texture_field")
def fit_texture_field_route(sid: str, req: FitTextureFieldReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.fit_texture_field_from_ref(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if req.apply:
        _save_scene_ir(st)
    _record(st, "fit_texture_field", {"amplitude": res.get("amplitude")})
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/query_scene")
def query_scene_route(sid: str, req: QuerySceneReq) -> dict[str, Any]:
    st = _get_session(sid)
    return {"session_id": sid, **st.canvas.query_scene(tag=req.tag, include_nodes=req.include_nodes)}


@router.post("/sessions/{sid}/edit_region")
def edit_region_route(sid: str, req: EditRegionReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.edit_region(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _save_scene_ir(st)
    _record(st, "edit_region", req.model_dump())
    return {"session_id": sid, **res, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/tag_scene")
def tag_scene_route(sid: str, req: TagSceneReq) -> dict[str, Any]:
    st = _get_session(sid)
    res = st.canvas.tag_scene(node_id=req.node_id)
    _save_scene_ir(st)
    _record(st, "tag_scene", req.model_dump())
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/frequency_field")
def draw_frequency_field_route(sid: str, req: FrequencyFieldReq) -> dict[str, Any]:
    st = _get_session(sid)
    res = st.canvas.draw_frequency_field(**req.model_dump())
    _save_scene_ir(st)
    _record(st, "frequency_field", {"count": res.get("count", 0), "id": res.get("id")})
    return {"session_id": sid, **res, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/fit_frequency_field")
def fit_frequency_field_route(sid: str, req: FitFrequencyFieldReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.fit_frequency_field_from_ref(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if req.apply:
        _save_scene_ir(st)
    _record(st, "fit_frequency_field", {"count": res.get("count", 0), "mae": res.get("mae")})
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/save_texture_atom")
def save_texture_atom_route(sid: str, req: SaveTextureAtomReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.save_texture_atom(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "save_texture_atom", {"name": req.name, "atom_id": res.get("atom_id")})
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/fit_texture_dict")
def fit_texture_dict_route(sid: str, req: FitTextureDictReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.fit_texture_dict_from_ref(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if req.apply:
        _save_scene_ir(st)
    _record(st, "fit_texture_dict", {"count": res.get("count", 0), "mae": res.get("mae")})
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/optimize_region")
def optimize_region_route(sid: str, req: OptimizeRegionReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.optimize_region_from_ref(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if req.apply:
        _save_scene_ir(st)
    _record(st, "optimize_region", {"budget": req.budget, "mode": req.mode, "tag": req.tag, "mae": res.get("mae")})
    return {"session_id": sid, **res, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/scene_cost")
def scene_cost_route(sid: str) -> dict[str, Any]:
    st = _get_session(sid)
    return {"session_id": sid, **st.canvas.scene_cost()}


@router.post("/sessions/{sid}/rerender_scene")
def rerender_scene_route(sid: str, req: RerenderSceneReq) -> dict[str, Any]:
    from PIL import Image
    from engine.scene_ir import _alpha_over_inplace

    st = _get_session(sid)
    scale = max(0.25, min(8.0, float(req.scale)))
    tw = max(1, int(round(st.canvas.width * scale)))
    th = max(1, int(round(st.canvas.height * scale)))
    layers = st.canvas.rerender_scene(scale=scale)
    comp = np.zeros((th, tw, 4), dtype=np.uint8)
    comp[:, :, :3] = np.asarray(st.canvas.bg_color, dtype=np.uint8)
    comp[:, :, 3] = 255
    for buf in layers.values():
        _alpha_over_inplace(comp, buf)
    out_p = Path(req.out_path) if req.out_path else (st.out_dir / f"rerender_{scale:g}x.png")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(comp[:, :, :3], mode="RGB").save(out_p)
    return {"session_id": sid, "ok": True, "scale": scale, "size": [tw, th], "out_path": str(out_p), "nodes": len(st.canvas.scene_ir.nodes)}



