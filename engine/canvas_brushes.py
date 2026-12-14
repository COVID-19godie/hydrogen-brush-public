"""Brush, wash, guide, hatch, strand, dab, and smudge operations for MyPaintCanvas."""
from __future__ import annotations

import colorsys
import ctypes
import math
import random
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from engine.canvas_board import TimelineFrame
from engine.canvas_geometry import (
    BRUSH_PRESETS,
    _catmull_rom_spline,
    _clamp01,
    _densify_polyline,
    _sample_quad_bezier,
    densify_rich_stroke,
)
from engine.mypaint_bridge import (
    SETTING_ANTI_ALIASING,
    SETTING_COLOR_H,
    SETTING_COLOR_S,
    SETTING_COLOR_V,
    SETTING_DABS_PER_ACTUAL_RADIUS,
    SETTING_DABS_PER_BASIC_RADIUS,
    SETTING_ELLIPTICAL_DAB_RATIO,
    SETTING_HARDNESS,
    SETTING_OPAQUE,
    SETTING_RADIUS_LOGARITHMIC,
    _BRIDGE,
    _LIBMP,
)
from engine.ink_brush import (
    composite_ink_buffers_rgba,
    is_ink_bristle_brush,
    render_ink_stroke_buffers,
)
from engine.oil_bristles import tuft_paths
from engine.oil_engine import PRESETS as OIL_PRESETS
from engine.style_loader import get_engine_tuning


class BrushesMixin:
    def draw_guides(self, guides: list[dict[str, Any]], note: str = "") -> int:
        idx = self._find_idx("construction")
        if idx < 0:
            self.create_layer("construction")
            idx = self._find_idx("construction")
        self.guides_visible = True
        self.layers[idx].visible = True

        arr = self._layer_to_np(self.layers[idx].ptr)
        img = Image.fromarray(arr, mode="RGBA")
        draw = ImageDraw.Draw(img)
        w, h = self.width, self.height
        min_dim = min(w, h)

        for g in guides:
            gtype = g.get("type", "line")
            col = g.get("color") or ([255, 190, 60] if gtype == "horizon" else [70, 190, 245])
            rgba = (int(col[0]), int(col[1]), int(col[2]), 195)
            lw = max(2, int(round(0.0022 * min_dim)))
            if gtype == "horizon":
                y = _clamp01(g.get("y", 0.5)) * h
                self._dashed(draw, (0, y), (w, y), rgba, lw)
            elif gtype == "line":
                p0 = (_clamp01(g.get("x0", 0)) * w, _clamp01(g.get("y0", 0)) * h)
                p1 = (_clamp01(g.get("x1", 1)) * w, _clamp01(g.get("y1", 1)) * h)
                self._dashed(draw, p0, p1, rgba, lw)
            elif gtype == "rect":
                cx, cy = _clamp01(g.get("x", 0.5)) * w, _clamp01(g.get("y", 0.5)) * h
                rw, rh = _clamp01(g.get("w", 0.2)) * w, _clamp01(g.get("h", 0.2)) * h
                x0, y0, x1, y1 = cx - rw / 2, cy - rh / 2, cx + rw / 2, cy + rh / 2
                for a, b in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
                    self._dashed(draw, a, b, rgba, lw)
            elif gtype == "ellipse":
                cx, cy = _clamp01(g.get("x", 0.5)) * w, _clamp01(g.get("y", 0.5)) * h
                rw, rh = _clamp01(g.get("w", 0.2)) * w, _clamp01(g.get("h", 0.2)) * h
                draw.ellipse((cx - rw / 2, cy - rh / 2, cx + rw / 2, cy + rh / 2), outline=rgba, width=lw)
            elif gtype == "curve" and g.get("points"):
                c_pts = [(float(p[0]), float(p[1]), 1.0) for p in g["points"] if len(p) >= 2]
                if len(c_pts) >= 3:
                    c_pts = _catmull_rom_spline(c_pts, samples_per_seg=10)
                px_pts = [(px * w, py * h) for px, py, _ in c_pts]
                for k in range(len(px_pts) - 1):
                    self._dashed(draw, px_pts[k], px_pts[k + 1], rgba, lw, dash=8.0, gap=6.0)

        self._np_to_layer(self.layers[idx].ptr, np.array(img, dtype=np.uint8))
        self._mark_dirty(idx)
        self.capture_frame("construction", "construction", note or "绘制构图辅助线")
        return len(guides)

    def _dashed(self, draw: ImageDraw.ImageDraw, p0, p1, rgba, lw: int, dash=12.0, gap=8.0) -> None:
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        dist = math.hypot(dx, dy)
        if dist < 1:
            return
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(dist, pos + dash)
            draw.line([(p0[0] + ux * pos, p0[1] + uy * pos), (p0[0] + ux * end, p0[1] + uy * end)], fill=rgba, width=lw)
            pos += dash + gap

    def draw_wash_gradient(
        self,
        layer: str,
        stage: str,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color0: list[int],
        color1: list[int],
        alpha0: float = 1.0,
        alpha1: float = 1.0,
        radial: bool = False,
        note: str = "",
    ) -> None:
        idx = self._find_idx(layer)
        if idx < 0:
            self.create_layer(layer)
            idx = self._find_idx(layer)
        self._push_undo()

        h, w = self.height, self.width
        px0, py0 = _clamp01(x0) * w, _clamp01(y0) * h
        px1, py1 = _clamp01(x1) * w, _clamp01(y1) * h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        if radial:
            rad = max(1.0, math.hypot(px1 - px0, py1 - py0))
            t = np.clip(np.hypot(xx - px0, yy - py0) / rad, 0.0, 1.0)
        else:
            vx, vy = px1 - px0, py1 - py0
            denom = max(1.0, vx * vx + vy * vy)
            t = np.clip(((xx - px0) * vx + (yy - py0) * vy) / denom, 0.0, 1.0)

        c0 = np.array(color0[:3], dtype=np.float32)[None, None, :]
        c1 = np.array(color1[:3], dtype=np.float32)[None, None, :]
        rgb = np.clip((1.0 - t[..., None]) * c0 + t[..., None] * c1, 0, 255).astype(np.uint8)
        a = np.clip(((1.0 - t) * alpha0 + t * alpha1) * 255.0, 0, 255).astype(np.uint8)
        grad_rgba = np.dstack([rgb, a])

        cur = self._get_layer_rgba(self.layers[idx]).copy()
        # Alpha composite grad_rgba over cur
        ca = cur[:, :, 3:4].astype(np.float32) / 255.0
        ga = grad_rgba[:, :, 3:4].astype(np.float32) / 255.0
        if self.selection_mask is not None:
            ga = ga * self.selection_mask
        out_a = ga + ca * (1.0 - ga)
        safe_a = np.maximum(out_a, 1e-5)
        out_rgb = (grad_rgba[:, :, :3].astype(np.float32) * ga + cur[:, :, :3].astype(np.float32) * ca * (1.0 - ga)) / safe_a
        merged = np.dstack([np.clip(out_rgb, 0, 255), np.clip(out_a * 255.0, 0, 255)]).astype(np.uint8)
        self._np_to_layer(self.layers[idx].ptr, merged)
        self._mark_dirty(idx)
        self.capture_frame(stage, layer, note or "铺设水彩/墨色渐变底韵")

    def draw_brush_strokes(
        self,
        layer: str,
        stage: str,
        brush_type: str,
        strokes: list[dict[str, Any]],
        color: list[int] | None = None,
        size_px: float | None = None,
        opacity: float | None = None,
        note: str = "",
        capture_every: int = 6,
        role: str | None = None,
        sketch: bool = False,
    ) -> int:
        brush_type, size_px = self._resolve_brush(brush_type, size_px, role)
        if brush_type in OIL_PRESETS:
            return self._draw_oil(layer, stage, brush_type, strokes, color, size_px, opacity, note, capture_every)
        is_oil = brush_type == "oil_bristle"
        if is_oil:
            def has_paint(st):
                strength = st.get("opacity") if st.get("opacity") is not None else opacity
                return float(st.get("paint_load", 1.0)) > 0 and (strength is None or float(strength) > 0)

            if not any(map(has_paint, strokes)):
                return 0
        idx = self._find_idx(layer)
        if idx < 0:
            self.create_layer(layer)
            idx = self._find_idx(layer)
        self._push_undo()

        layer_ptr = self.layers[idx].ptr
        is_eraser = brush_type == "eraser"
        erase_tmp_ptr = _BRIDGE.mp_layer_create(self.width, self.height) if is_eraser else None
        target_ptr = erase_tmp_ptr if is_eraser else layer_ptr
        before_rgba = self._get_layer_rgba(self.layers[idx]).copy() if (self.selection_mask is not None or is_eraser) else None
        diff_before = before_rgba if before_rgba is not None else self._get_layer_rgba(self.layers[idx]).copy()
        brush_ptr = self._get_brush("blend_paint" if is_eraser else brush_type)
        base_rad = _LIBMP.mypaint_brush_get_base_value(brush_ptr, SETTING_RADIUS_LOGARITHMIC)
        base_op = _LIBMP.mypaint_brush_get_base_value(brush_ptr, SETTING_OPAQUE)
        base_hard = _LIBMP.mypaint_brush_get_base_value(brush_ptr, SETTING_HARDNESS)
        base_aa = _LIBMP.mypaint_brush_get_base_value(brush_ptr, SETTING_ANTI_ALIASING)
        base_dabs = _LIBMP.mypaint_brush_get_base_value(brush_ptr, SETTING_DABS_PER_BASIC_RADIUS)
        base_ratio = _LIBMP.mypaint_brush_get_base_value(brush_ptr, SETTING_ELLIPTICAL_DAB_RATIO)

        drawn = 0
        for s_idx, st in enumerate(strokes):
            if is_oil and not has_paint(st):
                continue
            col_raw = st.get("color") or color or [25, 25, 30]
            is_multi_col = isinstance(col_raw, (list, tuple)) and len(col_raw) > 0 and isinstance(col_raw[0], (list, tuple))
            first_col = col_raw[0] if is_multi_col else col_raw
            col = self._harmonize_color(first_col)
            h_v, s_v, v_v = colorsys.rgb_to_hsv(col[0] / 255.0, col[1] / 255.0, col[2] / 255.0)
            _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_COLOR_H, float(h_v))
            _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_COLOR_S, float(s_v))
            _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_COLOR_V, float(v_v))

            sz = st.get("size_px") if st.get("size_px") is not None else size_px
            if sz is not None:
                eff_sz = float(sz)
                rad_log = math.log(max(0.5, eff_sz * 0.5))
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_RADIUS_LOGARITHMIC, float(rad_log))
                # Prevent high-aspect-ratio elliptical brushes (e.g. calligraphy 5.46:1)
                # from collapsing below MyPaint's subpixel dab threshold at small sizes.
                if base_ratio > 1.05 and eff_sz < 4.5:
                    safe_ratio = max(1.0, min(float(base_ratio), eff_sz / 0.9))
                    _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_ELLIPTICAL_DAB_RATIO, float(safe_ratio))
                    if base_aa > 1.1 and eff_sz < 2.0:
                        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_ANTI_ALIASING, float(min(base_aa, 1.1)))
                        rad_log = math.log(max(0.65, eff_sz * 0.5))
                        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_RADIUS_LOGARITHMIC, float(rad_log))
                    elif base_aa > 1.6 and eff_sz < 3.5:
                        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_ANTI_ALIASING, float(min(base_aa, 1.6)))
                    else:
                        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_ANTI_ALIASING, float(base_aa))
                else:
                    _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_ELLIPTICAL_DAB_RATIO, float(base_ratio))
                    _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_ANTI_ALIASING, float(base_aa))
            else:
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_RADIUS_LOGARITHMIC, float(base_rad))
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_ELLIPTICAL_DAB_RATIO, float(base_ratio))
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_ANTI_ALIASING, float(base_aa))

            op = st.get("opacity") if st.get("opacity") is not None else opacity
            if op is not None:
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_OPAQUE, float(_clamp01(op)))
            else:
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_OPAQUE, float(base_op))

            # Anti-dot / style-specific tuning from style config.json or explicit overrides
            dabs_override = st.get("dabs_per_radius")
            hard_override = st.get("hardness")
            tuning = get_engine_tuning(self.style, brush_type)
            if dabs_override is not None:
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_DABS_PER_BASIC_RADIUS, float(dabs_override))
            elif "min_dabs_per_basic_radius" in tuning:
                _LIBMP.mypaint_brush_set_base_value(
                    brush_ptr, SETTING_DABS_PER_BASIC_RADIUS, float(max(base_dabs, tuning["min_dabs_per_basic_radius"]))
                )
            else:
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_DABS_PER_BASIC_RADIUS, float(base_dabs))

            if hard_override is not None:
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_HARDNESS, float(_clamp01(hard_override)))
            elif "max_hardness" in tuning:
                _LIBMP.mypaint_brush_set_base_value(
                    brush_ptr, SETTING_HARDNESS, float(min(base_hard, tuning["max_hardness"]))
                )
            else:
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_HARDNESS, float(base_hard))

            raw_pts: list[tuple[float, float, float]] = []
            if "bezier" in st and st["bezier"]:
                b = st["bezier"]
                raw_pts = _sample_quad_bezier(b["x0"], b["y0"], b["cx"], b["cy"], b["x1"], b["y1"])
            elif "points" in st and st["points"]:
                raw_pts = [
                    (float(p[0]), float(p[1]), _clamp01(p[2]) if len(p) > 2 else 0.85) for p in st["points"] if len(p) >= 2
                ]

            if not raw_pts:
                continue

            is_sketch = bool(st.get("sketch", sketch))
            passes = 3 if is_sketch else 1
            for p_idx in range(passes):
                if is_sketch:
                    scale_off = 0.0052 if stage == "sketch" else 0.0032
                    off_x = (p_idx - 1) * scale_off
                    off_y = ((p_idx % 2) - 0.5) * (scale_off * 0.9)
                    pass_pts = [(pt[0] + off_x, pt[1] + off_y, pt[2] * (0.68 if p_idx != 1 else 0.88)) for pt in raw_pts]
                    if len(pass_pts) >= 2 and p_idx != 1:
                        # Subtle artist-style exploratory overshoot at start/end
                        dx0, dy0 = pass_pts[1][0] - pass_pts[0][0], pass_pts[1][1] - pass_pts[0][1]
                        dx1, dy1 = pass_pts[-1][0] - pass_pts[-2][0], pass_pts[-1][1] - pass_pts[-2][1]
                        pass_pts[0] = (pass_pts[0][0] - dx0 * 0.08, pass_pts[0][1] - dy0 * 0.08, max(0.15, pass_pts[0][2] * 0.5))
                        pass_pts[-1] = (pass_pts[-1][0] + dx1 * 0.10, pass_pts[-1][1] + dy1 * 0.10, max(0.15, pass_pts[-1][2] * 0.5))
                    pass_op = (op if op is not None else base_op) * (0.58 if p_idx != 1 else 0.82)
                    _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_OPAQUE, float(_clamp01(pass_op)))
                else:
                    pass_pts = raw_pts

                default_org = 0.85 if (is_sketch or stage == "sketch") else 0.35
                use_ink_bristle = is_ink_bristle_brush(brush_type) and not is_eraser and not is_oil
                has_rich = any(
                    st.get(k) is not None for k in ("speed", "ink", "water", "rotation", "width")
                ) or isinstance(st.get("tilt"), (list, tuple)) or is_multi_col
                base_sz_px = max(1.0, float(sz)) if sz is not None else 2.0 * math.exp(base_rad)
                if use_ink_bristle:
                    ink_default = st.get("ink")
                    wat_default = st.get("water")
                    if ink_default is None and st.get("paint_load") is None:
                        ink_default = {"langhao": 0.90, "yanghao": 0.75, "jianhao": 0.82, "kubi": 0.65}.get(brush_type, 0.85)
                    if wat_default is None:
                        wat_default = {"langhao": 0.45, "yanghao": 0.75, "jianhao": 0.52, "kubi": 0.12}.get(brush_type, 0.45)
                    rich = densify_rich_stroke(
                        pass_pts,
                        max_step_px=2.5,
                        w=self.width,
                        h=self.height,
                        sharp=bool(st.get("sharp", False)),
                        taper=bool(st.get("taper", True)),
                        organic=float(st.get("organic", default_org)),
                        tilt=st.get("tilt"),
                        tilt_strength=float(st.get("tilt", 0.35)) if not isinstance(st.get("tilt"), (list, tuple)) else 0.35,
                        speed=st.get("speed"),
                        ink=ink_default,
                        water=wat_default,
                        rotation=st.get("rotation"),
                        width=st.get("width"),
                        color=col_raw if is_multi_col else col,
                        fallback_rgb=(int(col[0]), int(col[1]), int(col[2])),
                        base_size_px=base_sz_px,
                        seed=s_idx + drawn + p_idx * 17,
                        paint_load=float(st.get("paint_load", 1.0)),
                    )
                    grain_map = getattr(self, "_grain_map", None)
                    p_buf, w_buf, rgb_buf = render_ink_stroke_buffers(
                        self.width,
                        self.height,
                        brush_type,
                        rich,
                        grain=grain_map,
                        seed=int(st.get("seed", s_idx)) + drawn + p_idx * 17,
                    )
                    if hasattr(self, "apply_xuan_ink_stroke") and self.paper_style in ("raw_xuan", "semi_sized_xuan", "sized_xuan"):
                        self.apply_xuan_ink_stroke(idx, p_buf, w_buf, rgb_buf)
                    else:
                        cur_rgba = self._layer_to_np(target_ptr)
                        merged_rgba = composite_ink_buffers_rgba(cur_rgba, p_buf, w_buf, rgb_buf)
                        self._np_to_layer(target_ptr, merged_rgba)
                elif has_rich and not is_oil:
                    rich = densify_rich_stroke(
                        pass_pts,
                        max_step_px=3.0,
                        w=self.width,
                        h=self.height,
                        sharp=bool(st.get("sharp", False)),
                        taper=bool(st.get("taper", True)),
                        organic=float(st.get("organic", default_org)),
                        tilt=st.get("tilt"),
                        tilt_strength=float(st.get("tilt", 0.35)) if not isinstance(st.get("tilt"), (list, tuple)) else 0.35,
                        speed=st.get("speed"),
                        ink=st.get("ink"),
                        water=st.get("water"),
                        rotation=st.get("rotation"),
                        width=st.get("width"),
                        color=col_raw if is_multi_col else col,
                        fallback_rgb=(int(col[0]), int(col[1]), int(col[2])),
                        base_size_px=base_sz_px,
                        seed=s_idx + drawn + p_idx * 17,
                        paint_load=float(st.get("paint_load", 1.0)),
                    )
                    arr = rich["points_6"]
                    exp = rich["explicit"]
                    needs_chunked = exp["width"] or exp["ink"] or exp["water"] or exp["color"]
                    if needs_chunked and len(arr) > 1:
                        chunk_sz = max(4, min(12, len(arr) // 6 or 4))
                        base_op_eff = float(_clamp01(op)) if op is not None else float(base_op)
                        for c0 in range(0, len(arr), chunk_sz):
                            c1 = min(len(arr), c0 + chunk_sz + 1)
                            mid = min(len(arr) - 1, (c0 + c1) // 2)
                            if exp["width"]:
                                w_px = max(0.8, float(rich["width_px"][mid]))
                                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_RADIUS_LOGARITHMIC, float(math.log(w_px * 0.5)))
                            if exp["ink"] or exp["water"]:
                                ink_v = float(rich["ink"][mid])
                                wat_v = float(rich["water"][mid])
                                # Higher ink -> darker/more opaque; higher water -> softer/more translucent wash
                                op_eff = _clamp01(base_op_eff * (0.15 + 0.85 * ink_v) * (1.0 - 0.35 * wat_v))
                                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_OPAQUE, float(op_eff))
                            if exp["color"]:
                                rgb = rich["color_rgb"][mid]
                                ch, cs, cv = colorsys.rgb_to_hsv(float(rgb[0]) / 255.0, float(rgb[1]) / 255.0, float(rgb[2]) / 255.0)
                                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_COLOR_H, float(ch))
                                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_COLOR_S, float(cs))
                                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_COLOR_V, float(cv))
                            sub = np.ascontiguousarray(arr[c0:c1], dtype=np.float32)
                            _BRIDGE.mp_stroke_points(target_ptr, brush_ptr, sub.ctypes.data_as(ctypes.c_void_p), len(sub))
                    else:
                        _BRIDGE.mp_stroke_points(target_ptr, brush_ptr, arr.ctypes.data_as(ctypes.c_void_p), len(arr))
                else:
                    step_px = min(3.0, max(0.8, base_sz_px * 0.5))
                    arr = _densify_polyline(
                        pass_pts,
                        max_step_px=step_px,
                        w=self.width,
                        h=self.height,
                        sharp=bool(st.get("sharp", False)),
                        taper=bool(st.get("taper", True)),
                        organic=float(st.get("organic", default_org)),
                        tilt_strength=float(st.get("tilt", 0.35)),
                        seed=s_idx + drawn + p_idx * 17,
                        paint_load=1.0 if is_oil else float(st.get("paint_load", 1.0)),
                    )
                    if is_oil:
                        diameter = max(1., float(sz)) if sz is not None else 2 * math.exp(base_rad)
                        for width, value, path in tuft_paths(
                            arr, diameter, float(st.get("paint_load", 1.0)),
                            int(st.get("seed", s_idx)) + p_idx * 17, st.get("bristle_count")
                        ):
                            _LIBMP.mypaint_brush_set_base_value(
                                brush_ptr, SETTING_RADIUS_LOGARITHMIC, math.log(width * .5)
                            )
                            _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_COLOR_V, min(1., v_v * value))
                            _BRIDGE.mp_stroke_points(target_ptr, brush_ptr, path.ctypes.data_as(ctypes.c_void_p), len(path))
                    else:
                        _BRIDGE.mp_stroke_points(target_ptr, brush_ptr, arr.ctypes.data_as(ctypes.c_void_p), len(arr))
            drawn += 1

            if capture_every > 0 and (s_idx + 1) % capture_every == 0 and (s_idx + 1) < len(strokes):
                if is_eraser and before_rgba is not None and erase_tmp_ptr is not None:
                    mask_a = self._layer_to_np(erase_tmp_ptr)[:, :, 3].astype(np.float32) / 255.0
                    if self.selection_mask is not None:
                        mask_a = mask_a * self.selection_mask[:, :, 0]
                    out_rgba = before_rgba.copy()
                    out_rgba[:, :, 3] = np.clip(out_rgba[:, :, 3].astype(np.float32) * (1.0 - mask_a), 0, 255).astype(np.uint8)
                    self._np_to_layer(layer_ptr, out_rgba)
                self._mark_dirty(idx)
                if not is_eraser and before_rgba is not None:
                    self._apply_selection(idx, before_rgba)
                self.capture_frame(stage, layer, note)

        if is_eraser and before_rgba is not None and erase_tmp_ptr is not None:
            mask_a = self._layer_to_np(erase_tmp_ptr)[:, :, 3].astype(np.float32) / 255.0
            if self.selection_mask is not None:
                mask_a = mask_a * self.selection_mask[:, :, 0]
            out_rgba = before_rgba.copy()
            out_rgba[:, :, 3] = np.clip(out_rgba[:, :, 3].astype(np.float32) * (1.0 - mask_a), 0, 255).astype(np.uint8)
            self._np_to_layer(layer_ptr, out_rgba)
            if self.layers[idx].oil is not None:
                self.layers[idx].oil[:, :, 0] *= 1.0 - mask_a
                self.layers[idx].oil[out_rgba[:, :, 3] == 0] = 0
            _BRIDGE.mp_layer_destroy(erase_tmp_ptr)
        self._mark_dirty(idx)
        if not is_eraser and before_rgba is not None:
            self._apply_selection(idx, before_rgba)

        # Restore preset defaults so next call starts clean
        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_RADIUS_LOGARITHMIC, float(base_rad))
        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_OPAQUE, float(base_op))
        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_HARDNESS, float(base_hard))
        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_ANTI_ALIASING, float(base_aa))
        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_DABS_PER_BASIC_RADIUS, float(base_dabs))
        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_ELLIPTICAL_DAB_RATIO, float(base_ratio))
        after_rgba = self._get_layer_rgba(self.layers[idx])
        changed_pixels = int(np.sum(np.any(after_rgba != diff_before, axis=-1)))
        self._last_changed_pixels = changed_pixels
        if drawn > 0 and changed_pixels == 0 and hasattr(self, "_brush_warnings"):
            self._brush_warnings.append(
                f"{brush_type} submitted {drawn} stroke(s) on '{layer}' (size_px={size_px}) but produced 0 changed pixels"
            )
        self.capture_frame(stage, layer, note or f"{brush_type} on {layer} ({drawn} strokes)")
        return drawn

    def draw_hatch(
        self,
        layer: str,
        stage: str,
        brush_type: str,
        x: float,
        y: float,
        w: float,
        h: float,
        angle_deg: float = -35.0,
        spacing_px: float = 9.0,
        cross: bool = False,
        curve: float = 0.10,
        shape: str = "ellipse",
        color: list[int] | None = None,
        size_px: float | None = None,
        opacity: float | None = None,
        jitter: float = 0.25,
        seed: int = 42,
        note: str = "",
        role: str | None = None,
    ) -> int:
        """Draw directional or cross-hatched curved shading strokes inside a region (x, y center; w, h size in 0..1)."""
        brush_type, size_px = self._resolve_brush(brush_type, size_px, role)
        rng = random.Random(seed)
        angles = [angle_deg] + ([angle_deg + 72.0] if cross else [])
        strokes: list[dict[str, Any]] = []
        min_dim = min(self.width, self.height)
        step_norm = max(3.0, spacing_px) / max(1, min_dim)
        rx, ry = max(0.01, w * 0.5), max(0.01, h * 0.5)

        for a_deg in angles:
            rad = math.radians(a_deg)
            ux, uy = math.cos(rad), math.sin(rad)
            nx, ny = -uy, ux
            # Project ellipse/rect onto normal axis to find sweep range
            span = math.hypot(rx * nx, ry * ny) * 2.0
            n_lines = max(3, int(span / step_norm))
            for i in range(n_lines):
                u = (i + 0.5) / n_lines - 0.5
                offset = u * span + rng.uniform(-0.18, 0.18) * step_norm * jitter
                if shape == "ellipse":
                    # Chord half-length in normalized coords
                    norm_u = (offset / (span * 0.5)) if span > 1e-5 else 0.0
                    if abs(norm_u) >= 0.98:
                        continue
                    half_len = math.hypot(rx * ux, ry * uy) * math.sqrt(max(0.0, 1.0 - norm_u * norm_u))
                else:
                    half_len = math.hypot(rx * ux, ry * uy) * 0.92
                half_len *= rng.uniform(1.0 - 0.15 * jitter, 1.0 + 0.08 * jitter)
                cx_i = x + nx * offset
                cy_i = y + ny * offset
                p0 = [cx_i - ux * half_len, cy_i - uy * half_len, rng.uniform(0.45, 0.75)]
                bow = curve * half_len * (1.0 + rng.uniform(-0.3, 0.3) * jitter)
                pm = [cx_i + nx * bow, cy_i + ny * bow, rng.uniform(0.75, 0.95)]
                p1 = [cx_i + ux * half_len, cy_i + uy * half_len, rng.uniform(0.35, 0.65)]
                strokes.append({"points": [p0, pm, p1], "organic": 0.35 + 0.25 * jitter})

        return self.draw_brush_strokes(
            layer=layer,
            stage=stage,
            brush_type=brush_type,
            strokes=strokes,
            color=color,
            size_px=size_px,
            opacity=opacity,
            note=note or f"排线阴影 ({len(strokes)} strokes)",
            capture_every=max(8, len(strokes) // 3),
        )

    def draw_strands(
        self,
        layer: str,
        stage: str,
        brush_type: str,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        count: int = 18,
        spread: float = 0.06,
        curl: float = 0.08,
        wave: float = 0.03,
        color: list[int] | None = None,
        color_end: list[int] | None = None,
        size_px: float | None = None,
        opacity: float | None = None,
        seed: int = 7,
        note: str = "",
        role: str | None = None,
    ) -> int:
        """Draw flowing organic strands (hair, grass, fabric folds, fur, ripples) from (x0,y0) to (x1,y1)."""
        brush_type, size_px = self._resolve_brush(brush_type, size_px, role)
        rng = random.Random(seed)
        dx, dy = x1 - x0, y1 - y0
        dist = max(1e-4, math.hypot(dx, dy))
        ux, uy = dx / dist, dy / dist
        nx, ny = -uy, ux
        base_col = color or [35, 30, 28]
        end_col = color_end or base_col

        strokes: list[dict[str, Any]] = []
        for i in range(max(1, count)):
            frac = (i / max(1, count - 1)) - 0.5 if count > 1 else 0.0
            lat0 = frac * spread + rng.uniform(-0.25, 0.25) * spread
            lat1 = frac * spread * rng.uniform(0.7, 1.4) + rng.uniform(-0.35, 0.35) * spread
            s_len = rng.uniform(0.82, 1.12)
            sx0, sy0 = x0 + nx * lat0, y0 + ny * lat0
            sx1 = sx0 + dx * s_len + nx * (lat1 - lat0)
            sy1 = sy0 + dy * s_len + ny * (lat1 - lat0)

            c_bias = curl * (0.6 + 0.8 * abs(frac)) * (1.0 if frac >= 0 else -1.0) + rng.uniform(-wave, wave)
            w_bias = rng.uniform(-wave, wave)
            p1 = [sx0 + (sx1 - sx0) * 0.33 + nx * (c_bias * 0.7 + w_bias), sy0 + (sy1 - sy0) * 0.33 + ny * (c_bias * 0.7 + w_bias), rng.uniform(0.6, 0.9)]
            p2 = [sx0 + (sx1 - sx0) * 0.67 + nx * (c_bias - w_bias), sy0 + (sy1 - sy0) * 0.67 + ny * (c_bias - w_bias), rng.uniform(0.55, 0.85)]

            mix = rng.random()
            col = [
                int(max(0, min(255, base_col[c] * (1.0 - mix) + end_col[c] * mix + rng.randint(-8, 8))))
                for c in range(3)
            ]
            sz = (size_px * rng.uniform(0.75, 1.25)) if size_px is not None else None
            strokes.append({
                "points": [[sx0, sy0, 0.4], p1, p2, [sx1, sy1, 0.25]],
                "color": col,
                "size_px": sz,
                "organic": 0.45,
            })

        return self.draw_brush_strokes(
            layer=layer,
            stage=stage,
            brush_type=brush_type,
            strokes=strokes,
            color=color,
            size_px=size_px,
            opacity=opacity,
            note=note or f"流线笔触群 ({len(strokes)} strands)",
            capture_every=max(6, len(strokes) // 3),
        )

    def draw_dab_cluster(
        self,
        layer: str,
        stage: str,
        brush_type: str,
        x: float,
        y: float,
        w: float,
        h: float,
        count: int = 24,
        shape: str = "ellipse",
        color: list[int] | None = None,
        color_jitter: int = 16,
        size_px: float | None = None,
        size_jitter: float = 0.40,
        opacity: float | None = None,
        opacity_jitter: float = 0.25,
        angle_deg: float | None = None,
        angle_jitter_deg: float = 22.0,
        seed: int = 19,
        note: str = "",
        role: str | None = None,
    ) -> int:
        """Draw organic painterly oil brushstrokes (varied length, curvature, angle jitter) inside a region."""
        brush_type, size_px = self._resolve_brush(brush_type, size_px, role)
        rng = random.Random(seed)
        base_col = color or [180, 140, 110]
        base_op = 0.78 if opacity is None else float(opacity)
        rx, ry = max(0.01, w * 0.5), max(0.01, h * 0.5)
        short_side_px = float(min(self.width, self.height))
        region_radius_px = min(rx * self.width, ry * self.height)
        max_dab_len_px = min(short_side_px * 0.14, region_radius_px * 2.0)
        brush_ptr = self._get_brush(brush_type)
        default_diameter_px = 2.0 * math.exp(
            float(_LIBMP.mypaint_brush_get_base_value(brush_ptr, SETTING_RADIUS_LOGARITHMIC))
        )
        strokes: list[dict[str, Any]] = []

        for _ in range(max(1, count)):
            if shape == "ellipse":
                ang = rng.uniform(0, 2 * math.pi)
                rad = math.sqrt(rng.random())
                cx_i = x + math.cos(ang) * rad * rx
                cy_i = y + math.sin(ang) * rad * ry
            else:
                cx_i = x + rng.uniform(-rx, rx)
                cy_i = y + rng.uniform(-ry, ry)

            base_ang = angle_deg if angle_deg is not None else rng.uniform(-180, 180)
            a = math.radians(base_ang + rng.uniform(-angle_jitter_deg, angle_jitter_deg))
            ux, uy = math.cos(a), math.sin(a)
            nx, ny = -uy, ux
            sz = (size_px * rng.uniform(1.0 - size_jitter, 1.0 + size_jitter)) if size_px is not None else None
            diameter_px = float(sz) if sz is not None else default_diameter_px
            min_dab_len_px = min(max_dab_len_px, max(short_side_px * 0.014, diameter_px * 1.4))
            dab_len_px = min(
                max_dab_len_px,
                max(min_dab_len_px, region_radius_px * rng.uniform(0.55, 1.15)),
            )
            half_dx, half_dy = ux * dab_len_px * 0.5 / self.width, uy * dab_len_px * 0.5 / self.height
            norm_dx, norm_dy = ux * dab_len_px / self.width, uy * dab_len_px / self.height
            norm_nx, norm_ny = nx * dab_len_px / self.width, ny * dab_len_px / self.height

            if rng.random() < 0.45:
                # 4-point subtle S/C oil brushstroke
                b1 = rng.uniform(-0.22, 0.22)
                b2 = rng.uniform(-0.22, 0.22)
                pts = [
                    [cx_i - half_dx, cy_i - half_dy, rng.uniform(0.45, 0.80)],
                    [cx_i - norm_dx * 0.16 + norm_nx * b1, cy_i - norm_dy * 0.16 + norm_ny * b1, rng.uniform(0.75, 1.0)],
                    [cx_i + norm_dx * 0.16 + norm_nx * b2, cy_i + norm_dy * 0.16 + norm_ny * b2, rng.uniform(0.65, 0.95)],
                    [cx_i + half_dx, cy_i + half_dy, rng.uniform(0.35, 0.65)],
                ]
            else:
                bow = rng.uniform(-0.28, 0.28)
                pts = [
                    [cx_i - half_dx, cy_i - half_dy, rng.uniform(0.50, 0.85)],
                    [cx_i + norm_nx * bow, cy_i + norm_ny * bow, rng.uniform(0.75, 1.0)],
                    [cx_i + half_dx, cy_i + half_dy, rng.uniform(0.38, 0.68)],
                ]

            col = [
                int(max(0, min(255, base_col[c] + rng.randint(-color_jitter, color_jitter))))
                for c in range(3)
            ]
            op_i = max(0.18, min(1.0, base_op * rng.uniform(1.0 - opacity_jitter, 1.0 + opacity_jitter)))
            strokes.append({
                "points": pts,
                "color": col,
                "size_px": sz,
                "opacity": op_i,
                "organic": 0.42,
            })

        return self.draw_brush_strokes(
            layer=layer,
            stage=stage,
            brush_type=brush_type,
            strokes=strokes,
            color=color,
            size_px=size_px,
            opacity=opacity,
            note=note or f"肌理笔触团 ({len(strokes)} dabs)",
            capture_every=max(8, len(strokes) // 3),
        )

    def draw_smudge(
        self,
        layer: str,
        stage: str,
        paths: list[list[list[float]]],
        size_px: float = 18.0,
        opacity: float = 0.55,
        brush_type: str = "smudge_paint",
        note: str = "",
    ) -> int:
        """Soften harsh transitions/lost edges along paths on an existing layer using smudge_paint."""
        strokes = [{"points": p, "organic": 0.4, "taper": True} for p in paths if len(p) >= 2]
        if not strokes:
            return 0
        return self.draw_brush_strokes(
            layer=layer,
            stage=stage,
            brush_type=brush_type,
            strokes=strokes,
            color=[128, 128, 128],
            size_px=size_px,
            opacity=opacity,
            note=note or f"揉边过渡 ({len(strokes)} paths)",
            capture_every=max(4, len(strokes) // 2),
        )

    def dry_paper(self, seconds: float = 30.0, layer: str | None = None, note: str = "") -> dict[str, Any]:
        """Advance physical drying time on the canvas (no-op for wall-clock thinking time)."""
        sec = max(0.0, float(seconds))
        prev = float(getattr(self, "_dry_elapsed_s", 0.0))
        self._dry_elapsed_s = prev + sec
        xuan_layers = getattr(self, "_xuan_layers", {})
        targets = [layer] if (layer and layer in xuan_layers) else list(xuan_layers.keys())
        summaries: dict[str, Any] = {}
        for lname in targets:
            st = xuan_layers[lname]
            summaries[lname] = st.dry(sec)
            l_idx = self._find_idx(lname)
            if l_idx >= 0:
                self._np_to_layer(self.layers[l_idx].ptr, st.to_rgba8())
                self._mark_dirty(l_idx)
        return {
            "ok": True,
            "dried_seconds": sec,
            "total_dry_seconds": self._dry_elapsed_s,
            "layers": summaries,
        }

    def _composite_scene_patch(
        self, layer: str, stage: str, bbox: tuple[int, int, int, int], patch: np.ndarray, note: str
    ) -> int:
        from engine.scene_ir import _alpha_over_inplace

        idx = self._find_idx(layer)
        if idx < 0:
            self.create_layer(layer)
            idx = self._find_idx(layer)
        self._push_undo()
        before_rgba = self._get_layer_rgba(self.layers[idx]).copy()
        out_rgba = before_rgba.copy()
        x0, y0, x1, y1 = bbox
        _alpha_over_inplace(out_rgba[y0:y1, x0:x1], patch)
        self._np_to_layer(self.layers[idx].ptr, out_rgba)
        self._mark_dirty(idx)
        if self.selection_mask is not None:
            self._apply_selection(idx, before_rgba)
        after_rgba = self._get_layer_rgba(self.layers[idx])
        changed = int(np.sum(np.any(after_rgba != before_rgba, axis=-1)))
        self._last_changed_pixels = changed
        self.capture_frame(stage, layer, note)
        return changed

    def draw_curve(
        self,
        layer: str = "detail",
        stage: str = "detail",
        path: Any = None,
        width: float | list[float] = 1.0,
        color: str | list[Any] = "#1A1A1A",
        opacity: float | list[float] = 1.0,
        feather: float = 0.5,
        node_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        from engine.scene_ir import render_curve_rgba

        node: dict[str, Any] = {
            "id": node_id or f"curve_{len(self.scene_ir.nodes) + 1}",
            "type": "curve",
            "layer": layer,
            "path": path,
            "w": width,
            "color": color,
            "opacity": opacity,
            "feather": feather,
        }
        self.scene_ir.add_or_update_node(node)
        res = render_curve_rgba(
            self.width,
            self.height,
            path=path,
            width=width,
            color=color,
            opacity=opacity,
            feather=feather,
        )
        if res is None:
            self._last_changed_pixels = 0
            return {"ok": True, "id": node["id"], "changed_pixels": 0}
        bbox, patch = res
        changed = self._composite_scene_patch(layer, stage, bbox, patch, note or f"curve {node['id']} on {layer}")
        return {"ok": True, "id": node["id"], "changed_pixels": changed}

    def draw_gradient_mesh(
        self,
        layer: str = "skin",
        stage: str = "underpaint",
        control_points: list[Any] | None = None,
        mesh_mode: str = "scatter",
        region_poly: list[list[float]] | None = None,
        feather: float = 0.02,
        opacity: float = 1.0,
        node_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        from engine.scene_ir import _count_mesh_points, render_gradient_mesh_rgba

        pts = control_points or []
        node: dict[str, Any] = {
            "id": node_id or f"gm_{len(self.scene_ir.nodes) + 1}",
            "type": "gradient_mesh",
            "layer": layer,
            "mesh_mode": mesh_mode,
            "pts": pts,
            "feather": feather,
            "opacity": opacity,
        }
        if region_poly:
            node["poly"] = region_poly
        res = render_gradient_mesh_rgba(
            self.width,
            self.height,
            control_points=pts,
            mesh_mode=mesh_mode,
            region_poly=region_poly,
            selection_mask=self.selection_mask,
            feather=feather,
            opacity=opacity,
        )
        self.scene_ir.add_or_update_node(node)
        total_pts, rows, cols = _count_mesh_points(pts, mesh_mode)
        out: dict[str, Any] = {"ok": True, "id": node["id"], "control_points": total_pts, "points": total_pts}
        if rows is not None and cols is not None:
            out["rows"] = rows
            out["cols"] = cols
        if res is None:
            self._last_changed_pixels = 0
            out["changed_pixels"] = 0
            return out
        bbox, patch = res
        changed = self._composite_scene_patch(layer, stage, bbox, patch, note or f"gradient_mesh {node['id']} on {layer}")
        out["changed_pixels"] = changed
        return out

    def fit_gradient_mesh_from_ref(
        self,
        max_points: int = 24,
        min_spacing_px: int = 12,
        mesh_mode: str = "scatter",
        region_poly: list[list[float]] | None = None,
        region_id: int | None = None,
        apply: bool = False,
        layer: str = "skin",
        stage: str = "underpaint",
        feather: float = 0.02,
        opacity: float = 1.0,
        node_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        from engine.scene_ir import fit_gradient_mesh

        if self._ref_rgb is None:
            raise ValueError("No reference image loaded; call `reference` first")
        mask: np.ndarray | None = None
        if region_id is not None and region_id in self._region_masks:
            mask = self._region_masks[region_id].astype(np.float32)
        elif region_poly and len(region_poly) >= 3:
            m_u8 = np.zeros((self.height, self.width), dtype=np.uint8)
            poly_px = np.asarray(
                [[int(round(p[0] * self.width)), int(round(p[1] * self.height))] for p in region_poly],
                dtype=np.int32,
            )
            cv2.fillPoly(m_u8, [poly_px], 255)
            mask = m_u8.astype(np.float32) / 255.0
        elif self.selection_mask is not None:
            mask = self.selection_mask[:, :, 0]

        fitted = fit_gradient_mesh(
            self._ref_rgb,
            mask=mask,
            max_points=max_points,
            min_spacing_px=min_spacing_px,
            mode=mesh_mode,
        )
        if apply and fitted["control_points"]:
            draw_res = self.draw_gradient_mesh(
                layer=layer,
                stage=stage,
                control_points=fitted["control_points"],
                mesh_mode=mesh_mode,
                region_poly=region_poly,
                feather=feather,
                opacity=opacity,
                node_id=node_id,
                note=note or f"fit_gradient_mesh ({fitted['count']} pts, MAE={fitted['mae']})",
            )
            fitted["applied"] = True
            fitted["id"] = draw_res["id"]
            fitted["changed_pixels"] = draw_res["changed_pixels"]
        return fitted

    def draw_gaussian_splat(
        self,
        layer: str = "paint",
        stage: str = "detail",
        splats: list[Any] | None = None,
        center: list[float] | None = None,
        radius: list[float] | None = None,
        rotation: float = 0.0,
        color: str | list[int] = "#000000",
        opacity: float = 1.0,
        node_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        from engine.scene_ir import normalize_gaussian_splats, render_gaussian_splats_rgba

        raw_splats = list(splats) if splats else []
        if not raw_splats and center is not None:
            raw_splats = [[
                center[0],
                center[1],
                (radius or [0.05, 0.05])[0],
                (radius or [0.05, 0.05])[1],
                rotation,
                color,
                opacity,
            ]]
        norm_splats = normalize_gaussian_splats(raw_splats)
        node: dict[str, Any] = {
            "id": node_id or f"gs_{len(self.scene_ir.nodes) + 1}",
            "type": "gaussian_splat",
            "layer": layer,
            "splats": norm_splats,
        }
        res = render_gaussian_splats_rgba(self.width, self.height, splats=norm_splats)
        self.scene_ir.add_or_update_node(node)
        if res is None:
            self._last_changed_pixels = 0
            return {"ok": True, "id": node["id"], "count": len(norm_splats), "changed_pixels": 0}
        bbox, patch = res
        changed = self._composite_scene_patch(
            layer, stage, bbox, patch, note or f"gaussian_splat {node['id']} ({len(norm_splats)}) on {layer}"
        )
        return {"ok": True, "id": node["id"], "count": len(norm_splats), "changed_pixels": changed}

    def fit_gaussian_splats_from_ref(
        self,
        max_splats: int = 500,
        min_radius_px: float = 1.4,
        edge_weight: float = 0.35,
        refine_steps: int = 2,
        from_canvas: bool = True,
        apply: bool = False,
        layer: str = "paint",
        stage: str = "detail",
        node_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        from engine.scene_ir import fit_gaussian_splats

        if self._ref_rgb is None:
            raise ValueError("No reference image loaded; call `reference` first")
        base_rgb = self.render() if from_canvas else None
        fitted = fit_gaussian_splats(
            self._ref_rgb,
            base_rgb=base_rgb,
            max_splats=max_splats,
            min_radius_px=min_radius_px,
            edge_weight=edge_weight,
            refine_steps=refine_steps,
        )
        fitted.pop("rendered_rgb", None)
        if apply and fitted["splats"]:
            draw_res = self.draw_gaussian_splat(
                layer=layer,
                stage=stage,
                splats=fitted["splats"],
                node_id=node_id,
                note=note or f"fit_gaussian_splats ({fitted['count']} splats, MAE={fitted['mae']})",
            )
            fitted["applied"] = True
            fitted["id"] = draw_res["id"]
            fitted["changed_pixels"] = draw_res["changed_pixels"]
        return fitted

    def refine_gaussian_splats_from_ref(
        self,
        node_id: str | None = None,
        iterations: int = 4,
        prune_ratio: float = 0.0,
        joint_mesh: bool = True,
        apply: bool = True,
        note: str = "",
    ) -> dict[str, Any]:
        from engine.scene_ir import optimize_adaptive_mesh_colors, refine_gaussian_splats

        if self._ref_rgb is None:
            raise ValueError("No reference image loaded; call `reference` first")

        gs_node = None
        gm_node = None
        for n in self.scene_ir.nodes:
            if n.get("type") == "gaussian_splat" and (node_id is None or n.get("id") == node_id):
                gs_node = n
            elif joint_mesh and n.get("type") == "gradient_mesh" and n.get("mesh_mode") == "adaptive":
                gm_node = n
        if gs_node is None:
            raise ValueError(f"No gaussian_splat node found (node_id={node_id!r})")

        splats = gs_node.get("splats") or []
        base_rgb = None
        if gm_node is not None:
            mesh_res = optimize_adaptive_mesh_colors(self._ref_rgb, gm_node.get("pts", []), iterations=3)
            base_rgb = mesh_res["mesh_rgb"]
            if apply:
                gm_node["pts"] = mesh_res["control_points"]

        ref_res = refine_gaussian_splats(
            self._ref_rgb, splats, base_rgb=base_rgb, iterations=iterations, prune_ratio=prune_ratio
        )
        if gm_node is not None and joint_mesh:
            mesh_res2 = optimize_adaptive_mesh_colors(
                self._ref_rgb,
                gm_node.get("pts", []),
                iterations=3,
                trans_map=ref_res["trans_map"],
                gauss_comp=ref_res["gauss_comp"],
            )
            if apply:
                gm_node["pts"] = mesh_res2["control_points"]
            ref_res = refine_gaussian_splats(
                self._ref_rgb, ref_res["splats"], base_rgb=mesh_res2["mesh_rgb"], iterations=max(2, iterations // 2)
            )

        if apply:
            gs_node["splats"] = ref_res["splats"]
            if gm_node is not None:
                self.draw_gradient_mesh(
                    layer=gm_node.get("layer", "base"),
                    control_points=gm_node["pts"],
                    mesh_mode="adaptive",
                    feather=gm_node.get("feather", 0.01),
                    opacity=gm_node.get("opacity", 1.0),
                    node_id=gm_node.get("id"),
                    note=note or "joint_mesh_color_refine",
                )
            self.draw_gaussian_splat(
                layer=gs_node.get("layer", "paint"),
                splats=ref_res["splats"],
                node_id=gs_node.get("id"),
                note=note or f"refine_gaussian_splats (MAE={ref_res['mae']})",
            )

        return {
            "ok": True,
            "id": gs_node.get("id"),
            "count": ref_res["count"],
            "pruned": ref_res["pruned"],
            "mae": ref_res["mae"],
            "rmse": ref_res["rmse"],
            "applied": apply,
        }

    def draw_fiber_trace(
        self,
        layer: str = "detail",
        stage: str = "detail",
        fibers: list[Any] | None = None,
        node_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        from engine.scene_ir import render_fiber_trace_rgba

        flist = list(fibers) if fibers else []
        node: dict[str, Any] = {
            "id": node_id or f"ft_{len(self.scene_ir.nodes) + 1}",
            "type": "fiber_trace",
            "layer": layer,
            "fibers": flist,
        }
        res = render_fiber_trace_rgba(self.width, self.height, fibers=flist)
        self.scene_ir.add_or_update_node(node)
        if res is None:
            self._last_changed_pixels = 0
            return {"ok": True, "id": node["id"], "count": len(flist), "changed_pixels": 0}
        bbox, patch = res
        changed = self._composite_scene_patch(layer, stage, bbox, patch, note or f"fiber_trace {node['id']} ({len(flist)})")
        return {"ok": True, "id": node["id"], "count": len(flist), "changed_pixels": changed}

    def fit_fiber_trace_from_ref(
        self,
        max_fibers: int = 350,
        width_min: float = 0.55,
        width_max: float = 1.15,
        min_len_px: float = 4.0,
        max_len_px: float = 16.0,
        from_canvas: bool = True,
        apply: bool = False,
        layer: str = "detail",
        stage: str = "detail",
        node_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        from engine.scene_ir import fit_fiber_trace

        if self._ref_rgb is None:
            raise ValueError("No reference image loaded; call `reference` first")
        base_rgb = self.render() if from_canvas else None
        fitted = fit_fiber_trace(
            self._ref_rgb,
            base_rgb=base_rgb,
            max_fibers=max_fibers,
            width_range=(width_min, width_max),
            min_len_px=min_len_px,
            max_len_px=max_len_px,
        )
        fitted.pop("rendered_rgb", None)
        if apply and fitted["fibers"]:
            draw_res = self.draw_fiber_trace(
                layer=layer, stage=stage, fibers=fitted["fibers"], node_id=node_id,
                note=note or f"fit_fiber_trace ({fitted['count']} fibers, MAE={fitted['mae']})",
            )
            fitted["applied"] = True
            fitted["id"] = draw_res["id"]
            fitted["changed_pixels"] = draw_res["changed_pixels"]
        return fitted

    def draw_texture_field(
        self,
        layer: str = "detail",
        stage: str = "detail",
        region_poly: list[list[float]] | None = None,
        amplitude: float = 4.5,
        grain_scale: float = 1.2,
        seed: int = 42,
        opacity: float = 0.45,
        feather: float = 0.02,
        node_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        from engine.scene_ir import render_texture_field_rgba

        node: dict[str, Any] = {
            "id": node_id or f"tf_{len(self.scene_ir.nodes) + 1}",
            "type": "texture_field",
            "layer": layer,
            "amplitude": amplitude,
            "grain_scale": grain_scale,
            "seed": seed,
            "opacity": opacity,
            "feather": feather,
        }
        if region_poly:
            node["poly"] = region_poly
        res = render_texture_field_rgba(
            self.width, self.height, region_poly=region_poly, amplitude=amplitude,
            grain_scale=grain_scale, seed=seed, opacity=opacity, feather=feather,
        )
        self.scene_ir.add_or_update_node(node)
        if res is None:
            self._last_changed_pixels = 0
            return {"ok": True, "id": node["id"], "changed_pixels": 0}
        bbox, patch = res
        changed = self._composite_scene_patch(layer, stage, bbox, patch, note or f"texture_field {node['id']}")
        return {"ok": True, "id": node["id"], "changed_pixels": changed}

    def fit_texture_field_from_ref(
        self,
        region_poly: list[list[float]] | None = None,
        seed: int = 42,
        from_canvas: bool = True,
        apply: bool = False,
        layer: str = "detail",
        stage: str = "detail",
        node_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        from engine.scene_ir import fit_texture_field

        if self._ref_rgb is None:
            raise ValueError("No reference image loaded; call `reference` first")
        base_rgb = self.render() if from_canvas else None
        fitted = fit_texture_field(self._ref_rgb, base_rgb=base_rgb, region_poly=region_poly, seed=seed)
        if apply:
            draw_res = self.draw_texture_field(
                layer=layer, stage=stage, region_poly=fitted["poly"],
                amplitude=fitted["amplitude"], grain_scale=fitted["grain_scale"],
                seed=fitted["seed"], opacity=fitted["opacity"], feather=fitted["feather"],
                node_id=node_id, note=note or "fit_texture_field",
            )
            fitted["applied"] = True
            fitted["id"] = draw_res["id"]
            fitted["changed_pixels"] = draw_res["changed_pixels"]
        return fitted

    def infer_semantic_tag(self, points: list[list[float]] | None = None, explicit_tag: str | None = None) -> str:
        """Infer a semantic tag from explicit_tag, loaded face/region masks, or fallback."""
        if explicit_tag:
            return str(explicit_tag).strip() or "untagged"
        if points:
            mid = points[len(points) // 2]
            if len(mid) >= 2:
                nx, ny = float(mid[0]), float(mid[1])
                px = max(0, min(self.width - 1, int(round(nx * self.width))))
                py = max(0, min(self.height - 1, int(round(ny * self.height))))
                face_masks = getattr(self, "_face_masks", None) or {}
                for tname, m in face_masks.items():
                    if float(m[py, px]) > 0.5:
                        return str(tname)
                for rid, m in getattr(self, "_region_masks", {}).items():
                    if float(m[py, px]) > 0.5:
                        return f"region_{rid}"
        return "untagged"

    def replay_scene_layers(self, layers: set[str] | None = None) -> None:
        """Clear and replay SceneIR + traditional brush_group nodes onto target layers."""
        from engine.scene_ir import (
            render_curve_rgba,
            render_fiber_trace_rgba,
            render_gaussian_splats_rgba,
            render_gradient_mesh_rgba,
            render_texture_field_rgba,
        )

        target_layers = set(layers) if layers else {str(n.get("layer", "paint")) for n in self.scene_ir.nodes}
        for lname in target_layers:
            if self._find_idx(lname) >= 0:
                self.clear_layer(lname)

        for node in self.scene_ir.nodes:
            lname = str(node.get("layer", "paint"))
            if lname not in target_layers:
                continue
            ntype = node.get("type")
            if ntype == "brush_group":
                for op in node.get("ops") or []:
                    cmd = op.get("cmd")
                    args = dict(op.get("args", {}))
                    args["layer"] = lname
                    if cmd == "stroke":
                        self.draw_brush_strokes(**args)
                    elif cmd == "wash":
                        self.draw_wash_gradient(**args)
                    elif cmd == "hatch":
                        self.draw_hatch(**args)
                    elif cmd == "strands":
                        self.draw_strands(**args)
                    elif cmd == "dabs":
                        self.draw_dab_cluster(**args)
                continue

            rendered = None
            if ntype == "curve":
                rendered = render_curve_rgba(
                    self.width, self.height, path=node.get("path"), width=node.get("w", 1.0),
                    color=node.get("color", "#1A1A1A"), opacity=node.get("opacity", 1.0),
                    feather=node.get("feather", 0.5), scale=1.0,
                )
            elif ntype == "gradient_mesh":
                rendered = render_gradient_mesh_rgba(
                    self.width, self.height, control_points=node.get("pts", []),
                    mesh_mode=node.get("mesh_mode", "scatter"), region_poly=node.get("poly"),
                    feather=node.get("feather", 0.02), opacity=node.get("opacity", 1.0),
                )
            elif ntype == "gaussian_splat":
                rendered = render_gaussian_splats_rgba(self.width, self.height, splats=node.get("splats") or [])
            elif ntype == "fiber_trace":
                rendered = render_fiber_trace_rgba(self.width, self.height, fibers=node.get("fibers", []), scale=1.0)
            elif ntype == "texture_field":
                rendered = render_texture_field_rgba(
                    self.width, self.height, region_poly=node.get("poly"),
                    amplitude=node.get("amplitude", 4.5), grain_scale=node.get("grain_scale", 1.2),
                    seed=node.get("seed", 42), opacity=node.get("opacity", 0.45),
                    feather=node.get("feather", 0.02), scale=1.0,
                )
            if rendered is not None:
                bbox, patch = rendered
                self._composite_scene_patch(lname, "replay", bbox, patch, f"replay {node.get('id')}")

    def query_scene(self, tag: str | None = None, include_nodes: bool = False) -> dict[str, Any]:
        return self.scene_ir.query_summary(tag=tag, include_nodes=include_nodes)

    def edit_region(
        self,
        tag: str | None = None,
        node_id: str | None = None,
        brightness: float = 0.0,
        warmth: float = 0.0,
        saturation: float = 0.0,
        opacity_scale: float = 1.0,
        delete: bool = False,
    ) -> dict[str, Any]:
        res = self.scene_ir.edit_region(
            tag=tag, node_id=node_id, brightness=brightness, warmth=warmth,
            saturation=saturation, opacity_scale=opacity_scale, delete=delete,
        )
        if res.get("affected_layers"):
            self.replay_scene_layers(set(res["affected_layers"]))
        return res

    def tag_scene(self, node_id: str | None = None) -> dict[str, Any]:
        """Auto-split untagged gaussian_splat / fiber_trace nodes into semantic region groups."""
        masks: dict[str, np.ndarray] = {}
        face_masks = getattr(self, "_face_masks", None) or {}
        for k, v in face_masks.items():
            masks[str(k)] = v
        for rid, m in getattr(self, "_region_masks", {}).items():
            masks.setdefault(f"region_{rid}", m)
        if not masks and self._ref_rgb is not None:
            # Fallback subject vs background split when no semantic masks are loaded
            subj = (np.min(self._ref_rgb, axis=2) < 238).astype(np.float32)
            masks["subject"] = subj
            masks["background"] = 1.0 - subj
        if not masks:
            return {"ok": False, "error": "No masks or reference loaded for auto-tagging"}

        targets = [node_id] if node_id else [
            str(n.get("id")) for n in self.scene_ir.nodes
            if n.get("type") in ("gaussian_splat", "fiber_trace") and n.get("tags", ["untagged"]) == ["untagged"]
        ]
        splits: dict[str, Any] = {}
        for tid in targets:
            splits[tid] = self.scene_ir.split_node_by_masks(tid, masks)
        return {"ok": True, "splits": splits}

    def draw_frequency_field(
        self,
        layer: str = "detail",
        stage: str = "detail",
        coefficients: list[Any] | None = None,
        block_size: int = 16,
        stride: int = 8,
        quant_step: float = 2.0,
        strength: float = 1.0,
        opacity: float = 1.0,
        overlap: bool = True,
        blend_mode: str = "linear_light",
        tag: str | None = None,
        node_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        from engine.scene_ir import render_frequency_field_rgba

        coeffs = list(coefficients) if coefficients else []
        node: dict[str, Any] = {
            "id": node_id or f"ff_{len(self.scene_ir.nodes) + 1}",
            "type": "frequency_field",
            "layer": layer,
            "tags": [tag] if tag else ["frequency"],
            "basis": "dct",
            "block_size": block_size,
            "stride": stride,
            "quant_step": quant_step,
            "strength": strength,
            "opacity": opacity,
            "overlap": overlap,
            "blend_mode": blend_mode,
            "coefficients": coeffs,
        }
        res = render_frequency_field_rgba(
            self.width, self.height, coefficients=coeffs, block_size=block_size, stride=stride,
            quant_step=quant_step, strength=strength, opacity=opacity, overlap=overlap, scale=1.0,
        )
        self.scene_ir.add_or_update_node(node)
        if res is None:
            self._last_changed_pixels = 0
            return {"ok": True, "id": node["id"], "count": len(coeffs), "changed_pixels": 0}
        bbox, patch = res
        changed = self._composite_scene_patch(layer, stage, bbox, patch, note or f"frequency_field {node['id']} ({len(coeffs)})")
        return {"ok": True, "id": node["id"], "count": len(coeffs), "changed_pixels": changed}

    def fit_frequency_field_from_ref(
        self,
        max_coeffs: int = 1024,
        block_size: int = 16,
        overlap: bool = True,
        quant_step: float = 2.0,
        exclude_dc: bool = True,
        from_canvas: bool = True,
        apply: bool = False,
        layer: str = "detail",
        stage: str = "detail",
        tag: str | None = None,
        node_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        from engine.scene_ir import fit_frequency_field

        if self._ref_rgb is None:
            raise ValueError("No reference image loaded; call `reference` first")
        base_rgb = self.render() if from_canvas else None
        fitted = fit_frequency_field(
            self._ref_rgb, base_rgb=base_rgb, max_coeffs=max_coeffs,
            block_size=block_size, overlap=overlap, quant_step=quant_step, exclude_dc=exclude_dc,
        )
        fitted.pop("rendered_rgb", None)
        if apply and fitted["coefficients"]:
            draw_res = self.draw_frequency_field(
                layer=layer, stage=stage, coefficients=fitted["coefficients"],
                block_size=fitted["block_size"], stride=fitted["stride"],
                quant_step=fitted["quant_step"], overlap=fitted["overlap"],
                tag=tag, node_id=node_id, note=note or f"fit_frequency_field ({fitted['count']} coeffs, MAE={fitted['mae']})",
            )
            fitted["applied"] = True
            fitted["id"] = draw_res["id"]
            fitted["changed_pixels"] = draw_res["changed_pixels"]
        return fitted

    def save_texture_atom(
        self,
        region: list[float],
        name: str,
        tags: list[str] | None = None,
        layer: str | None = None,
    ) -> dict[str, Any]:
        """Precipitate a painted region's high-frequency texture into the shared dictionary."""
        from engine.scene_ir import save_texture_atom_to_dict

        if len(region) != 4:
            raise ValueError("region must be [x0, y0, x1, y1] normalized")
        img = np.asarray(self.render(), dtype=np.float32)
        if layer and self._find_idx(layer) >= 0:
            rgba = self._get_layer_rgba(self.layers[self._find_idx(layer)]).astype(np.float32)
            img = rgba[:, :, :3]
        gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        hf = gray - cv2.GaussianBlur(gray, (0, 0), 3.0)
        x0 = max(0, min(self.width - 4, int(round(region[0] * self.width))))
        y0 = max(0, min(self.height - 4, int(round(region[1] * self.height))))
        x1 = max(x0 + 4, min(self.width, int(round(region[2] * self.width))))
        y1 = max(y0 + 4, min(self.height, int(round(region[3] * self.height))))
        return save_texture_atom_to_dict(hf[y0:y1, x0:x1], name=name, tags=tags, source="brush")

    def fit_texture_dict_from_ref(
        self,
        max_stamps: int = 800,
        stamp_size_px: int = 20,
        from_canvas: bool = True,
        apply: bool = False,
        layer: str = "detail",
        stage: str = "detail",
        tag: str | None = None,
        node_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        from engine.scene_ir import fit_texture_dict, render_texture_stamps_rgba

        if self._ref_rgb is None:
            raise ValueError("No reference image loaded; call `reference` first")
        base_rgb = self.render() if from_canvas else None
        fitted = fit_texture_dict(self._ref_rgb, base_rgb=base_rgb, max_stamps=max_stamps, stamp_size_px=stamp_size_px)
        fitted.pop("rendered_rgb", None)
        if apply and fitted["stamps"]:
            node: dict[str, Any] = {
                "id": node_id or f"ts_{len(self.scene_ir.nodes) + 1}",
                "type": "texture_stamp",
                "layer": layer,
                "tags": [tag] if tag else ["texture_dict"],
                "blend_mode": "linear_light",
                "stamps": fitted["stamps"],
            }
            self.scene_ir.add_or_update_node(node)
            res = render_texture_stamps_rgba(self.width, self.height, stamps=fitted["stamps"])
            if res is not None:
                bbox, patch = res
                changed = self._composite_scene_patch(layer, stage, bbox, patch, note or f"fit_texture_dict ({fitted['count']} stamps)")
                fitted["changed_pixels"] = changed
            fitted["applied"] = True
            fitted["id"] = node["id"]
        return fitted

    def optimize_region_from_ref(
        self,
        region: list[float] | None = None,
        budget: int = 5000,
        mode: str = "hybrid",
        tag: str = "scene",
        from_canvas: bool = False,
        apply: bool = True,
    ) -> dict[str, Any]:
        from engine.scene_ir import auto_optimize_region

        if self._ref_rgb is None:
            raise ValueError("No reference image loaded; call `reference` first")
        base_rgb = self.render() if from_canvas else None
        res = auto_optimize_region(
            self._ref_rgb, base_rgb=base_rgb, region_bbox=region, budget=budget, mode=mode, tag=tag,
        )
        res.pop("rendered_rgb", None)
        if apply:
            affected: set[str] = set()
            for n in res["nodes"]:
                self.scene_ir.add_or_update_node(n)
                affected.add(str(n.get("layer", "paint")))
            self.replay_scene_layers(affected)
        return {
            "ok": True,
            "tag": tag,
            "mae": res["mae"],
            "rmse": res["rmse"],
            "nodes_added": [n.get("id") for n in res["nodes"]],
            "cost": self.scene_ir.compute_cost_stats(),
            "summary": self.scene_ir.query_summary(),
        }

    def scene_cost(self) -> dict[str, Any]:
        return self.scene_ir.compute_cost_stats()

    def rerender_scene(self, scale: float = 1.0) -> dict[str, np.ndarray]:
        return self.scene_ir.render_all(scale=scale)


