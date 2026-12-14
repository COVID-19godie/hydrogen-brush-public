"""Pure geometry, brush-role, pigment-mixing, layer-blending, and paper-grain helpers."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from engine.style_loader import get_all_style_presets

# Curated physical MyPaint brush presets
BRUSH_PRESETS: dict[str, str] = {
    "pencil": "deevad/2B_pencil.myb",
    "charcoal": "classic/charcoal.myb",
    "calligraphy": "classic/calligraphy.myb",
    "textured_ink": "classic/textured_ink.myb",
    "pointy_ink": "classic/pointy_ink.myb",
    "ink_blot": "classic/ink_blot.myb",
    "dry_brush": "classic/dry_brush.myb",
    "watercolor": "Dieterle/WateryFlatbrush.myb",
    "blend_paint": "classic/blend+paint.myb",
    "oil_bristle": "classic/smudge+paint.myb",
    "smudge_paint": "classic/smudge+paint.myb",
    "blending_knife": "classic/blending_knife.myb",
    "wet_knife": "classic/wet_knife.myb",
    "impressionism": "classic/impressionism.myb",
    "imp_details": "classic/imp_details.myb",
    "fan_brush": "Dieterle/Fan#1.myb",
    "long_grass": "classic/long_grass.myb",
    "short_grass": "classic/short_grass.myb",
    "splash": "Dieterle/Splash.myb",
    "eraser": "Dieterle/Eraser.myb",
    # Upgraded Chinese ink & calligraphy brushes (local assets/brushes + upstream open-source)
    "feibai_dry": "feibai_dry.myb",
    "langhao": "langhao.myb",
    "yanghao": "yanghao_wash.myb",
    "jianhao": "langhao.myb",
    "kubi": "feibai_dry.myb",
    "yanghao_wash": "yanghao_wash.myb",
    "sumi_pen_brush": "ramon/PenBrush.myb",
    "sumi_wet": "ramon/wet_round.myb",
    "sumi_wet_dir": "ramon/Wet_Direction.myb",
    "sumi_smudge": "kaerhon_v1/smudge_ink(0.7)_sm.myb",
    "sumi_slow_line": "kaerhon_v1/ink-slowline_s.myb",
    "sumi_inkster": "kaerhon_v1/inkster_l.myb",
    "sumi_water": "tanda/watercolor-02-water.myb",
}

# Classic physical oil-painting pigment presets (for Kubelka-Munk mixing)
OIL_PIGMENTS: dict[str, list[int]] = {
    "titanium_white": [244, 241, 234],
    "ivory_black": [28, 27, 29],
    "burnt_umber": [74, 46, 34],
    "raw_umber": [98, 76, 52],
    "yellow_ochre": [198, 148, 62],
    "cadmium_yellow": [246, 206, 36],
    "cadmium_red": [204, 48, 38],
    "alizarin_crimson": [146, 28, 44],
    "ultramarine": [32, 54, 158],
    "cerulean_blue": [44, 132, 186],
    "viridian": [32, 118, 92],
    "sap_green": [74, 114, 48],
    "terracotta": [182, 92, 66],
}


# Curated art style presets loaded dynamically from skills/brush-painter/styles/*/config.json
STYLE_PRESETS: dict[str, dict[str, Any]] = get_all_style_presets()


# Calibrated brush role tiers (from brush_swatches.png empirical testing)
BRUSH_ROLES: dict[str, dict[str, Any]] = {
    "broad": {
        "min_px": 26.0,
        "max_px": 95.0,
        "default_px": 48.0,
        "default_brush": "blend_paint",
        "allowed": {
            "oil_bristle", "blend_paint", "smudge_paint", "calligraphy", "impressionism",
            "imp_details", "dry_brush", "watercolor", "fan_brush", "splash",
            "yanghao_wash", "sumi_wet", "sumi_wet_dir", "sumi_inkster", "sumi_water", "feibai_dry",
        },
    },
    "medium": {
        "min_px": 8.0,
        "max_px": 26.0,
        "default_px": 14.0,
        "default_brush": "impressionism",
        "allowed": {
            "oil_bristle", "blend_paint", "smudge_paint", "calligraphy", "pencil", "charcoal",
            "textured_ink", "impressionism", "imp_details", "dry_brush", "long_grass", "short_grass",
            "langhao", "feibai_dry", "yanghao_wash", "sumi_pen_brush", "sumi_wet", "sumi_wet_dir",
            "sumi_smudge", "sumi_inkster", "sumi_water",
        },
    },
    "fine": {
        "min_px": 1.2,
        "max_px": 4.5,
        "default_px": 2.4,
        "default_brush": "pencil",
        # Exclude splatter/giant-halo presets (pointy_ink, watercolor, fan_brush, splash) from fine details
        "allowed": {
            "oil_bristle", "pencil", "charcoal", "imp_details", "smudge_paint", "blend_paint",
            "short_grass", "ink_blot", "eraser", "langhao", "sumi_slow_line", "sumi_pen_brush",
        },
    },
}


def _resolve_brush_role(brush_type: str, size_px: float | None, role: str | None) -> tuple[str, float | None]:
    """Clamp size_px and validate/fallback brush_type when a role ('broad'|'medium'|'fine') is specified."""
    if not role:
        return brush_type, size_px
    spec = BRUSH_ROLES.get(role)
    if spec is None:
        raise ValueError(f"Unknown brush role '{role}'. Expected one of {list(BRUSH_ROLES.keys())}")
    resolved_brush = brush_type if brush_type in spec["allowed"] else spec["default_brush"]
    if size_px is None:
        resolved_size = float(spec["default_px"])
    else:
        resolved_size = max(float(spec["min_px"]), min(float(spec["max_px"]), float(size_px)))
    return resolved_brush, resolved_size



def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _sample_quad_bezier(
    x0: float, y0: float, cx: float, cy: float, x1: float, y1: float, steps: int = 28
) -> list[tuple[float, float, float]]:
    pts: list[tuple[float, float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt * mt * x0 + 2 * mt * t * cx + t * t * x1
        y = mt * mt * y0 + 2 * mt * t * cy + t * t * y1
        p = 0.35 + 0.65 * (math.sin(math.pi * t) ** 0.55)
        pts.append((x, y, p))
    return pts


def _catmull_rom_spline(
    pts: list[tuple[float, float, float]], samples_per_seg: int = 12
) -> list[tuple[float, float, float]]:
    """Centripetal Catmull-Rom spline through control points (x, y, pressure) in 0..1."""
    n = len(pts)
    if n < 3:
        return pts
    # Extrapolate virtual endpoints for smooth start/end tangents
    p_start = (2 * pts[0][0] - pts[1][0], 2 * pts[0][1] - pts[1][1], pts[0][2])
    p_end = (2 * pts[-1][0] - pts[-2][0], 2 * pts[-1][1] - pts[-2][1], pts[-1][2])
    ext = [p_start] + pts + [p_end]

    def _tj(ti: float, pi: tuple[float, float, float], pj: tuple[float, float, float]) -> float:
        d = math.hypot(pj[0] - pi[0], pj[1] - pi[1])
        return ti + max(1e-4, d ** 0.5)

    out: list[tuple[float, float, float]] = []
    for i in range(n - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        t0 = 0.0
        t1 = _tj(t0, p0, p1)
        t2 = _tj(t1, p1, p2)
        t3 = _tj(t2, p2, p3)
        steps = samples_per_seg
        for s in range(steps):
            t = t1 + (t2 - t1) * (s / steps)
            A1x = (t1 - t) / (t1 - t0) * p0[0] + (t - t0) / (t1 - t0) * p1[0]
            A1y = (t1 - t) / (t1 - t0) * p0[1] + (t - t0) / (t1 - t0) * p1[1]
            A2x = (t2 - t) / (t2 - t1) * p1[0] + (t - t1) / (t2 - t1) * p2[0]
            A2y = (t2 - t) / (t2 - t1) * p1[1] + (t - t1) / (t2 - t1) * p2[1]
            A3x = (t3 - t) / (t3 - t2) * p2[0] + (t - t2) / (t3 - t2) * p3[0]
            A3y = (t3 - t) / (t3 - t2) * p2[1] + (t - t2) / (t3 - t2) * p3[1]

            B1x = (t2 - t) / (t2 - t0) * A1x + (t - t0) / (t2 - t0) * A2x
            B1y = (t2 - t) / (t2 - t0) * A1y + (t - t0) / (t2 - t0) * A2y
            B2x = (t3 - t) / (t3 - t1) * A2x + (t - t1) / (t3 - t1) * A3x
            B2y = (t3 - t) / (t3 - t1) * A2y + (t - t1) / (t3 - t1) * A3y

            Cx = (t2 - t) / (t2 - t1) * B1x + (t - t1) / (t2 - t1) * B2x
            Cy = (t2 - t) / (t2 - t1) * B1y + (t - t1) / (t2 - t1) * B2y
            u = s / steps
            Cp = p1[2] * (1.0 - u) + p2[2] * u
            out.append((Cx, Cy, Cp))
    out.append(pts[-1])
    return out


def _densify_polyline(
    pts: list[tuple[float, float, float]],
    max_step_px: float,
    w: int,
    h: int,
    sharp: bool = False,
    taper: bool = True,
    organic: float = 0.35,
    tilt_strength: float = 0.35,
    seed: int = 0,
    paint_load: float = 1.0,
) -> np.ndarray:
    """Convert control points into dense N x 6 human-like kinematics (x_px, y_px, p, dt, xt, yt)."""
    if len(pts) == 1:
        x, y, p = pts[0]
        return np.array([[x * w, y * h, p, 0.02, 0.15, 0.15]], dtype=np.float32)

    if not sharp:
        if len(pts) == 2 and organic > 0.0:
            # Give 2-point strokes a subtle natural wrist arc instead of a ruler-straight line
            (x0, y0, p0), (x1, y1, p1) = pts[0], pts[1]
            dx, dy = x1 - x0, y1 - y0
            dist = math.hypot(dx, dy)
            if dist > 1e-4:
                nx, ny = -dy / dist, dx / dist
                sign = 1.0 if (seed % 2 == 0) else -1.0
                bow = sign * min(0.025, dist * 0.06) * organic
                mid = ((x0 + x1) * 0.5 + nx * bow, (y0 + y1) * 0.5 + ny * bow, (p0 + p1) * 0.5)
                pts = [pts[0], mid, pts[1]]
        if len(pts) >= 3:
            pts = _catmull_rom_spline(pts, samples_per_seg=10)

    # Resample to max_step_px
    dense: list[tuple[float, float, float]] = []
    for i in range(len(pts) - 1):
        x0, y0, p0 = pts[i]
        x1, y1, p1 = pts[i + 1]
        px0, py0 = x0 * w, y0 * h
        px1, py1 = x1 * w, y1 * h
        dist = math.hypot(px1 - px0, py1 - py0)
        n = max(1, int(math.ceil(dist / max_step_px)))
        for s in range(n):
            t = s / n
            dense.append((px0 + (px1 - px0) * t, py0 + (py1 - py0) * t, p0 + (p1 - p0) * t))
    lx, ly, lp = pts[-1]
    dense.append((lx * w, ly * h, lp))

    total = len(dense)
    if total == 1:
        x, y, p = dense[0]
        return np.array([[x, y, p, 0.02, 0.15, 0.15]], dtype=np.float32)

    # Apply organic jitter, taper, bell-curve dtime, and tangent-aligned tilt
    phase1 = (seed * 1.6180339) % (2.0 * math.pi)
    phase2 = (seed * 2.7182818) % (2.0 * math.pi)
    jitter_amp = (0.0014 * min(w, h)) * max(0.0, organic) if not sharp else 0.0

    out = np.empty((total, 6), dtype=np.float32)
    for i in range(total):
        t = i / (total - 1)
        x, y, p = dense[i]
        if i < total - 1:
            tx = dense[i + 1][0] - x
            ty = dense[i + 1][1] - y
        else:
            tx = x - dense[i - 1][0]
            ty = y - dense[i - 1][1]
        tlen = math.hypot(tx, ty)
        if tlen > 1e-5:
            ux, uy = tx / tlen, ty / tlen
        else:
            ux, uy = 1.0, 0.0

        # Smooth perpendicular hand tremor vanishing at endpoints
        if jitter_amp > 0.0:
            env = math.sin(math.pi * t)
            tremor = (0.65 * math.sin(2.0 * math.pi * 2.3 * t + phase1) + 0.35 * math.sin(2.0 * math.pi * 5.7 * t + phase2))
            x += -uy * jitter_amp * env * tremor
            y += ux * jitter_amp * env * tremor

        # Pressure taper at start/end (true fade-out to ~0.03) + gentle mid-stroke breathing
        if taper:
            start_ramp = min(1.0, (t / 0.16) ** 0.85) if t < 0.16 else 1.0
            end_ramp = min(1.0, ((1.0 - t) / 0.20) ** 0.90) if t > 0.80 else 1.0
            breathe = 0.84 + 0.16 * math.sin(math.pi * (2.0 * t + 0.25))
            p = max(0.03, p * breathe * (0.04 + 0.96 * min(start_ramp, end_ramp)))

        # Paint-load depletion: dry-brush fadeout along stroke when paint_load < 1.0
        if paint_load < 0.99:
            load_rem = max(0.05, 1.0 - (1.0 - max(0.1, paint_load)) * (t ** 0.85))
            p = max(0.02, p * load_rem)

        # Bell-shaped velocity -> slower at endpoints (larger dt), faster in middle (smaller dt)
        dt = 0.009 + 0.013 * (1.0 - math.sin(math.pi * t))

        # Tilt follows stroke tangent + slight wrist bias
        xt = max(-1.0, min(1.0, ux * tilt_strength + 0.12))
        yt = max(-1.0, min(1.0, uy * tilt_strength + 0.18))

        out[i, 0] = x
        out[i, 1] = y
        out[i, 2] = p
        out[i, 3] = dt
        out[i, 4] = xt
        out[i, 5] = yt

    return out


def _arc_fractions(pts_px: list[tuple[float, float]]) -> np.ndarray:
    """Return normalized cumulative arc-length fractions in [0, 1] for a polyline."""
    n = len(pts_px)
    if n <= 1:
        return np.zeros((n,), dtype=np.float32)
    dists = [0.0]
    for i in range(1, n):
        dists.append(dists[-1] + math.hypot(pts_px[i][0] - pts_px[i - 1][0], pts_px[i][1] - pts_px[i - 1][1]))
    total = dists[-1]
    if total <= 1e-6:
        return np.linspace(0.0, 1.0, n, dtype=np.float32)
    return np.array([d / total for d in dists], dtype=np.float32)


def _interp_sparse_1d(
    values: Any,
    ctrl_s: np.ndarray,
    dense_s: np.ndarray,
    default_val: float,
    *,
    clamp: tuple[float, float] | None = None,
) -> tuple[np.ndarray, bool]:
    """Interpolate a scalar or sparse 1D control list along normalized arc-length."""
    if values is None:
        arr = np.full(len(dense_s), float(default_val), dtype=np.float32)
        return arr, False
    if isinstance(values, (int, float)):
        v = float(values)
        if clamp is not None:
            v = max(clamp[0], min(clamp[1], v))
        return np.full(len(dense_s), v, dtype=np.float32), True
    seq = [float(v) for v in values]
    if not seq:
        arr = np.full(len(dense_s), float(default_val), dtype=np.float32)
        return arr, False
    if len(seq) == 1:
        v = seq[0]
        if clamp is not None:
            v = max(clamp[0], min(clamp[1], v))
        return np.full(len(dense_s), v, dtype=np.float32), True
    src_s = ctrl_s if len(seq) == len(ctrl_s) else np.linspace(0.0, 1.0, len(seq), dtype=np.float32)
    out = np.interp(dense_s, src_s, np.array(seq, dtype=np.float32)).astype(np.float32)
    if clamp is not None:
        out = np.clip(out, clamp[0], clamp[1])
    return out, True


def _interp_sparse_2d(
    values: Any,
    ctrl_s: np.ndarray,
    dense_s: np.ndarray,
) -> tuple[np.ndarray | None, bool]:
    """Interpolate 2D vectors (e.g. [[xt, yt], ...]) along normalized arc-length."""
    if values is None or isinstance(values, (int, float)):
        return None, False
    if not isinstance(values, (list, tuple)) or len(values) == 0:
        return None, False
    if isinstance(values[0], (int, float)):
        if len(values) >= 2:
            vec = np.array([[float(values[0]), float(values[1])]], dtype=np.float32)
            return np.repeat(vec, len(dense_s), axis=0), True
        return None, False
    pairs = [[float(v[0]), float(v[1])] for v in values if isinstance(v, (list, tuple)) and len(v) >= 2]
    if not pairs:
        return None, False
    if len(pairs) == 1:
        return np.repeat(np.array(pairs, dtype=np.float32), len(dense_s), axis=0), True
    src_s = ctrl_s if len(pairs) == len(ctrl_s) else np.linspace(0.0, 1.0, len(pairs), dtype=np.float32)
    arr = np.array(pairs, dtype=np.float32)
    x_out = np.interp(dense_s, src_s, arr[:, 0])
    y_out = np.interp(dense_s, src_s, arr[:, 1])
    return np.stack([x_out, y_out], axis=1).astype(np.float32), True


def _interp_sparse_color(
    color_spec: Any,
    ctrl_s: np.ndarray,
    dense_s: np.ndarray,
    fallback_rgb: tuple[int, int, int] = (25, 25, 30),
) -> tuple[np.ndarray, bool]:
    """Interpolate a single [R,G,B] or sparse [[R,G,B], ...] along normalized arc-length."""
    if color_spec is None:
        arr = np.repeat(np.array([fallback_rgb], dtype=np.float32), len(dense_s), axis=0)
        return arr, False
    if isinstance(color_spec, (list, tuple)) and len(color_spec) >= 3 and isinstance(color_spec[0], (int, float)):
        rgb = [float(max(0, min(255, color_spec[0]))), float(max(0, min(255, color_spec[1]))), float(max(0, min(255, color_spec[2])))]
        return np.repeat(np.array([rgb], dtype=np.float32), len(dense_s), axis=0), False
    if isinstance(color_spec, (list, tuple)) and len(color_spec) > 0 and isinstance(color_spec[0], (list, tuple)):
        waypoints = [
            [float(max(0, min(255, c[0]))), float(max(0, min(255, c[1]))), float(max(0, min(255, c[2])))]
            for c in color_spec if isinstance(c, (list, tuple)) and len(c) >= 3
        ]
        if not waypoints:
            arr = np.repeat(np.array([fallback_rgb], dtype=np.float32), len(dense_s), axis=0)
            return arr, False
        if len(waypoints) == 1:
            return np.repeat(np.array(waypoints, dtype=np.float32), len(dense_s), axis=0), False
        src_s = ctrl_s if len(waypoints) == len(ctrl_s) else np.linspace(0.0, 1.0, len(waypoints), dtype=np.float32)
        arr = np.array(waypoints, dtype=np.float32)
        r = np.interp(dense_s, src_s, arr[:, 0])
        g = np.interp(dense_s, src_s, arr[:, 1])
        b = np.interp(dense_s, src_s, arr[:, 2])
        return np.stack([r, g, b], axis=1).astype(np.float32), True
    arr = np.repeat(np.array([fallback_rgb], dtype=np.float32), len(dense_s), axis=0)
    return arr, False


def densify_rich_stroke(
    pts: list[tuple[float, float, float]],
    max_step_px: float,
    w: int,
    h: int,
    *,
    sharp: bool = False,
    taper: bool = True,
    organic: float = 0.35,
    tilt: Any = None,
    tilt_strength: float = 0.35,
    speed: Any = None,
    ink: Any = None,
    water: Any = None,
    rotation: Any = None,
    width: Any = None,
    color: Any = None,
    fallback_rgb: tuple[int, int, int] = (25, 25, 30),
    base_size_px: float = 12.0,
    seed: int = 0,
    paint_load: float = 1.0,
) -> dict[str, Any]:
    """Densify a stroke with optional sparse per-point controls.

    Explicitly specified parameters are interpolated along arc-length and never
    overwritten by automatic taper, velocity, or depletion heuristics.
    """
    ctrl_s = _arc_fractions([(p[0] * w, p[1] * h) for p in pts])
    arr6 = _densify_polyline(
        pts,
        max_step_px=max_step_px,
        w=w,
        h=h,
        sharp=sharp,
        taper=taper,
        organic=organic,
        tilt_strength=float(tilt) if isinstance(tilt, (int, float)) else tilt_strength,
        seed=seed,
        paint_load=1.0 if ink is not None else paint_load,
    )
    dense_s = _arc_fractions([(float(row[0]), float(row[1])) for row in arr6])

    speed_arr, has_speed = _interp_sparse_1d(speed, ctrl_s, dense_s, 0.5, clamp=(0.02, 4.0))
    if has_speed:
        # Higher speed -> shorter dtime per step; never overwritten by bell-curve dt
        arr6[:, 3] = np.clip(0.024 / np.maximum(0.08, speed_arr), 0.003, 0.25).astype(np.float32)

    tilt_2d, has_tilt_2d = _interp_sparse_2d(tilt, ctrl_s, dense_s)
    if has_tilt_2d and tilt_2d is not None:
        arr6[:, 4] = np.clip(tilt_2d[:, 0], -1.0, 1.0)
        arr6[:, 5] = np.clip(tilt_2d[:, 1], -1.0, 1.0)
    elif isinstance(tilt, (list, tuple)) and tilt and isinstance(tilt[0], (int, float)):
        # 1D scalar tilt list along stroke
        tilt_1d, _ = _interp_sparse_1d(tilt, ctrl_s, dense_s, tilt_strength, clamp=(0.0, 1.0))
        # Scale tangent tilt smoothly
        for i in range(len(arr6)):
            arr6[i, 4] = max(-1.0, min(1.0, arr6[i, 4] * float(tilt_1d[i]) / max(0.05, tilt_strength)))
            arr6[i, 5] = max(-1.0, min(1.0, arr6[i, 5] * float(tilt_1d[i]) / max(0.05, tilt_strength)))

    default_ink = float(paint_load) if paint_load < 0.99 else 0.85
    ink_arr, has_ink = _interp_sparse_1d(ink, ctrl_s, dense_s, default_ink, clamp=(0.0, 1.0))
    water_arr, has_water = _interp_sparse_1d(water, ctrl_s, dense_s, 0.45, clamp=(0.0, 1.0))
    rot_arr, has_rot = _interp_sparse_1d(rotation, ctrl_s, dense_s, 0.0)
    if not has_rot:
        # Derive natural tangent angle (deg) when rotation is omitted
        dx = np.gradient(arr6[:, 0])
        dy = np.gradient(arr6[:, 1])
        rot_arr = np.degrees(np.arctan2(dy, dx)).astype(np.float32)

    default_w = np.clip(arr6[:, 2], 0.05, 1.0) * float(base_size_px)
    width_arr, has_width = _interp_sparse_1d(width, ctrl_s, dense_s, float(base_size_px), clamp=(0.5, 512.0))
    if not has_width:
        width_arr = default_w.astype(np.float32)
    else:
        # Restore un-tapered raw pressure if width is explicitly overriding radius
        pass

    color_arr, has_color = _interp_sparse_color(color, ctrl_s, dense_s, fallback_rgb=fallback_rgb)

    return {
        "points_6": arr6,
        "speed": speed_arr,
        "ink": ink_arr,
        "water": water_arr,
        "rotation": rot_arr,
        "width_px": width_arr,
        "color_rgb": color_arr,
        "explicit": {
            "speed": has_speed,
            "tilt": has_tilt_2d or isinstance(tilt, (list, tuple)),
            "ink": has_ink,
            "water": has_water,
            "rotation": has_rot,
            "width": has_width,
            "color": has_color,
        },
    }


@dataclass
class LayerMeta:
    name: str
    ptr: int
    mix_mode: str = "normal"
    opacity: float = 1.0
    visible: bool = True
    has_clipping: bool = False
    dirty: bool = True
    cached_rgba: np.ndarray | None = None
    oil: np.ndarray | None = None  # H x W x (height, wetness)


def _km_pigment_mix(base_rgb: np.ndarray, src_rgb: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Kubelka-Munk subtractive pigment mixing (blue+yellow->green, clean skin shadows)."""
    r1 = np.clip(base_rgb, 0.004, 0.996)
    r2 = np.clip(src_rgb, 0.004, 0.996)
    ks1 = ((1.0 - r1) ** 2) / (2.0 * r1)
    ks2 = ((1.0 - r2) ** 2) / (2.0 * r2)
    ks = ks1 * (1.0 - weight) + ks2 * weight
    return np.clip(1.0 + ks - np.sqrt(ks * ks + 2.0 * ks), 0.0, 1.0)


def _blend_layer(base_rgb: np.ndarray, layer_rgba: np.ndarray, mix_mode: str, opacity: float) -> np.ndarray:
    """Composite straight-alpha uint8 layer_rgba onto float32 base_rgb (0..1)."""
    a = (layer_rgba[:, :, 3:4].astype(np.float32) / 255.0) * opacity
    if np.max(a) <= 1e-5:
        return base_rgb
    src = layer_rgba[:, :, :3].astype(np.float32) / 255.0

    if mix_mode == "pigment":
        return _km_pigment_mix(base_rgb, src, a)
    if mix_mode == "multiply":
        blended = base_rgb * src
    elif mix_mode == "screen":
        blended = 1.0 - (1.0 - base_rgb) * (1.0 - src)
    elif mix_mode == "overlay":
        low = 2.0 * base_rgb * src
        high = 1.0 - 2.0 * (1.0 - base_rgb) * (1.0 - src)
        blended = np.where(base_rgb < 0.5, low, high)
    elif mix_mode == "darken":
        blended = np.minimum(base_rgb, src)
    elif mix_mode == "lighten":
        blended = np.maximum(base_rgb, src)
    elif mix_mode == "add":
        blended = np.clip(base_rgb + src, 0.0, 1.0)
    elif mix_mode == "color_dodge":
        blended = np.clip(base_rgb / np.maximum(0.02, 1.0 - src), 0.0, 1.0)
    elif mix_mode == "soft_light":
        blended = np.where(
            src <= 0.5,
            base_rgb - (1.0 - 2.0 * src) * base_rgb * (1.0 - base_rgb),
            base_rgb + (2.0 * src - 1.0) * (np.sqrt(np.clip(base_rgb, 0.0, 1.0)) - base_rgb),
        )
    else:
        blended = src

    return base_rgb * (1.0 - a) + blended * a


def _build_canvas_grain(h: int, w: int, seed: int = 1337) -> np.ndarray:
    """Generate procedural linen canvas weave + paper fiber tooth in [-1, 1] float32 (H, W, 1)."""
    rng = np.random.default_rng(seed)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    warp = np.sin(xx * (2.0 * math.pi / 5.0))
    weft = np.sin(yy * (2.0 * math.pi / 5.0))
    weave = 0.55 * warp * weft + 0.25 * (warp + weft) * 0.5
    fiber = rng.normal(0.0, 0.55, size=(h, w)).astype(np.float32)
    grain = np.clip(0.5 * weave + 0.5 * fiber, -1.0, 1.0)
    return grain[..., None]


def _build_watercolor_grain(h: int, w: int, seed: int = 2026) -> np.ndarray:
    """Generate procedural cold-pressed watercolor paper tooth (multi-scale dimples + cotton fiber)."""
    rng = np.random.default_rng(seed)
    coarse = cv2.GaussianBlur(rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32), (0, 0), sigmaX=5.5)
    medium = cv2.GaussianBlur(rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32), (0, 0), sigmaX=1.8)
    fine = rng.normal(0.0, 0.45, size=(h, w)).astype(np.float32)
    # Normalize each octave so dimple contrast is consistent regardless of resolution
    coarse = coarse / max(1e-5, float(coarse.std()))
    medium = medium / max(1e-5, float(medium.std()))
    grain = np.clip(0.45 * coarse + 0.35 * medium + 0.20 * fine, -1.5, 1.5) / 1.5
    return grain[..., None].astype(np.float32)


