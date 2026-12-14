"""Structured Scene IR (compact scene.json) and Photo Reconstruction primitive renderers.

Provides resolution-independent vector/surface primitives that render onto
MyPaintCanvas layers while preserving editable parameters in compact JSON:
  - curve: sub-pixel anti-aliased path with variable width, gradient & feather
  - gradient_mesh: scatter (TPS/RBF) and Coons/bicubic patch surface interpolation
  - gaussian_splat: anisotropic 2D Gaussian ellipses (single or compact batch)
  - fit_gradient_mesh / fit_gaussian_splats: budget-constrained auto-fitting from reference
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _parse_color(c: str | list[int] | tuple[int, ...]) -> tuple[int, int, int]:
    """Parse '#RRGGBB' or [R, G, B] into clamped integer RGB tuple."""
    if isinstance(c, str):
        s = c.strip().lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) >= 6:
            return (
                int(s[0:2], 16),
                int(s[2:4], 16),
                int(s[4:6], 16),
            )
        return (0, 0, 0)
    return (
        max(0, min(255, int(c[0]))),
        max(0, min(255, int(c[1]))),
        max(0, min(255, int(c[2]))),
    )


def _color_to_hex(rgb: tuple[int, int, int] | list[int]) -> str:
    return f"#{int(rgb[0]):02X}{int(rgb[1]):02X}{int(rgb[2]):02X}"


def _sample_bezier_path(path: Any, w: int, h: int) -> list[tuple[float, float]]:
    """Normalize polyline, quadratic bezier, or cubic bezier into pixel-space points."""
    if isinstance(path, dict):
        if "cubic" in path or ("x3" in path and "x2" in path):
            d = path.get("cubic", path)
            p0 = (float(d["x0"]) * w, float(d["y0"]) * h)
            p1 = (float(d["x1"]) * w, float(d["y1"]) * h)
            p2 = (float(d["x2"]) * w, float(d["y2"]) * h)
            p3 = (float(d["x3"]) * w, float(d["y3"]) * h)
            est = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) + math.hypot(p2[0] - p1[0], p2[1] - p1[1]) + math.hypot(p3[0] - p2[0], p3[1] - p2[1])
            steps = max(16, min(240, int(math.ceil(est * 0.75))))
            pts = []
            for i in range(steps + 1):
                t = i / steps
                mt = 1.0 - t
                x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
                y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
                pts.append((x, y))
            return pts
        if "quad" in path or ("cx" in path and "x1" in path):
            d = path.get("quad", path)
            p0 = (float(d["x0"]) * w, float(d["y0"]) * h)
            pc = (float(d["cx"]) * w, float(d["cy"]) * h)
            p1 = (float(d["x1"]) * w, float(d["y1"]) * h)
            est = math.hypot(pc[0] - p0[0], pc[1] - p0[1]) + math.hypot(p1[0] - pc[0], p1[1] - pc[1])
            steps = max(12, min(180, int(math.ceil(est * 0.75))))
            pts = []
            for i in range(steps + 1):
                t = i / steps
                mt = 1.0 - t
                x = mt * mt * p0[0] + 2 * mt * t * pc[0] + t * t * p1[0]
                y = mt * mt * p0[1] + 2 * mt * t * pc[1] + t * t * p1[1]
                pts.append((x, y))
            return pts
        if "points" in path:
            path = path["points"]

    if isinstance(path, (list, tuple)):
        return [(float(p[0]) * w, float(p[1]) * h) for p in path if len(p) >= 2]
    return []


def render_curve_rgba(
    w: int,
    h: int,
    path: Any,
    width: float | list[float] = 1.0,
    color: str | list[Any] = "#1A1A1A",
    opacity: float | list[float] = 1.0,
    feather: float = 0.5,
    scale: float = 1.0,
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Render a sub-pixel anti-aliased curve into a tight bounding-box RGBA patch.

    Returns ((x0, y0, x1, y1), patch_rgba_uint8) or None if empty.
    """
    pts = _sample_bezier_path(path, w, h)
    if len(pts) < 2:
        return None

    pts_arr = np.asarray(pts, dtype=np.float32)
    # Cumulative arc-length parameter t in [0, 1]
    seg_vecs = pts_arr[1:] - pts_arr[:-1]
    seg_lens = np.hypot(seg_vecs[:, 0], seg_vecs[:, 1])
    total_len = float(np.sum(seg_lens))
    if total_len < 1e-4:
        return None
    t_nodes = np.zeros(len(pts_arr), dtype=np.float32)
    t_nodes[1:] = np.cumsum(seg_lens) / total_len

    # Width per vertex (scaled by resolution multiplier)
    if isinstance(width, (list, tuple)) and len(width) >= 2:
        w_vals = np.interp(t_nodes, np.linspace(0.0, 1.0, len(width)), [float(x) * scale for x in width]).astype(np.float32)
    else:
        w_vals = np.full(len(pts_arr), float(width) * scale, dtype=np.float32)
    w_vals = np.maximum(0.1, w_vals)

    # Opacity per vertex
    if isinstance(opacity, (list, tuple)) and len(opacity) >= 2:
        op_vals = np.interp(t_nodes, np.linspace(0.0, 1.0, len(opacity)), [float(x) for x in opacity]).astype(np.float32)
    else:
        op_vals = np.full(len(pts_arr), float(opacity), dtype=np.float32)
    op_vals = np.clip(op_vals, 0.0, 1.0)

    # Color per vertex
    if isinstance(color, (list, tuple)) and len(color) >= 2 and not isinstance(color[0], (int, float)):
        parsed = np.asarray([_parse_color(c) for c in color], dtype=np.float32)
        c_t = np.linspace(0.0, 1.0, len(parsed))
        col_vals = np.stack([
            np.interp(t_nodes, c_t, parsed[:, 0]),
            np.interp(t_nodes, c_t, parsed[:, 1]),
            np.interp(t_nodes, c_t, parsed[:, 2]),
        ], axis=-1).astype(np.float32)
    else:
        rgb = _parse_color(color)  # type: ignore[arg-type]
        col_vals = np.tile(np.asarray(rgb, dtype=np.float32), (len(pts_arr), 1))

    eff_feather = max(0.35, float(feather) * scale)
    pad = int(math.ceil(float(np.max(w_vals)) * 0.5 + eff_feather + 2.0))
    x0 = max(0, int(math.floor(float(np.min(pts_arr[:, 0])))) - pad)
    y0 = max(0, int(math.floor(float(np.min(pts_arr[:, 1])))) - pad)
    x1 = min(w, int(math.ceil(float(np.max(pts_arr[:, 0])))) + pad + 1)
    y1 = min(h, int(math.ceil(float(np.max(pts_arr[:, 1])))) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return None

    bw, bh = x1 - x0, y1 - y0
    gx, gy = np.meshgrid(
        np.arange(x0, x1, dtype=np.float32) + 0.5,
        np.arange(y0, y1, dtype=np.float32) + 0.5,
    )

    min_d = np.full((bh, bw), 1e9, dtype=np.float32)
    best_r = np.zeros((bh, bw), dtype=np.float32)
    best_op = np.zeros((bh, bw), dtype=np.float32)
    best_col = np.zeros((bh, bw, 3), dtype=np.float32)

    for i in range(len(pts_arr) - 1):
        ax, ay = pts_arr[i]
        bx, by = pts_arr[i + 1]
        vx, vy = bx - ax, by - ay
        l2 = vx * vx + vy * vy
        if l2 < 1e-8:
            continue
        proj = np.clip(((gx - ax) * vx + (gy - ay) * vy) / l2, 0.0, 1.0)
        cx = ax + proj * vx
        cy = ay + proj * vy
        d = np.hypot(gx - cx, gy - cy)
        mask = d < min_d
        if np.any(mask):
            min_d = np.where(mask, d, min_d)
            r_seg = (w_vals[i] * (1.0 - proj) + w_vals[i + 1] * proj) * 0.5
            op_seg = op_vals[i] * (1.0 - proj) + op_vals[i + 1] * proj
            best_r = np.where(mask, r_seg, best_r)
            best_op = np.where(mask, op_seg, best_op)
            for ch in range(3):
                c_seg = col_vals[i, ch] * (1.0 - proj) + col_vals[i + 1, ch] * proj
                best_col[:, :, ch] = np.where(mask, c_seg, best_col[:, :, ch])

    # Smooth SDF coverage with proper >=1.2px anti-aliasing band + optional feather
    aa_band = 1.2 + max(0.0, float(feather) * scale)
    # Sub-pixel energy conservation: keep min effective radius 0.55px for smooth AA,
    # and attenuate peak opacity proportionally when stroke width < 1.1px.
    eff_r = np.maximum(best_r, 0.55)
    subpx_gain = np.minimum(1.0, (best_r * 2.0) / 1.1)
    edge = np.clip((eff_r + aa_band * 0.5 - min_d) / aa_band, 0.0, 1.0)
    alpha = edge * edge * (3.0 - 2.0 * edge) * best_op * np.maximum(0.35, subpx_gain)
    alpha = np.clip(alpha, 0.0, 1.0)

    patch = np.zeros((bh, bw, 4), dtype=np.uint8)
    patch[:, :, :3] = np.clip(np.rint(best_col), 0, 255).astype(np.uint8)
    patch[:, :, 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    return (x0, y0, x1, y1), patch


def _solve_tps_rgb(pts_xy: np.ndarray, cols_rgb: np.ndarray, gx: np.ndarray, gy: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    """Thin-Plate Spline (TPS) smooth C^2 interpolation for scattered 2D control points."""
    n = len(pts_xy)
    if n == 0:
        return np.zeros((gx.shape[0], gx.shape[1], 3), dtype=np.float32)
    if n == 1:
        out = np.zeros((gx.shape[0], gx.shape[1], 3), dtype=np.float32)
        out[:, :] = cols_rgb[0]
        return out
    if n < 4:
        # Inverse-distance weighting fallback for < 4 points
        dx = gx[:, :, None] - pts_xy[None, None, :, 0]
        dy = gy[:, :, None] - pts_xy[None, None, :, 1]
        w = 1.0 / (dx * dx + dy * dy + 1e-4)
        w /= np.sum(w, axis=-1, keepdims=True)
        return np.einsum("hwk,kc->hwc", w, cols_rgb)

    diff = pts_xy[:, None, :] - pts_xy[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    K = np.where(r2 > 1e-12, 0.5 * r2 * np.log(np.maximum(r2, 1e-12)), 0.0)
    K += np.eye(n, dtype=np.float64) * reg
    P = np.column_stack([np.ones(n, dtype=np.float64), pts_xy.astype(np.float64)])
    A = np.zeros((n + 3, n + 3), dtype=np.float64)
    A[:n, :n] = K
    A[:n, n:] = P
    A[n:, :n] = P.T
    B = np.zeros((n + 3, 3), dtype=np.float64)
    B[:n, :] = cols_rgb.astype(np.float64)

    coeffs, _, _, _ = np.linalg.lstsq(A, B, rcond=None)
    w_tps = coeffs[:n, :]
    a_aff = coeffs[n:, :]

    # Evaluate on grid
    dx = gx[:, :, None].astype(np.float64) - pts_xy[None, None, :, 0]
    dy = gy[:, :, None].astype(np.float64) - pts_xy[None, None, :, 1]
    gr2 = dx * dx + dy * dy
    gK = np.where(gr2 > 1e-12, 0.5 * gr2 * np.log(np.maximum(gr2, 1e-12)), 0.0)
    rgb = np.einsum("hwk,kc->hwc", gK, w_tps) + a_aff[0] + gx[:, :, None] * a_aff[1] + gy[:, :, None] * a_aff[2]
    return np.clip(rgb, 0.0, 255.0).astype(np.float32)


MAX_REGULAR_COONS_POINTS = 256


def _is_deformed_coons_grid(grid: list[Any]) -> bool:
    if not grid or not isinstance(grid[0], (list, tuple)) or not grid[0]:
        return False
    cell = grid[0][0]
    return isinstance(cell, (list, tuple)) and len(cell) >= 3 and isinstance(cell[0], (int, float))


def _count_mesh_points(control_points: list[Any], mesh_mode: str) -> tuple[int, int | None, int | None]:
    """Return (total_points, rows, cols) accurately for scatter, adaptive, and 2D coons grids."""
    if not control_points:
        return 0, None, None
    if mesh_mode == "coons" and isinstance(control_points[0], (list, tuple)):
        first = control_points[0][0] if control_points[0] else None
        # 2D grid if elements are color strings OR [x, y, color] triples
        if isinstance(first, str) or (isinstance(first, (list, tuple)) and len(first) >= 3):
            rows = len(control_points)
            cols = len(control_points[0]) if rows > 0 else 0
            return rows * cols, rows, cols
    return len(control_points), None, None


def _rasterize_tri_mesh(
    tri_xy: np.ndarray,
    tri_rgb: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    w: int,
    h: int,
    fallback_pts: np.ndarray | None = None,
    fallback_cols: np.ndarray | None = None,
) -> np.ndarray:
    """Rasterize 2D triangles with exact barycentric RGB interpolation over [x0:x1, y0:y1]."""
    bh, bw = y1 - y0, x1 - x0
    out = np.zeros((bh, bw, 3), dtype=np.float32)
    covered = np.zeros((bh, bw), dtype=bool)

    # Convert normalized [0..1] triangle vertices to local patch pixel space (pixel-center aligned)
    px_tris = tri_xy.copy()
    px_tris[:, :, 0] = px_tris[:, :, 0] * w - 0.5 - x0
    px_tris[:, :, 1] = px_tris[:, :, 1] * h - 0.5 - y0

    for idx in range(len(px_tris)):
        v0, v1, v2 = px_tris[idx, 0], px_tris[idx, 1], px_tris[idx, 2]
        c0, c1, c2 = tri_rgb[idx, 0], tri_rgb[idx, 1], tri_rgb[idx, 2]

        tx0 = max(0, int(math.floor(min(v0[0], v1[0], v2[0]))))
        ty0 = max(0, int(math.floor(min(v0[1], v1[1], v2[1]))))
        tx1 = min(bw, int(math.ceil(max(v0[0], v1[0], v2[0]))) + 1)
        ty1 = min(bh, int(math.ceil(max(v0[1], v1[1], v2[1]))) + 1)
        if tx1 <= tx0 or ty1 <= ty0:
            continue

        denom = (v1[1] - v2[1]) * (v0[0] - v2[0]) + (v2[0] - v1[0]) * (v0[1] - v2[1])
        if abs(denom) < 1e-8:
            continue

        gx, gy = np.meshgrid(
            np.arange(tx0, tx1, dtype=np.float32),
            np.arange(ty0, ty1, dtype=np.float32),
        )
        w0 = ((v1[1] - v2[1]) * (gx - v2[0]) + (v2[0] - v1[0]) * (gy - v2[1])) / denom
        w1 = ((v2[1] - v0[1]) * (gx - v2[0]) + (v0[0] - v2[0]) * (gy - v2[1])) / denom
        w2 = 1.0 - w0 - w1

        eps = -1e-4
        inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        if not np.any(inside):
            continue

        w0c = np.clip(w0, 0.0, 1.0)
        w1c = np.clip(w1, 0.0, 1.0)
        w2c = np.clip(w2, 0.0, 1.0)
        ws = np.maximum(1e-6, w0c + w1c + w2c)
        w0c /= ws
        w1c /= ws
        w2c /= ws

        sub_out = out[ty0:ty1, tx0:tx1]
        sub_cov = covered[ty0:ty1, tx0:tx1]
        for ch in range(3):
            val = w0c * c0[ch] + w1c * c1[ch] + w2c * c2[ch]
            sub_out[:, :, ch] = np.where(inside, val, sub_out[:, :, ch])
        sub_cov |= inside

    # Fill pixels outside convex hull (if mask extends slightly past points) via nearest control point
    if not np.all(covered) and fallback_pts is not None and fallback_cols is not None and len(fallback_pts) > 0:
        uy, ux = np.where(~covered)
        nx = (ux.astype(np.float64) + x0 + 0.5) / float(w)
        ny = (uy.astype(np.float64) + y0 + 0.5) / float(h)
        dx = nx[:, None] - fallback_pts[None, :, 0]
        dy = ny[:, None] - fallback_pts[None, :, 1]
        nearest = np.argmin(dx * dx + dy * dy, axis=1)
        out[uy, ux] = fallback_cols[nearest].astype(np.float32)

    return np.clip(out, 0.0, 255.0).astype(np.float32)


def _build_delaunay_triangles(pts_xy: np.ndarray) -> list[tuple[int, int, int]]:
    """Return Delaunay triangle vertex index triples for normalized 2D points."""
    subdiv = cv2.Subdiv2D((-0.5, -0.5, 2.0, 2.0))
    pt_map: dict[tuple[float, float], int] = {}
    for i, (px, py) in enumerate(pts_xy):
        fx = float(np.clip(px, -0.49, 1.49))
        fy = float(np.clip(py, -0.49, 1.49))
        subdiv.insert((fx, fy))
        pt_map[(round(fx, 6), round(fy, 6))] = i

    tris: list[tuple[int, int, int]] = []
    for t in subdiv.getTriangleList():
        p0 = (round(float(t[0]), 6), round(float(t[1]), 6))
        p1 = (round(float(t[2]), 6), round(float(t[3]), 6))
        p2 = (round(float(t[4]), 6), round(float(t[5]), 6))
        i0, i1, i2 = pt_map.get(p0), pt_map.get(p1), pt_map.get(p2)
        if i0 is not None and i1 is not None and i2 is not None:
            tris.append((i0, i1, i2))
    return tris


def _eval_adaptive_tri_mesh(
    pts_xy: np.ndarray,
    cols_rgb: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    w: int,
    h: int,
) -> np.ndarray:
    """Delaunay triangulation + barycentric interpolation for adaptive feature-aware meshes."""
    if len(pts_xy) < 3:
        gx, gy = np.meshgrid(
            (np.arange(x0, x1, dtype=np.float64) + 0.5) / float(w),
            (np.arange(y0, y1, dtype=np.float64) + 0.5) / float(h),
        )
        return _solve_tps_rgb(pts_xy, cols_rgb, gx, gy)

    tris = _build_delaunay_triangles(pts_xy)
    if not tris:
        gx, gy = np.meshgrid(
            (np.arange(x0, x1, dtype=np.float64) + 0.5) / float(w),
            (np.arange(y0, y1, dtype=np.float64) + 0.5) / float(h),
        )
        return _solve_tps_rgb(pts_xy, cols_rgb, gx, gy)

    tri_xy_list = [[pts_xy[i0].tolist(), pts_xy[i1].tolist(), pts_xy[i2].tolist()] for i0, i1, i2 in tris]
    tri_rgb_list = [[cols_rgb[i0], cols_rgb[i1], cols_rgb[i2]] for i0, i1, i2 in tris]
    return _rasterize_tri_mesh(
        np.asarray(tri_xy_list, dtype=np.float32),
        np.asarray(tri_rgb_list, dtype=np.float32),
        x0, y0, x1, y1, w, h,
        fallback_pts=pts_xy,
        fallback_cols=cols_rgb,
    )


def _eval_deformed_coons(
    grid: list[list[Any]],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    w: int,
    h: int,
) -> np.ndarray:
    """True deformable Coons/bicubic patch mesh from a 2D grid of [x, y, color] control points."""
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    if rows < 2 or cols < 2:
        return np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)

    xy_ctrl = np.zeros((rows, cols, 2), dtype=np.float32)
    rgb_ctrl = np.zeros((rows, cols, 3), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            cell = grid[r][c]
            xy_ctrl[r, c] = [float(cell[0]), float(cell[1])]
            rgb_ctrl[r, c] = _parse_color(cell[2])

    # Upsample parametric (u, v) grid smoothly with bicubic interpolation so curved patches
    # follow facial/object contours cleanly at any output scale.
    sub_r = max(rows, min(48, (rows - 1) * 6 + 1))
    sub_c = max(cols, min(48, (cols - 1) * 6 + 1))
    interp = cv2.INTER_CUBIC if (rows >= 4 and cols >= 4) else cv2.INTER_LINEAR
    xy_fine = cv2.resize(xy_ctrl, (sub_c, sub_r), interpolation=interp)
    rgb_fine = np.clip(cv2.resize(rgb_ctrl, (sub_c, sub_r), interpolation=interp), 0.0, 255.0)

    tris_xy: list[list[np.ndarray]] = []
    tris_rgb: list[list[np.ndarray]] = []
    for r in range(sub_r - 1):
        for c in range(sub_c - 1):
            p00, p01 = xy_fine[r, c], xy_fine[r, c + 1]
            p10, p11 = xy_fine[r + 1, c], xy_fine[r + 1, c + 1]
            c00, c01 = rgb_fine[r, c], rgb_fine[r, c + 1]
            c10, c11 = rgb_fine[r + 1, c], rgb_fine[r + 1, c + 1]
            tris_xy.append([p00, p01, p11])
            tris_rgb.append([c00, c01, c11])
            tris_xy.append([p00, p11, p10])
            tris_rgb.append([c00, c11, c10])

    return _rasterize_tri_mesh(
        np.asarray(tris_xy, dtype=np.float32),
        np.asarray(tris_rgb, dtype=np.float32),
        x0, y0, x1, y1, w, h,
        fallback_pts=xy_ctrl.reshape(-1, 2).astype(np.float64),
        fallback_cols=rgb_ctrl.reshape(-1, 3).astype(np.float64),
    )


def _eval_coons_grid(
    grid: list[list[Any]],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    w: int,
    h: int,
    geom_bounds: tuple[float, float, float, float],
) -> np.ndarray:
    """Resolution-consistent bicubic interpolation over a bounded M x N color grid."""
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    if rows < 2 or cols < 2:
        return np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)
    if rows * cols > MAX_REGULAR_COONS_POINTS:
        raise ValueError(
            f"Regular color-only Coons grid ({rows}x{cols}={rows*cols} pts) exceeds limit {MAX_REGULAR_COONS_POINTS}; "
            "use mesh_mode='adaptive' or deformable [x,y,color] Coons to avoid low-res pixel sampling."
        )
    ctrl = np.zeros((rows, cols, 3), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            cell = grid[r][c]
            col_val = cell[2] if (isinstance(cell, (list, tuple)) and len(cell) >= 3) else cell
            ctrl[r, c] = _parse_color(col_val)

    gx0, gy0, gx1, gy1 = geom_bounds
    span_x = max(1e-6, gx1 - gx0)
    span_y = max(1e-6, gy1 - gy0)
    # Sample using exact normalized pixel centers mapped into [0..cols-1, 0..rows-1]
    u = ((np.arange(x0, x1, dtype=np.float32) + 0.5) / float(w) - gx0) / span_x * (cols - 1)
    v = ((np.arange(y0, y1, dtype=np.float32) + 0.5) / float(h) - gy0) / span_y * (rows - 1)
    map_x, map_y = np.meshgrid(np.clip(u, 0.0, cols - 1.0), np.clip(v, 0.0, rows - 1.0))
    interp = cv2.INTER_CUBIC if (rows >= 4 and cols >= 4) else cv2.INTER_LINEAR
    out = cv2.remap(ctrl, map_x, map_y, interpolation=interp, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def render_gradient_mesh_rgba(
    w: int,
    h: int,
    control_points: list[Any],
    mesh_mode: str = "scatter",
    region_poly: list[list[float]] | None = None,
    selection_mask: np.ndarray | None = None,
    feather: float = 0.02,
    opacity: float = 1.0,
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Render a Gradient Mesh ('scatter', 'adaptive', 'coons' regular/deformed) into a bbox RGBA patch."""
    if not control_points:
        return None

    # Determine region mask in [0..1] float and scale-invariant geometry bounds
    mask_full: np.ndarray | None = None
    geom_bounds = (0.0, 0.0, 1.0, 1.0)
    if region_poly and len(region_poly) >= 3:
        pxs = [float(p[0]) for p in region_poly]
        pys = [float(p[1]) for p in region_poly]
        geom_bounds = (min(pxs), min(pys), max(pxs), max(pys))
        # 4x supersampled polygon rasterization for smooth anti-aliased edges
        ss = 4
        mask_ss = np.zeros((h * ss, w * ss), dtype=np.uint8)
        poly_px = np.asarray(
            [[int(round(p[0] * w * ss)), int(round(p[1] * h * ss))] for p in region_poly],
            dtype=np.int32,
        )
        cv2.fillPoly(mask_ss, [poly_px], 255)
        mask_u8 = cv2.resize(mask_ss, (w, h), interpolation=cv2.INTER_AREA)
        mask_full = mask_u8.astype(np.float32) / 255.0
    if selection_mask is not None:
        sel = selection_mask[:, :, 0] if selection_mask.ndim == 3 else selection_mask
        mask_full = sel.astype(np.float32) if mask_full is None else (mask_full * sel.astype(np.float32))

    if mask_full is not None:
        ys, xs = np.where(mask_full > 1e-3)
        if len(xs) == 0:
            return None
        if not region_poly:
            geom_bounds = (
                float(xs.min()) / float(w),
                float(ys.min()) / float(h),
                float(xs.max() + 1) / float(w),
                float(ys.max() + 1) / float(h),
            )
        sigma = max(0.0, float(feather) * float(min(w, h)) * 0.5)
        pad = int(math.ceil(sigma * 3.0)) + 2
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(w, int(xs.max()) + pad + 1)
        y1 = min(h, int(ys.max()) + pad + 1)
        sub_mask = mask_full[y0:y1, x0:x1]
        if sigma >= 0.25:
            k = max(3, int(math.ceil(sigma * 6.0)) | 1)
            sub_mask = cv2.GaussianBlur(sub_mask, (k, k), sigmaX=sigma)
    else:
        x0, y0, x1, y1 = 0, 0, w, h
        sub_mask = np.ones((h, w), dtype=np.float32)

    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0:
        return None

    if mesh_mode == "coons" and isinstance(control_points[0], (list, tuple)):
        if _is_deformed_coons_grid(control_points):
            rgb = _eval_deformed_coons(control_points, x0, y0, x1, y1, w, h)
        else:
            rgb = _eval_coons_grid(control_points, x0, y0, x1, y1, w, h, geom_bounds)
    elif mesh_mode == "adaptive":
        pts_xy = np.asarray([[float(p[0]), float(p[1])] for p in control_points], dtype=np.float64)
        cols_rgb = np.asarray([_parse_color(p[2]) for p in control_points], dtype=np.float64)
        rgb = _eval_adaptive_tri_mesh(pts_xy, cols_rgb, x0, y0, x1, y1, w, h)
    else:
        pts_xy = np.asarray([[float(p[0]), float(p[1])] for p in control_points], dtype=np.float64)
        cols_rgb = np.asarray([_parse_color(p[2]) for p in control_points], dtype=np.float64)
        gx, gy = np.meshgrid(
            (np.arange(x0, x1, dtype=np.float64) + 0.5) / float(w),
            (np.arange(y0, y1, dtype=np.float64) + 0.5) / float(h),
        )
        rgb = _solve_tps_rgb(pts_xy, cols_rgb, gx, gy)

    alpha = np.clip(sub_mask * float(opacity), 0.0, 1.0)
    patch = np.zeros((bh, bw, 4), dtype=np.uint8)
    patch[:, :, :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    patch[:, :, 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    return (x0, y0, x1, y1), patch


def fit_gradient_mesh(
    ref_rgb: np.ndarray,
    mask: np.ndarray | None = None,
    max_points: int = 24,
    min_spacing_px: int = 12,
    mode: str = "scatter",
) -> dict[str, Any]:
    """Fit scatter or feature-aware adaptive mesh control points within a soft budget."""
    h, w = ref_rgb.shape[:2]
    if mask is None:
        valid = np.ones((h, w), dtype=bool)
    else:
        m2 = mask[:, :, 0] if mask.ndim == 3 else mask
        valid = m2 > 0.1
    ys, xs = np.where(valid)
    if len(xs) == 0:
        return {"control_points": [], "mae": 0.0, "rmse": 0.0, "count": 0, "mesh_mode": mode}

    max_cap = 512 if mode == "adaptive" else 128
    budget = max(3, min(max_cap, int(max_points)))
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    cx, cy = int(round(float(xs.mean()))), int(round(float(ys.mean())))
    candidates = [
        (cx, cy),
        (int(xs[np.argmin(xs + ys)]), int(ys[np.argmin(xs + ys)])),
        (int(xs[np.argmax(xs - ys)]), int(ys[np.argmax(xs - ys)])),
        (int(xs[np.argmin(xs - ys)]), int(ys[np.argmin(xs - ys)])),
        (int(xs[np.argmax(xs + ys)]), int(ys[np.argmax(xs + ys)])),
    ]
    chosen: list[tuple[int, int]] = []
    for px, py in candidates:
        if len(chosen) >= budget:
            break
        if all(math.hypot(px - qx, py - qy) >= min_spacing_px for qx, qy in chosen):
            idx = int(np.argmin((xs - px) ** 2 + (ys - py) ** 2))
            chosen.append((int(xs[idx]), int(ys[idx])))

    ds = max(1, min(4, max(x1 - x0, y1 - y0) // 96))
    sub_ref = ref_rgb[y0:y1 + 1:ds, x0:x1 + 1:ds].astype(np.float32)
    sub_valid = valid[y0:y1 + 1:ds, x0:x1 + 1:ds]
    sh, sw = sub_ref.shape[:2]
    gx, gy = np.meshgrid(
        (np.arange(x0, x1 + 1, ds, dtype=np.float64) + 0.5) / float(w),
        (np.arange(y0, y1 + 1, ds, dtype=np.float64) + 0.5) / float(h),
    )

    grad_bonus: np.ndarray | None = None
    if mode == "adaptive":
        gray = cv2.cvtColor(sub_ref.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(sobel_x, sobel_y)
        gmax = float(np.max(gmag))
        grad_bonus = (gmag / gmax * 28.0) if gmax > 1e-4 else np.zeros_like(gmag)

    def _cur_pts() -> tuple[np.ndarray, np.ndarray]:
        pts_xy = np.asarray([[(px + 0.5) / w, (py + 0.5) / h] for px, py in chosen], dtype=np.float64)
        cols = []
        for px, py in chosen:
            patch = ref_rgb[max(0, py - 1):min(h, py + 2), max(0, px - 1):min(w, px + 2)]
            cols.append(np.mean(patch, axis=(0, 1)))
        return pts_xy, np.asarray(cols, dtype=np.float64)

    def _eval_pred(pts_xy: np.ndarray, cols_rgb: np.ndarray) -> np.ndarray:
        if mode == "adaptive":
            fw = max(1, int(math.ceil(w / ds)))
            fh = max(1, int(math.ceil(h / ds)))
            sx0 = int(x0 // ds)
            sy0 = int(y0 // ds)
            return _eval_adaptive_tri_mesh(pts_xy, cols_rgb, sx0, sy0, sx0 + sw, sy0 + sh, fw, fh)
        return _solve_tps_rgb(pts_xy, cols_rgb, gx, gy)

    eff_spacing = max(3, min_spacing_px // 2) if mode == "adaptive" else min_spacing_px
    while len(chosen) < budget:
        pts_xy, cols_rgb = _cur_pts()
        pred = _eval_pred(pts_xy, cols_rgb)
        err = np.mean(np.abs(pred - sub_ref), axis=-1)
        score = (0.72 * err + 0.28 * grad_bonus) if grad_bonus is not None else err
        score = np.where(sub_valid, score, -1.0)
        for px, py in chosen:
            sx, sy = (px - x0) // ds, (py - y0) // ds
            r_ds = max(1, eff_spacing // ds)
            y_lo, y_hi = max(0, sy - r_ds), min(sh, sy + r_ds + 1)
            x_lo, x_hi = max(0, sx - r_ds), min(sw, sx + r_ds + 1)
            score[y_lo:y_hi, x_lo:x_hi] = -1.0
        best_flat = int(np.argmax(score))
        best_val = float(score.flat[best_flat])
        if best_val < 1.5:
            break
        by, bx = divmod(best_flat, sw)
        chosen.append((min(w - 1, x0 + bx * ds), min(h - 1, y0 + by * ds)))

    pts_xy, cols_rgb = _cur_pts()
    pred = _eval_pred(pts_xy, cols_rgb)
    diff = np.abs(pred - sub_ref)[sub_valid]
    mae = float(np.mean(diff)) if diff.size else 0.0
    rmse = float(np.sqrt(np.mean(diff ** 2))) if diff.size else 0.0

    out_pts = [
        [round(float(pts_xy[i, 0]), 4), round(float(pts_xy[i, 1]), 4), _color_to_hex(cols_rgb[i])]
        for i in range(len(chosen))
    ]
    return {
        "control_points": out_pts,
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "count": len(out_pts),
        "mesh_mode": mode,
    }


def normalize_gaussian_splats(splats: list[Any]) -> list[list[Any]]:
    """Normalize single-dict or compact 7-tuple splats into [[cx,cy,rx,ry,rot,hex,op], ...]."""
    out: list[list[Any]] = []
    for item in splats:
        if isinstance(item, dict):
            c = item.get("center", [0.5, 0.5])
            r = item.get("radius", [0.05, 0.05])
            rot = float(item.get("rotation", 0.0))
            col = _color_to_hex(_parse_color(item.get("color", "#000000")))
            op = float(item.get("opacity", 1.0))
            cx, cy, rx, ry = float(c[0]), float(c[1]), float(r[0]), float(r[1])
        elif isinstance(item, (list, tuple)) and len(item) >= 7:
            cx, cy = float(item[0]), float(item[1])
            rx, ry = float(item[2]), float(item[3])
            rot = float(item[4])
            col = _color_to_hex(_parse_color(item[5]))
            op = float(item[6])
        else:
            continue
        out.append([
            round(cx, 5),
            round(cy, 5),
            round(max(1e-5, rx), 5),
            round(max(1e-5, ry), 5),
            round(rot % 180.0, 2),
            col,
            round(max(0.0, min(1.0, op)), 4),
        ])
    return out


def render_gaussian_splats_rgba(
    w: int,
    h: int,
    splats: list[Any],
    opacity: float = 1.0,
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Render sequential alpha-blended 2D anisotropic Gaussian splats into a tight RGBA patch.

    Coordinates (cx, cy) are normalized to [0, 1] of (w, h).
    Radii (rx, ry) are 1-sigma normalized to max(w, h) so ellipses remain isotropic across aspect ratios.
    """
    norm = normalize_gaussian_splats(splats)
    if not norm:
        return None

    ref_dim = float(max(w, h))
    # Accumulate in float32 premultiplied-free straight RGBA over the union bbox
    # First compute exact tight union bbox
    boxes: list[tuple[int, int, int, int, float, float, float, float, float, tuple[int, int, int], float]] = []
    ux0, uy0, ux1, uy1 = w, h, 0, 0
    for cx, cy, rx, ry, rot_deg, col_hex, sp_op in norm:
        eff_op = float(sp_op) * float(opacity)
        if eff_op <= 1e-4:
            continue
        px = cx * w
        py = cy * h
        sx = max(0.35, rx * ref_dim)
        sy = max(0.35, ry * ref_dim)
        rad = math.radians(rot_deg)
        cos_t = math.cos(rad)
        sin_t = math.sin(rad)
        hx = 3.0 * math.hypot(sx * cos_t, sy * sin_t) + 1.0
        hy = 3.0 * math.hypot(sx * sin_t, sy * cos_t) + 1.0
        x0 = max(0, int(math.floor(px - hx)))
        y0 = max(0, int(math.floor(py - hy)))
        x1 = min(w, int(math.ceil(px + hx)) + 1)
        y1 = min(h, int(math.ceil(py + hy)) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        ux0, uy0 = min(ux0, x0), min(uy0, y0)
        ux1, uy1 = max(ux1, x1), max(uy1, y1)
        boxes.append((x0, y0, x1, y1, px, py, sx, sy, rad, _parse_color(col_hex), eff_op))

    if not boxes or ux1 <= ux0 or uy1 <= uy0:
        return None

    pw, ph = ux1 - ux0, uy1 - uy0
    # Use premultiplied float32 accumulation for clean, fast compositing
    acc_rgb = np.zeros((ph, pw, 3), dtype=np.float32)
    acc_a = np.zeros((ph, pw), dtype=np.float32)

    for x0, y0, x1, y1, px, py, sx, sy, rad, rgb, eff_op in boxes:
        cos_t = math.cos(rad)
        sin_t = math.sin(rad)
        xs = (np.arange(x0, x1, dtype=np.float32) + 0.5)[None, :] - float(px)
        ys = (np.arange(y0, y1, dtype=np.float32) + 0.5)[:, None] - float(py)
        u = xs * cos_t + ys * sin_t
        v = -xs * sin_t + ys * cos_t
        d2 = (u / sx) ** 2 + (v / sy) ** 2
        g = np.where(d2 <= 9.0, np.exp(-0.5 * d2), 0.0).astype(np.float32)
        sa = eff_op * g
        inv_sa = 1.0 - sa

        lx0, ly0, lx1, ly1 = x0 - ux0, y0 - uy0, x1 - ux0, y1 - uy0
        sub_rgb = acc_rgb[ly0:ly1, lx0:lx1]
        sub_a = acc_a[ly0:ly1, lx0:lx1]
        col_arr = np.asarray(rgb, dtype=np.float32)
        sub_rgb[:] = sub_rgb * inv_sa[:, :, None] + col_arr * sa[:, :, None]
        sub_a[:] = sa + sub_a * inv_sa

    out = np.zeros((ph, pw, 4), dtype=np.uint8)
    safe_a = np.maximum(acc_a, 1e-6)
    straight_rgb = np.where(acc_a[:, :, None] > 1e-5, acc_rgb / safe_a[:, :, None], 0.0)
    out[:, :, :3] = np.clip(np.rint(straight_rgb), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.rint(acc_a * 255.0), 0, 255).astype(np.uint8)
    return (ux0, uy0, ux1, uy1), out


def _solve_optimal_splat_color(
    canvas_patch: np.ndarray,
    ref_patch: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Closed-form L2-optimal RGB color for a splat with spatial alpha over canvas_patch."""
    a2 = float(np.sum(alpha * alpha))
    if a2 <= 1e-8:
        return np.mean(ref_patch, axis=(0, 1))
    # E(c) = sum( (alpha*(c - C) - (R - C))^2 ) => c* = sum(alpha * (R - (1 - alpha)*C)) / sum(alpha^2)
    target = ref_patch - (1.0 - alpha[:, :, None]) * canvas_patch
    num = np.sum(alpha[:, :, None] * target, axis=(0, 1))
    return np.clip(num / a2, 0.0, 255.0)


def fit_gaussian_splats(
    ref_rgb: np.ndarray,
    base_rgb: np.ndarray | None = None,
    max_splats: int = 500,
    min_radius_px: float = 1.4,
    edge_weight: float = 0.35,
    refine_steps: int = 2,
) -> dict[str, Any]:
    """Fit anisotropic 2D Gaussian splats using multi-scale residual error & local refinement.

    Coarse-to-fine stages progressively reduce minimum splat radii while increasing Sobel
    edge priority, using local structure-tensor orientation + closed-form L2 color +
    coordinate/radius/angle refinement to maximize error reduction per splat.
    """
    h, w = ref_rgb.shape[:2]
    ref_f = ref_rgb.astype(np.float32)
    canvas = np.full((h, w, 3), 255.0, dtype=np.float32) if base_rgb is None else base_rgb.astype(np.float32).copy()
    ref_dim = float(max(w, h))

    # Precompute normalized Sobel edge map for structure-aware weighting
    gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.hypot(gx, gy)
    edge_norm = edge_mag / max(1.0, float(np.percentile(edge_mag, 99.0)))
    edge_norm = np.clip(edge_norm, 0.0, 1.0)

    # Multi-scale coarse-to-fine stages: (budget_fraction, sigma_max_frac, sigma_min_px, stage_edge_boost)
    min_r = max(0.8, float(min_radius_px))
    if base_rgb is None:
        stages = [
            (0.20, 0.35, max(min_r * 5.0, ref_dim * 0.045), 0.0),
            (0.25, 0.14, max(min_r * 2.5, ref_dim * 0.015), 0.30 * edge_weight),
            (0.30, 0.05, max(min_r * 1.5, 2.2), 0.70 * edge_weight),
            (0.25, 0.02, min_r, edge_weight),
        ]
    else:
        # Residual mode over an existing base layer: focus budget on mid-to-micro detail
        stages = [
            (0.12, 0.14, max(min_r * 3.5, ref_dim * 0.020), 0.15 * edge_weight),
            (0.23, 0.06, max(min_r * 2.0, ref_dim * 0.008), 0.45 * edge_weight),
            (0.35, 0.025, max(min_r * 1.3, 1.8), 0.80 * edge_weight),
            (0.30, 0.012, min_r, edge_weight),
        ]

    splats: list[list[Any]] = []
    # Maintain block-max cache (8x8 blocks) for fast peak lookup
    bs = 8
    bh, bw = (h + bs - 1) // bs, (w + bs - 1) // bs

    def _compute_err_map(eb: float) -> np.ndarray:
        mae_px = np.mean(np.abs(ref_f - canvas), axis=2)
        if eb > 0.0:
            return mae_px * (1.0 + eb * edge_norm)
        return mae_px

    def _eval_candidate(
        px: float, py: float, sx: float, sy: float, rad: float, op: float,
    ) -> tuple[float, np.ndarray, tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
        cos_t, sin_t = math.cos(rad), math.sin(rad)
        hx = 3.0 * math.hypot(sx * cos_t, sy * sin_t) + 1.0
        hy = 3.0 * math.hypot(sx * sin_t, sy * cos_t) + 1.0
        x0, y0 = max(0, int(math.floor(px - hx))), max(0, int(math.floor(py - hy)))
        x1, y1 = min(w, int(math.ceil(px + hx)) + 1), min(h, int(math.ceil(py + hy)) + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        xs = (np.arange(x0, x1, dtype=np.float32) + 0.5)[None, :] - float(px)
        ys = (np.arange(y0, y1, dtype=np.float32) + 0.5)[:, None] - float(py)
        u = xs * cos_t + ys * sin_t
        v = -xs * sin_t + ys * cos_t
        d2 = (u / sx) ** 2 + (v / sy) ** 2
        g = np.where(d2 <= 9.0, np.exp(-0.5 * d2), 0.0).astype(np.float32)
        alpha = float(op) * g
        c_patch = canvas[y0:y1, x0:x1]
        r_patch = ref_f[y0:y1, x0:x1]
        col = _solve_optimal_splat_color(c_patch, r_patch, alpha)
        before = float(np.sum((r_patch - c_patch) ** 2))
        new_patch = (1.0 - alpha[:, :, None]) * c_patch + alpha[:, :, None] * col[None, None, :]
        after = float(np.sum((r_patch - new_patch) ** 2))
        return (before - after), col, (x0, y0, x1, y1), new_patch, alpha

    # Allocate exact stage budgets summing to max_splats, rolling unused coarse budget forward
    counts = [int(max_splats * frac) for frac, _, _, _ in stages]
    counts[-1] += max(0, max_splats - sum(counts))
    carry_over = 0

    for st_idx, ((_, sig_max_frac, sig_min_px, eb), st_budget) in enumerate(zip(stages, counts)):
        eff_budget = st_budget + carry_over
        carry_over = 0
        if eff_budget <= 0:
            continue
        sig_max_px = max(sig_min_px * 1.5, ref_dim * sig_max_frac)
        err_map = _compute_err_map(eb)
        pad_h = bh * bs - h
        pad_w = bw * bs - w
        err_pad = np.pad(err_map, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
        block_max = err_pad.reshape(bh, bs, bw, bs).max(axis=(1, 3))

        placed = 0
        consec_rejects = 0
        gain_thresh = 0.25 if st_idx >= 2 else 1.0
        max_consec_rejects = 32 if st_idx < 3 else 96

        while placed < eff_budget:
            b_flat = int(np.argmax(block_max))
            by, bx = divmod(b_flat, bw)
            if block_max[by, bx] < 0.5:
                break
            ry0, rx0 = by * bs, bx * bs
            ry1, rx1 = min(h, ry0 + bs), min(w, rx0 + bs)
            sub_e = err_map[ry0:ry1, rx0:rx1]
            ly, lx = divmod(int(np.argmax(sub_e)), rx1 - rx0)
            px, py = float(rx0 + lx) + 0.5, float(ry0 + ly) + 0.5

            # Estimate initial scale & orientation from local residual structure tensor
            win = int(min(sig_max_px * 1.2, max(6.0, sig_min_px * 2.5)))
            wx0, wy0 = max(0, int(px) - win), max(0, int(py) - win)
            wx1, wy1 = min(w, int(px) + win + 1), min(h, int(py) + win + 1)
            # Dominant residual orientation via local image gradient orthogonal direction
            lgx = float(np.mean(gx[wy0:wy1, wx0:wx1]))
            lgy = float(np.mean(gy[wy0:wy1, wx0:wx1]))
            grad_ang = math.atan2(lgy, lgx)
            # Tangent along edge = grad_ang + pi/2
            rot_rad = grad_ang + math.pi * 0.5

            op = 0.78 if st_idx < 2 else 0.88
            mid_s = math.sqrt(sig_min_px * sig_max_px)
            best = None
            sx, sy = mid_s * 1.2, max(sig_min_px, mid_s * 0.8)
            for init_s in (sig_max_px * 0.75, mid_s, sig_min_px * 1.25):
                csx = min(sig_max_px, init_s * 1.25)
                csy = max(sig_min_px, init_s * 0.75)
                cand = _eval_candidate(px, py, csx, csy, rot_rad, op)
                if cand is not None and (best is None or cand[0] > best[0]):
                    best = cand
                    sx, sy = csx, csy
            if best is None:
                block_max[by, bx] = 0.0
                continue

            # Local coordinate/radius/angle/opacity refinement
            for r_pass in range(max(0, refine_steps)):
                step_xy = max(0.6, min(sx, sy) * (0.45 if r_pass == 0 else 0.22))
                improved = False
                trials = [
                    (px + step_xy, py, sx, sy, rot_rad, op),
                    (px - step_xy, py, sx, sy, rot_rad, op),
                    (px, py + step_xy, sx, sy, rot_rad, op),
                    (px, py - step_xy, sx, sy, rot_rad, op),
                    (px, py, min(sig_max_px, sx * 1.3), sy, rot_rad, op),
                    (px, py, max(sig_min_px, sx * 0.75), sy, rot_rad, op),
                    (px, py, sx, min(sig_max_px, sy * 1.3), rot_rad, op),
                    (px, py, sx, max(sig_min_px, sy * 0.75), rot_rad, op),
                    (px, py, sx, sy, rot_rad + 0.35, op),
                    (px, py, sx, sy, rot_rad - 0.35, op),
                    (px, py, sx, sy, rot_rad, min(0.96, op + 0.14)),
                    (px, py, sx, sy, rot_rad, max(0.30, op - 0.18)),
                ]
                for c_px, c_py, c_sx, c_sy, c_rot, c_op in trials:
                    cand = _eval_candidate(c_px, c_py, c_sx, c_sy, c_rot, c_op)
                    if cand is not None and cand[0] > best[0] * 1.005:
                        best = cand
                        px, py, sx, sy, rot_rad, op = c_px, c_py, c_sx, c_sy, c_rot, c_op
                        improved = True
                if not improved:
                    break

            gain, col, (x0, y0, x1, y1), new_patch, _ = best
            if gain <= gain_thresh:
                # Suppress this peak so we don't spin on an unimprovable pixel
                err_map[ry0:ry1, rx0:rx1] *= 0.25
                block_max[by, bx] = float(err_map[ry0:ry1, rx0:rx1].max())
                consec_rejects += 1
                if consec_rejects >= max_consec_rejects:
                    break
                continue

            consec_rejects = 0
            placed += 1

            canvas[y0:y1, x0:x1] = new_patch
            # Update err_map & block_max only over the modified patch
            patch_mae = np.mean(np.abs(ref_f[y0:y1, x0:x1] - new_patch), axis=2)
            if eb > 0.0:
                err_map[y0:y1, x0:x1] = patch_mae * (1.0 + eb * edge_norm[y0:y1, x0:x1])
            else:
                err_map[y0:y1, x0:x1] = patch_mae

            by0, bx0 = y0 // bs, x0 // bs
            by1, bx1 = min(bh, (y1 + bs - 1) // bs), min(bw, (x1 + bs - 1) // bs)
            for b_r in range(by0, by1):
                for b_c in range(bx0, bx1):
                    py_lo, py_hi = b_r * bs, min(h, (b_r + 1) * bs)
                    px_lo, px_hi = b_c * bs, min(w, (b_c + 1) * bs)
                    block_max[b_r, b_c] = float(err_map[py_lo:py_hi, px_lo:px_hi].max())

            rot_deg = math.degrees(rot_rad) % 180.0
            col_hex = _color_to_hex((int(round(col[0])), int(round(col[1])), int(round(col[2]))))
            splats.append([
                round(px / w, 5),
                round(py / h, 5),
                round(sx / ref_dim, 5),
                round(sy / ref_dim, 5),
                round(rot_deg, 2),
                col_hex,
                round(op, 4),
            ])

        carry_over = max(0, eff_budget - placed)

    diff = np.abs(ref_f - canvas)
    mae = float(np.mean(diff))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    return {
        "splats": splats,
        "count": len(splats),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "rendered_rgb": np.clip(np.rint(canvas), 0, 255).astype(np.uint8),
    }


def optimize_adaptive_mesh_colors(
    ref_rgb: np.ndarray,
    control_points: list[Any],
    iterations: int = 4,
    trans_map: np.ndarray | None = None,
    gauss_comp: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve L2-optimal vertex RGB colors for an adaptive Delaunay mesh.

    When trans_map and gauss_comp are provided, optimizes vertex colors jointly
    against the final composited image I = trans_map * Mesh + gauss_comp.
    """
    h, w = ref_rgb.shape[:2]
    n_pts = len(control_points)
    if n_pts < 3:
        return {"control_points": control_points, "mae": 0.0, "mesh_rgb": ref_rgb.copy()}

    pts_xy = np.asarray([[float(p[0]), float(p[1])] for p in control_points], dtype=np.float32)
    cols_rgb = np.asarray([_parse_color(p[2]) for p in control_points], dtype=np.float32)
    tris = _build_delaunay_triangles(pts_xy)
    if not tris:
        return {"control_points": control_points, "mae": 0.0, "mesh_rgb": ref_rgb.copy()}

    ref_f = ref_rgb.astype(np.float32)
    t_map = np.ones((h, w), dtype=np.float32) if trans_map is None else trans_map.astype(np.float32)
    g_comp = np.zeros((h, w, 3), dtype=np.float32) if gauss_comp is None else gauss_comp.astype(np.float32)

    # Rasterize triangle index & barycentric weights once
    tri_id = np.full((h, w), -1, dtype=np.int32)
    bary = np.zeros((h, w, 3), dtype=np.float32)
    tri_arr = np.asarray(tris, dtype=np.int32)

    for tidx, (i0, i1, i2) in enumerate(tris):
        ax, ay = float(pts_xy[i0, 0]) * w, float(pts_xy[i0, 1]) * h
        bx, by = float(pts_xy[i1, 0]) * w, float(pts_xy[i1, 1]) * h
        cx, cy = float(pts_xy[i2, 0]) * w, float(pts_xy[i2, 1]) * h
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-6:
            continue
        x0 = max(0, int(math.floor(min(ax, bx, cx))))
        y0 = max(0, int(math.floor(min(ay, by, cy))))
        x1 = min(w, int(math.ceil(max(ax, bx, cx))) + 1)
        y1 = min(h, int(math.ceil(max(ay, by, cy))) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        xs = np.arange(x0, x1, dtype=np.float32)[None, :] + 0.5
        ys = np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5
        l0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / denom
        l1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / denom
        l2 = 1.0 - l0 - l1
        inside = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        if not np.any(inside):
            continue
        sub_tid = tri_id[y0:y1, x0:x1]
        sub_tid[inside] = tidx
        sub_b = bary[y0:y1, x0:x1]
        sub_b[inside, 0] = np.clip(l0[inside], 0.0, 1.0)
        sub_b[inside, 1] = np.clip(l1[inside], 0.0, 1.0)
        sub_b[inside, 2] = np.clip(l2[inside], 0.0, 1.0)

    valid = tri_id >= 0
    v_tidx = tri_id[valid]
    v_verts = tri_arr[v_tidx]  # (M, 3)
    v_bary = bary[valid]  # (M, 3)
    v_trans = t_map[valid]  # (M,)
    v_ref = ref_f[valid]  # (M, 3)
    v_gcomp = g_comp[valid]  # (M, 3)

    # Precompute vertex denominator sum((T * phi_v)^2)
    den = np.zeros(n_pts, dtype=np.float32)
    for k in range(3):
        w_k = v_trans * v_bary[:, k]
        np.add.at(den, v_verts[:, k], w_k * w_k)
    den = np.maximum(den, 1e-4)

    for _ in range(max(1, iterations)):
        mesh_v = (
            cols_rgb[v_verts[:, 0]] * v_bary[:, 0:1]
            + cols_rgb[v_verts[:, 1]] * v_bary[:, 1:2]
            + cols_rgb[v_verts[:, 2]] * v_bary[:, 2:3]
        )
        comp_v = v_trans[:, None] * mesh_v + v_gcomp
        res_v = v_ref - comp_v

        num = np.zeros((n_pts, 3), dtype=np.float32)
        for k in range(3):
            w_k = (v_trans * v_bary[:, k])[:, None]
            np.add.at(num, v_verts[:, k], w_k * res_v)
        # Damped update (0.85) prevents Jacobi oscillation across shared triangles
        cols_rgb = np.clip(cols_rgb + 0.85 * (num / den[:, None]), 0.0, 255.0)

    # Render final mesh_rgb via exact _eval_adaptive_tri_mesh for consistency
    mesh_rgb = np.clip(
        np.rint(_eval_adaptive_tri_mesh(pts_xy, cols_rgb, 0, 0, w, h, w, h)), 0, 255
    ).astype(np.uint8)
    comp_final = np.clip(
        t_map[:, :, None] * mesh_rgb.astype(np.float32) + g_comp, 0.0, 255.0
    )
    mae = float(np.mean(np.abs(ref_f - comp_final)))
    out_pts = [
        [round(float(pts_xy[i, 0]), 4), round(float(pts_xy[i, 1]), 4), _color_to_hex(cols_rgb[i])]
        for i in range(n_pts)
    ]
    return {"control_points": out_pts, "mae": round(mae, 4), "mesh_rgb": mesh_rgb}


def refine_gaussian_splats(
    ref_rgb: np.ndarray,
    splats: list[Any],
    base_rgb: np.ndarray | None = None,
    iterations: int = 4,
    prune_ratio: float = 0.0,
) -> dict[str, Any]:
    """Visibility-aware coordinate descent for Gaussian splat RGB colors.

    Computes exact post-occlusion visible weight W_i(p) = alpha_i(p) * prod_{j>i}(1 - alpha_j(p))
    via backward transmittance sweeps, updating each splat's RGB in closed form without adding
    any new primitives or parameters. Optionally prunes lowest-visibility splats.
    """
    norm = normalize_gaussian_splats(splats)
    h, w = ref_rgb.shape[:2]
    ref_f = ref_rgb.astype(np.float32)
    base_f = np.full((h, w, 3), 255.0, dtype=np.float32) if base_rgb is None else base_rgb.astype(np.float32).copy()
    if not norm:
        return {
            "splats": [],
            "count": 0,
            "mae": round(float(np.mean(np.abs(ref_f - base_f))), 4),
            "rmse": round(float(np.sqrt(np.mean((ref_f - base_f) ** 2))), 4),
            "rendered_rgb": np.clip(np.rint(base_f), 0, 255).astype(np.uint8),
            "trans_map": np.ones((h, w), dtype=np.float32),
            "gauss_comp": np.zeros((h, w, 3), dtype=np.float32),
            "pruned": 0,
        }

    ref_dim = float(max(w, h))
    # Precompute per-splat tight bbox, alpha patch, and mutable float32 RGB
    items: list[tuple[int, int, int, int, np.ndarray]] = []
    cols: list[np.ndarray] = []
    for cx, cy, rx, ry, rot_deg, col_hex, sp_op in norm:
        px, py = cx * w, cy * h
        sx, sy = max(0.35, rx * ref_dim), max(0.35, ry * ref_dim)
        rad = math.radians(rot_deg)
        cos_t, sin_t = math.cos(rad), math.sin(rad)
        hx = 3.0 * math.hypot(sx * cos_t, sy * sin_t) + 1.0
        hy = 3.0 * math.hypot(sx * sin_t, sy * cos_t) + 1.0
        x0, y0 = max(0, int(math.floor(px - hx))), max(0, int(math.floor(py - hy)))
        x1, y1 = min(w, int(math.ceil(px + hx)) + 1), min(h, int(math.ceil(py + hy)) + 1)
        if x1 <= x0 or y1 <= y0:
            items.append((0, 0, 0, 0, np.zeros((0, 0), dtype=np.float32)))
        else:
            xs = (np.arange(x0, x1, dtype=np.float32) + 0.5)[None, :] - float(px)
            ys = (np.arange(y0, y1, dtype=np.float32) + 0.5)[:, None] - float(py)
            u = xs * cos_t + ys * sin_t
            v = -xs * sin_t + ys * cos_t
            d2 = (u / sx) ** 2 + (v / sy) ** 2
            g = np.where(d2 <= 9.0, np.exp(-0.5 * d2), 0.0).astype(np.float32)
            items.append((x0, y0, x1, y1, float(sp_op) * g))
        cols.append(np.asarray(_parse_color(col_hex), dtype=np.float32))

    def _forward_render() -> np.ndarray:
        buf = base_f.copy()
        for (x0, y0, x1, y1, alpha), col in zip(items, cols):
            if x1 <= x0 or y1 <= y0:
                continue
            a = alpha[:, :, None]
            buf[y0:y1, x0:x1] = buf[y0:y1, x0:x1] * (1.0 - a) + col[None, None, :] * a
        return buf

    I_buf = _forward_render()
    n_splats = len(norm)
    vis_energy = np.zeros(n_splats, dtype=np.float32)

    for it in range(max(1, iterations)):
        trans_after = np.ones((h, w), dtype=np.float32)
        for i in range(n_splats - 1, -1, -1):
            x0, y0, x1, y1, alpha = items[i]
            if x1 <= x0 or y1 <= y0:
                continue
            t_sub = trans_after[y0:y1, x0:x1]
            w_i = alpha * t_sub
            denom = float(np.sum(w_i * w_i))
            if it == iterations - 1:
                vis_energy[i] = denom
            if denom > 1e-5:
                res = ref_f[y0:y1, x0:x1] - I_buf[y0:y1, x0:x1]
                delta_c = np.sum(w_i[:, :, None] * res, axis=(0, 1)) / (denom + 1e-4)
                old_c = cols[i]
                new_c = np.clip(old_c + delta_c, 0.0, 255.0)
                actual_dc = new_c - old_c
                if np.any(np.abs(actual_dc) > 1e-4):
                    cols[i] = new_c
                    I_buf[y0:y1, x0:x1] += w_i[:, :, None] * actual_dc[None, None, :]
            t_sub *= (1.0 - alpha)
        # Re-sync I_buf cleanly after each full sweep to avoid drift from clamping/rounding
        I_buf = _forward_render()

    # Optional pruning of lowest-visibility splats
    pruned_count = 0
    kept_indices = list(range(n_splats))
    if prune_ratio > 0.0 and n_splats > 10:
        n_prune = min(n_splats - 1, max(1, int(n_splats * prune_ratio)))
        order = np.argsort(vis_energy)
        drop_set = set(int(idx) for idx in order[:n_prune])
        kept_indices = [i for i in range(n_splats) if i not in drop_set]
        pruned_count = n_prune

    out_splats: list[list[Any]] = []
    for i in kept_indices:
        sp = list(norm[i])
        c = cols[i]
        sp[5] = _color_to_hex((int(round(c[0])), int(round(c[1])), int(round(c[2]))))
        out_splats.append(sp)

    # Compute final total transmittance T(p) and gauss_comp for joint mesh optimization
    total_trans = np.ones((h, w), dtype=np.float32)
    gauss_comp = np.zeros((h, w, 3), dtype=np.float32)
    for i in kept_indices:
        x0, y0, x1, y1, alpha = items[i]
        if x1 <= x0 or y1 <= y0:
            continue
        a = alpha[:, :, None]
        gauss_comp[y0:y1, x0:x1] = gauss_comp[y0:y1, x0:x1] * (1.0 - a) + cols[i][None, None, :] * a
        total_trans[y0:y1, x0:x1] *= (1.0 - alpha)

    final_buf = np.clip(total_trans[:, :, None] * base_f + gauss_comp, 0.0, 255.0)
    diff = np.abs(ref_f - final_buf)
    return {
        "splats": out_splats,
        "count": len(out_splats),
        "pruned": pruned_count,
        "mae": round(float(np.mean(diff)), 4),
        "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
        "rendered_rgb": np.clip(np.rint(final_buf), 0, 255).astype(np.uint8),
        "trans_map": total_trans,
        "gauss_comp": gauss_comp,
    }


def refine_gaussian_splats_torch(
    ref_rgb: np.ndarray,
    splats: list[Any],
    base_rgb: np.ndarray | None = None,
    steps: int = 160,
    min_radius_px: float = 0.9,
    ssim_weight: float = 0.20,
    chunk_size: int = 32,
) -> dict[str, Any]:
    """Differentiable joint optimization (xy, radii, rotation, opacity, RGB) on MPS/CPU.

    Uses exact chunked sequential Porter-Duff compositing and L1 + SSIM loss while
    preserving exact splat order and compact SceneIR output format.
    """
    import torch
    import torch.nn.functional as F

    norm = normalize_gaussian_splats(splats)
    h, w = ref_rgb.shape[:2]
    ref_dim = float(max(w, h))
    if not norm:
        return refine_gaussian_splats(ref_rgb, [], base_rgb=base_rgb, iterations=1)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ref_t = torch.from_numpy(ref_rgb.astype(np.float32) / 255.0).to(device)  # (H, W, 3)
    base_np = np.full((h, w, 3), 255.0, dtype=np.float32) if base_rgb is None else base_rgb.astype(np.float32)
    base_t = torch.from_numpy(base_np / 255.0).to(device)

    n = len(norm)
    xy_init = np.array([[s[0], s[1]] for s in norm], dtype=np.float32)
    r_init = np.array([[max(min_radius_px / ref_dim, s[2]), max(min_radius_px / ref_dim, s[3])] for s in norm], dtype=np.float32)
    rot_init = np.array([math.radians(s[4]) for s in norm], dtype=np.float32)
    col_init = np.array([[c / 255.0 for c in _parse_color(s[5])] for s in norm], dtype=np.float32)
    op_init = np.array([np.clip(s[6], 0.02, 0.98) for s in norm], dtype=np.float32)

    xy = torch.tensor(xy_init, device=device, requires_grad=True)
    log_r = torch.tensor(np.log(np.clip(r_init, 1e-4, 0.45)), device=device, requires_grad=True)
    rot = torch.tensor(rot_init, device=device, requires_grad=True)
    logit_col = torch.tensor(np.log(np.clip(col_init, 1e-3, 1.0 - 1e-3) / (1.0 - np.clip(col_init, 1e-3, 1.0 - 1e-3))), device=device, requires_grad=True)
    logit_op = torch.tensor(np.log(op_init / (1.0 - op_init)), device=device, requires_grad=True)

    opt = torch.optim.Adam([
        {"params": [xy], "lr": 0.00025},
        {"params": [log_r], "lr": 0.004},
        {"params": [rot], "lr": 0.005},
        {"params": [logit_col], "lr": 0.010},
        {"params": [logit_op], "lr": 0.008},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=1e-5)

    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5).view(1, 1, w)
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5).view(1, h, 1)
    min_r_norm = max(0.35, float(min_radius_px)) / ref_dim
    ref_4d = ref_t.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)

    def _ssim_loss(pred_hwc: torch.Tensor) -> torch.Tensor:
        p = pred_hwc.permute(2, 0, 1).unsqueeze(0)
        mu1 = F.avg_pool2d(p, 7, 1, 3)
        mu2 = F.avg_pool2d(ref_4d, 7, 1, 3)
        s1 = F.avg_pool2d(p * p, 7, 1, 3) - mu1 * mu1
        s2 = F.avg_pool2d(ref_4d * ref_4d, 7, 1, 3) - mu2 * mu2
        s12 = F.avg_pool2d(p * ref_4d, 7, 1, 3) - mu1 * mu2
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2))
        return 1.0 - ssim_map.mean()

    def _build_tile_lists(tile_sz: int = 64) -> list[tuple[int, int, int, int, torch.Tensor]]:
        """Precompute sorted splat index lists per tile using current 3-sigma bounding boxes."""
        with torch.no_grad():
            r_c = torch.exp(log_r).clamp(min=min_r_norm, max=0.45)
            sx_np = (r_c[:, 0] * ref_dim).cpu().numpy()
            sy_np = (r_c[:, 1] * ref_dim).cpu().numpy()
            px_np = (xy[:, 0].clamp(0.0, 1.0) * w).cpu().numpy()
            py_np = (xy[:, 1].clamp(0.0, 1.0) * h).cpu().numpy()
            rot_np = rot.cpu().numpy()
            ct_np, st_np = np.cos(rot_np), np.sin(rot_np)
            hx = 3.0 * np.hypot(sx_np * ct_np, sy_np * st_np) + 2.0
            hy = 3.0 * np.hypot(sx_np * st_np, sy_np * ct_np) + 2.0
            bx0, bx1 = px_np - hx, px_np + hx
            by0, by1 = py_np - hy, py_np + hy

        tiles: list[tuple[int, int, int, int, torch.Tensor]] = []
        for ty0 in range(0, h, tile_sz):
            ty1 = min(h, ty0 + tile_sz)
            for tx0 in range(0, w, tile_sz):
                tx1 = min(w, tx0 + tile_sz)
                hit = np.where((bx1 >= tx0) & (bx0 < tx1) & (by1 >= ty0) & (by0 < ty1))[0]
                idx_t = torch.from_numpy(hit.astype(np.int64)).to(device)
                tiles.append((tx0, ty0, tx1, ty1, idx_t))
        return tiles

    def _render_torch(tiles: list[tuple[int, int, int, int, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r_clamped = torch.exp(log_r).clamp(min=min_r_norm, max=0.45)
        sx = r_clamped[:, 0] * ref_dim
        sy = r_clamped[:, 1] * ref_dim
        px = xy[:, 0].clamp(0.0, 1.0) * w
        py = xy[:, 1].clamp(0.0, 1.0) * h
        cos_t = torch.cos(rot)
        sin_t = torch.sin(rot)
        cols = torch.sigmoid(logit_col)
        ops = torch.sigmoid(logit_op)

        comp = torch.zeros((h, w, 3), device=device, dtype=torch.float32)
        total_trans = torch.ones((h, w), device=device, dtype=torch.float32)

        for tx0, ty0, tx1, ty1, idx_t in tiles:
            k_tot = int(idx_t.numel())
            if k_tot == 0:
                continue
            th, tw = ty1 - ty0, tx1 - tx0
            txs = xs[:, :, tx0:tx1]
            tys = ys[:, ty0:ty1, :]
            t_comp = torch.zeros((th, tw, 3), device=device, dtype=torch.float32)
            t_trans = torch.ones((th, tw), device=device, dtype=torch.float32)
            ones_tail = torch.ones((1, th, tw), device=device, dtype=torch.float32)

            sub_bs = max(64, chunk_size * 2)
            for s0 in range(0, k_tot, sub_bs):
                sub_idx = idx_t[s0:min(k_tot, s0 + sub_bs)]
                dx = txs - px[sub_idx].view(-1, 1, 1)
                dy = tys - py[sub_idx].view(-1, 1, 1)
                ct = cos_t[sub_idx].view(-1, 1, 1)
                st = sin_t[sub_idx].view(-1, 1, 1)
                u = dx * ct + dy * st
                v = -dx * st + dy * ct
                d2 = (u / sx[sub_idx].view(-1, 1, 1)) ** 2 + (v / sy[sub_idx].view(-1, 1, 1)) ** 2
                a = ops[sub_idx].view(-1, 1, 1) * torch.exp(-0.5 * d2.clamp(max=18.0)) * (d2 <= 9.0).float()

                one_minus_a = (1.0 - a).clamp(min=1e-4)
                log_t = torch.log(one_minus_a)
                rev_cs = torch.flip(torch.cumsum(torch.flip(log_t, dims=[0]), dim=0), dims=[0])
                trans_after = torch.exp(rev_cs)
                w_chunk = a * torch.cat([trans_after[1:], ones_tail], dim=0)
                chunk_rgb = torch.einsum("chw,cd->hwd", w_chunk, cols[sub_idx])
                chunk_trans = trans_after[0]
                t_comp = t_comp * chunk_trans.unsqueeze(-1) + chunk_rgb
                t_trans = t_trans * chunk_trans

            comp[ty0:ty1, tx0:tx1] = t_comp
            total_trans[ty0:ty1, tx0:tx1] = t_trans

        pred = base_t * total_trans.unsqueeze(-1) + comp
        return pred.clamp(0.0, 1.0), total_trans, comp

    tiles = _build_tile_lists(64)
    best_loss = float("inf")
    best_state = tuple(p.detach().clone() for p in (xy, log_r, rot, logit_col, logit_op))

    for step_i in range(max(1, steps)):
        if step_i > 0 and step_i % 20 == 0:
            tiles = _build_tile_lists(64)
        opt.zero_grad(set_to_none=True)
        pred, _, _ = _render_torch(tiles)
        l1 = torch.mean(torch.abs(pred - ref_t))
        loss = (1.0 - ssim_weight) * l1 + ssim_weight * _ssim_loss(pred) if ssim_weight > 0.0 else l1
        loss_val = float(loss.item())
        if math.isfinite(loss_val) and loss_val < best_loss:
            best_loss = loss_val
            best_state = tuple(p.detach().clone() for p in (xy, log_r, rot, logit_col, logit_op))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([xy, log_r, rot, logit_col, logit_op], 1.0)
        opt.step()
        sched.step()

    with torch.no_grad():
        for p, b_val in zip((xy, log_r, rot, logit_col, logit_op), best_state):
            p.copy_(b_val)
        tiles = _build_tile_lists(64)
        pred_f, t_f, g_f = _render_torch(tiles)
        xy_np = xy.clamp(0.0, 1.0).cpu().numpy()
        r_np = torch.exp(log_r).clamp(min=min_r_norm, max=0.45).cpu().numpy()
        rot_np = (torch.rad2deg(rot) % 180.0).cpu().numpy()
        col_np = (torch.sigmoid(logit_col) * 255.0).cpu().numpy()
        op_np = torch.sigmoid(logit_op).cpu().numpy()
        pred_u8 = np.clip(np.rint(pred_f.cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
        t_np = t_f.cpu().numpy().astype(np.float32)
        g_np = (g_f.cpu().numpy() * 255.0).astype(np.float32)

    out_splats: list[list[Any]] = []
    for i in range(n):
        c_rgb = (int(round(col_np[i, 0])), int(round(col_np[i, 1])), int(round(col_np[i, 2])))
        out_splats.append([
            round(float(xy_np[i, 0]), 5),
            round(float(xy_np[i, 1]), 5),
            round(float(r_np[i, 0]), 5),
            round(float(r_np[i, 1]), 5),
            round(float(rot_np[i]), 2),
            _color_to_hex(c_rgb),
            round(float(op_np[i]), 4),
        ])

    diff = np.abs(ref_rgb.astype(np.float32) - pred_u8.astype(np.float32))
    return {
        "splats": out_splats,
        "count": len(out_splats),
        "mae": round(float(np.mean(diff)), 4),
        "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
        "rendered_rgb": pred_u8,
        "trans_map": t_np,
        "gauss_comp": g_np,
    }


def render_fiber_trace_rgba(
    w: int,
    h: int,
    fibers: list[Any],
    scale: float = 1.0,
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Render traced sub-pixel hair/ridge fibers [[pts, width, color, opacity], ...] into a tight RGBA patch."""
    if not fibers:
        return None
    ux0, uy0, ux1, uy1 = w, h, 0, 0
    prepared: list[tuple[np.ndarray, float, tuple[int, int, int], float, int, int, int, int]] = []
    for item in fibers:
        if not isinstance(item, (list, tuple)) or len(item) < 4:
            continue
        pts_norm, width_px, col_val, op = item[0], float(item[1]), item[2], float(item[3])
        if op <= 1e-4 or len(pts_norm) < 2:
            continue
        pts_px = np.asarray([[float(p[0]) * w, float(p[1]) * h] for p in pts_norm], dtype=np.float32)
        eff_w = max(0.25, width_px * scale)
        pad = int(math.ceil(eff_w * 0.5 + 1.5 * scale + 1.0))
        x0 = max(0, int(math.floor(float(pts_px[:, 0].min()))) - pad)
        y0 = max(0, int(math.floor(float(pts_px[:, 1].min()))) - pad)
        x1 = min(w, int(math.ceil(float(pts_px[:, 0].max()))) + pad + 1)
        y1 = min(h, int(math.ceil(float(pts_px[:, 1].max()))) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        ux0, uy0 = min(ux0, x0), min(uy0, y0)
        ux1, uy1 = max(ux1, x1), max(uy1, y1)
        prepared.append((pts_px, eff_w, _parse_color(col_val), max(0.0, min(1.0, op)), x0, y0, x1, y1))

    if not prepared or ux1 <= ux0 or uy1 <= uy0:
        return None

    pw, ph = ux1 - ux0, uy1 - uy0
    acc_rgb = np.zeros((ph, pw, 3), dtype=np.float32)
    acc_a = np.zeros((ph, pw), dtype=np.float32)
    aa_half = max(0.65, 0.55 * scale)

    for pts_px, eff_w, rgb, op, x0, y0, x1, y1 in prepared:
        xs = (np.arange(x0, x1, dtype=np.float32) + 0.5)[None, :]
        ys = (np.arange(y0, y1, dtype=np.float32) + 0.5)[:, None]
        min_d2 = np.full((y1 - y0, x1 - x0), 1e12, dtype=np.float32)
        for k in range(len(pts_px) - 1):
            ax, ay = float(pts_px[k, 0]), float(pts_px[k, 1])
            bx, by = float(pts_px[k + 1, 0]), float(pts_px[k + 1, 1])
            abx, aby = bx - ax, by - ay
            ab2 = abx * abx + aby * aby
            if ab2 < 1e-8:
                d2 = (xs - ax) ** 2 + (ys - ay) ** 2
            else:
                t = np.clip(((xs - ax) * abx + (ys - ay) * aby) / ab2, 0.0, 1.0)
                px_proj = ax + t * abx
                py_proj = ay + t * aby
                d2 = (xs - px_proj) ** 2 + (ys - py_proj) ** 2
            min_d2 = np.minimum(min_d2, d2)

        dist = np.sqrt(min_d2)
        half_r = eff_w * 0.5
        cov = np.clip((half_r + aa_half - dist) / (2.0 * aa_half), 0.0, 1.0)
        # Preserve sub-pixel stroke visibility via energy conservation
        if eff_w < 1.2:
            cov = np.clip(cov * (eff_w / 1.2) * 1.35, 0.0, 1.0)
        sa = op * cov
        inv_sa = 1.0 - sa

        lx0, ly0, lx1, ly1 = x0 - ux0, y0 - uy0, x1 - ux0, y1 - uy0
        sub_rgb = acc_rgb[ly0:ly1, lx0:lx1]
        sub_a = acc_a[ly0:ly1, lx0:lx1]
        col_arr = np.asarray(rgb, dtype=np.float32)
        sub_rgb[:] = sub_rgb * inv_sa[:, :, None] + col_arr * sa[:, :, None]
        sub_a[:] = sa + sub_a * inv_sa

    out = np.zeros((ph, pw, 4), dtype=np.uint8)
    safe_a = np.maximum(acc_a, 1e-6)
    straight_rgb = np.where(acc_a[:, :, None] > 1e-5, acc_rgb / safe_a[:, :, None], 0.0)
    out[:, :, :3] = np.clip(np.rint(straight_rgb), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.rint(acc_a * 255.0), 0, 255).astype(np.uint8)
    return (ux0, uy0, ux1, uy1), out


def fit_fiber_trace(
    ref_rgb: np.ndarray,
    base_rgb: np.ndarray | None = None,
    max_fibers: int = 350,
    width_range: tuple[float, float] = (0.55, 1.15),
    min_len_px: float = 4.0,
    max_len_px: float = 16.0,
    mask: np.ndarray | None = None,
    min_score: float = 45.0,
) -> dict[str, Any]:
    """Trace real hair/beard/eyebrow/eyeglass ridges via Hessian eigenvalues with L2 gain acceptance."""
    h, w = ref_rgb.shape[:2]
    ref_f = ref_rgb.astype(np.float32)
    canvas = np.full((h, w, 3), 255.0, dtype=np.float32) if base_rgb is None else base_rgb.astype(np.float32).copy()

    ref_gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(ref_gray, (0, 0), 1.0)
    ix = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    iy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    ixx = cv2.Sobel(ix, cv2.CV_32F, 1, 0, ksize=3)
    ixy = cv2.Sobel(ix, cv2.CV_32F, 0, 1, ksize=3)
    iyy = cv2.Sobel(iy, cv2.CV_32F, 0, 1, ksize=3)

    # Hessian eigenvalues: ridge strength = max(|lam1|, |lam2|), tangent = minor eigenvector
    diff_xx_yy = ixx - iyy
    disc = np.sqrt(diff_xx_yy * diff_xx_yy + 4.0 * ixy * ixy)
    tr = ixx + iyy
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc)
    use_lam1 = np.abs(lam1) >= np.abs(lam2)
    ridge_str = np.where(use_lam1, np.abs(lam1), np.abs(lam2))

    # Minor eigenvector (tangent along the ridge): orthogonal to major eigenvector
    maj_lam = np.where(use_lam1, lam1, lam2)
    vx = np.where(np.abs(ixy) > 1e-4, maj_lam - iyy, np.where(np.abs(ixx) >= np.abs(iyy), 1.0, 0.0))
    vy = np.where(np.abs(ixy) > 1e-4, ixy, np.where(np.abs(ixx) >= np.abs(iyy), 0.0, 1.0))
    vnorm = np.maximum(np.hypot(vx, vy), 1e-6)
    # Tangent is (-vy, vx) rotated 90 deg from major eigenvector
    tx_map = -vy / vnorm
    ty_map = vx / vnorm

    res_err = np.mean(np.abs(ref_f - canvas), axis=2)
    score_map = ridge_str * res_err
    if mask is not None:
        m = mask.astype(np.float32)
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        score_map *= (m > 0.25).astype(np.float32)
    # Suppress border 2px
    score_map[:2, :] = 0.0
    score_map[-2:, :] = 0.0
    score_map[:, :2] = 0.0
    score_map[:, -2:] = 0.0

    fibers: list[list[Any]] = []
    half_steps = int(max(2, max_len_px * 0.5))
    w_lo, w_hi = float(width_range[0]), float(width_range[1])
    w_mid = 0.5 * (w_lo + w_hi)

    for _ in range(max_fibers * 3):
        if len(fibers) >= max_fibers:
            break
        flat_idx = int(np.argmax(score_map))
        py0, px0 = divmod(flat_idx, w)
        peak_s = float(score_map[py0, px0])
        if peak_s < float(min_score):
            break
        # Suppress local 5x5 neighborhood immediately so we don't re-pick same peak
        score_map[max(0, py0 - 3):min(h, py0 + 4), max(0, px0 - 3):min(w, px0 + 4)] = 0.0

        peak_ridge = float(ridge_str[py0, px0])
        if peak_ridge < 1e-3:
            continue

        def _trace_dir(sign: float) -> list[tuple[float, float]]:
            pts: list[tuple[float, float]] = []
            cx, cy = float(px0) + 0.5, float(py0) + 0.5
            ptx, pty = float(tx_map[py0, px0]) * sign, float(ty_map[py0, px0]) * sign
            for _ in range(half_steps):
                nx, ny = cx + ptx * 1.2, cy + pty * 1.2
                ix_n, iy_n = int(nx), int(ny)
                if ix_n < 1 or ix_n >= w - 1 or iy_n < 1 or iy_n >= h - 1:
                    break
                if ridge_str[iy_n, ix_n] < 0.25 * peak_ridge:
                    break
                ntx, nty = float(tx_map[iy_n, ix_n]), float(ty_map[iy_n, ix_n])
                if ntx * ptx + nty * pty < 0.0:
                    ntx, nty = -ntx, -nty
                ptx = 0.6 * ptx + 0.4 * ntx
                pty = 0.6 * pty + 0.4 * nty
                ln = max(1e-6, math.hypot(ptx, pty))
                ptx, pty = ptx / ln, pty / ln
                cx, cy = nx, ny
                pts.append((cx, cy))
            return pts

        bwd = _trace_dir(-1.0)
        fwd = _trace_dir(1.0)
        full_pts = list(reversed(bwd)) + [(float(px0) + 0.5, float(py0) + 0.5)] + fwd
        if len(full_pts) < 3:
            continue
        # Subsample to compact polyline (max ~5 points)
        step = max(1, len(full_pts) // 4)
        poly_px = full_pts[::step]
        if poly_px[-1] != full_pts[-1]:
            poly_px.append(full_pts[-1])
        total_len = sum(math.hypot(poly_px[k + 1][0] - poly_px[k][0], poly_px[k + 1][1] - poly_px[k][1]) for k in range(len(poly_px) - 1))
        if total_len < min_len_px:
            continue

        pts_arr = np.asarray(poly_px, dtype=np.float32)
        pad = 3
        x0 = max(0, int(math.floor(float(pts_arr[:, 0].min()))) - pad)
        y0 = max(0, int(math.floor(float(pts_arr[:, 1].min()))) - pad)
        x1 = min(w, int(math.ceil(float(pts_arr[:, 0].max()))) + pad + 1)
        y1 = min(h, int(math.ceil(float(pts_arr[:, 1].max()))) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            continue

        xs = (np.arange(x0, x1, dtype=np.float32) + 0.5)[None, :]
        ys = (np.arange(y0, y1, dtype=np.float32) + 0.5)[:, None]
        min_d2 = np.full((y1 - y0, x1 - x0), 1e12, dtype=np.float32)
        for k in range(len(pts_arr) - 1):
            ax, ay = float(pts_arr[k, 0]), float(pts_arr[k, 1])
            bx, by = float(pts_arr[k + 1, 0]), float(pts_arr[k + 1, 1])
            abx, aby = bx - ax, by - ay
            ab2 = abx * abx + aby * aby
            if ab2 < 1e-8:
                d2 = (xs - ax) ** 2 + (ys - ay) ** 2
            else:
                t = np.clip(((xs - ax) * abx + (ys - ay) * aby) / ab2, 0.0, 1.0)
                d2 = (xs - (ax + t * abx)) ** 2 + (ys - (ay + t * aby)) ** 2
            min_d2 = np.minimum(min_d2, d2)
        dist = np.sqrt(min_d2)

        c_patch = canvas[y0:y1, x0:x1]
        r_patch = ref_f[y0:y1, x0:x1]
        before = float(np.sum((r_patch - c_patch) ** 2))
        best_trial = None
        for cw in (w_lo, w_mid, w_hi):
            cov = np.clip((cw * 0.5 + 0.65 - dist) / 1.3, 0.0, 1.0)
            if cw < 1.2:
                cov = np.clip(cov * (cw / 1.2) * 1.35, 0.0, 1.0)
            for cop in (0.65, 0.88):
                alpha = cop * cov
                col = _solve_optimal_splat_color(c_patch, r_patch, alpha)
                new_p = (1.0 - alpha[:, :, None]) * c_patch + alpha[:, :, None] * col[None, None, :]
                after = float(np.sum((r_patch - new_p) ** 2))
                gain = before - after
                if best_trial is None or gain > best_trial[0]:
                    best_trial = (gain, cw, cop, col, new_p)

        if best_trial is None or best_trial[0] <= 0.6:
            continue
        _, best_w, best_op, best_col, new_p = best_trial
        canvas[y0:y1, x0:x1] = new_p
        res_err[y0:y1, x0:x1] = np.mean(np.abs(r_patch - new_p), axis=2)
        score_map[y0:y1, x0:x1] = ridge_str[y0:y1, x0:x1] * res_err[y0:y1, x0:x1]

        norm_pts = [[round(px / w, 4), round(py / h, 4)] for px, py in poly_px]
        col_hex = _color_to_hex((int(round(best_col[0])), int(round(best_col[1])), int(round(best_col[2]))))
        fibers.append([norm_pts, round(best_w, 2), col_hex, round(best_op, 2)])

    diff = np.abs(ref_f - canvas)
    return {
        "fibers": fibers,
        "count": len(fibers),
        "mae": round(float(np.mean(diff)), 4),
        "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
        "rendered_rgb": np.clip(np.rint(canvas), 0, 255).astype(np.uint8),
    }


def render_texture_field_rgba(
    w: int,
    h: int,
    region_poly: list[list[float]] | None = None,
    amplitude: float = 4.5,
    grain_scale: float = 1.2,
    seed: int = 42,
    opacity: float = 0.45,
    feather: float = 0.02,
    scale: float = 1.0,
    mode: str = "pores",
    pore_color: str = "#7A4C37",
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Render deterministic multi-scale micro-texture (warm thresholded pores or bandpass grain)."""
    if amplitude <= 0.05 or opacity <= 1e-4:
        return None
    if region_poly and len(region_poly) >= 3:
        poly_px = np.asarray([[int(round(p[0] * w)), int(round(p[1] * h))] for p in region_poly], dtype=np.int32)
        pad = max(2, int(round(feather * max(w, h) * 2.0)) + 2)
        x0 = max(0, int(poly_px[:, 0].min()) - pad)
        y0 = max(0, int(poly_px[:, 1].min()) - pad)
        x1 = min(w, int(poly_px[:, 0].max()) + pad + 1)
        y1 = min(h, int(poly_px[:, 1].max()) + pad + 1)
    else:
        poly_px = None
        x0, y0, x1, y1 = 0, 0, w, h
    if x1 <= x0 or y1 <= y0:
        return None

    pw, ph = x1 - x0, y1 - y0
    rng = np.random.default_rng(int(seed))
    # Generate resolution-consistent grain at base scale then upsample smoothly if scale != 1
    bw = max(4, int(round(pw / max(1.0, scale))))
    bh = max(4, int(round(ph / max(1.0, scale))))
    raw = rng.standard_normal((bh, bw), dtype=np.float32)
    sig_lo = max(0.5, 0.55 * grain_scale)
    sig_hi = max(sig_lo + 0.6, 1.6 * grain_scale)
    band = cv2.GaussianBlur(raw, (0, 0), sig_lo) - cv2.GaussianBlur(raw, (0, 0), sig_hi)
    std = max(1e-4, float(np.std(band)))
    grain = (band / std) * float(amplitude)
    if bw != pw or bh != ph:
        grain = cv2.resize(grain, (pw, ph), interpolation=cv2.INTER_CUBIC)

    mask = np.ones((ph, pw), dtype=np.float32)
    if poly_px is not None:
        m_u8 = np.zeros((ph, pw), dtype=np.uint8)
        cv2.fillPoly(m_u8, [poly_px - np.array([x0, y0], dtype=np.int32)], 255)
        mask = m_u8.astype(np.float32) / 255.0
        f_px = feather * max(w, h)
        if f_px > 0.5:
            mask = cv2.GaussianBlur(mask, (0, 0), f_px)

    out = np.zeros((ph, pw, 4), dtype=np.uint8)
    if mode == "skin_softlight":
        # PS Frequency-Separation style neutral-128 high-pass map:
        # 1) Sparse cellular pores (negative dimples) + 2) gentle directional skin furrows
        aniso = cv2.GaussianBlur(raw, (0, 0), sigmaX=max(0.7, 1.35 * grain_scale), sigmaY=max(0.5, 0.55 * grain_scale))
        aniso_hf = aniso - cv2.GaussianBlur(aniso, (0, 0), max(1.8, 3.0 * grain_scale))
        aniso_n = aniso_hf / max(1e-4, float(np.std(aniso_hf)))
        if bw != pw or bh != ph:
            aniso_n = cv2.resize(aniso_n, (pw, ph), interpolation=cv2.INTER_CUBIC)
        z = grain / max(1e-4, float(amplitude))
        pore_pits = -np.clip((-z - 0.9) / 1.8, 0.0, 1.0) * 1.4
        hf_val = 128.0 + (pore_pits + 0.45 * aniso_n) * float(amplitude)
        gray_u8 = np.clip(np.rint(hf_val), 0, 255).astype(np.uint8)
        out[:, :, 0] = gray_u8
        out[:, :, 1] = gray_u8
        out[:, :, 2] = gray_u8
        alpha = np.clip(float(opacity) * mask, 0.0, 0.85)
    elif mode == "pores":
        # Smooth thresholded micro-dimples in warm skin-shadow tone (avoids white/black salt-and-pepper noise)
        z = grain / max(1e-4, float(amplitude))
        dimple = np.clip((-z - 0.85) / 2.2, 0.0, 1.0)
        alpha = np.clip(dimple * (float(amplitude) / 28.0) * float(opacity) * mask, 0.0, 0.25)
        rgb = np.asarray(_parse_color(pore_color), dtype=np.uint8)
        out[:, :, :3] = rgb
    else:
        alpha = np.clip(np.abs(grain) / 255.0 * float(opacity) * mask, 0.0, 0.45)
        bright = grain >= 0.0
        out[bright, :3] = 255
        out[~bright, :3] = 0
    out[:, :, 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    return (x0, y0, x1, y1), out


def fit_texture_field(
    ref_rgb: np.ndarray,
    base_rgb: np.ndarray | None = None,
    region_poly: list[list[float]] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate high-frequency micro-texture amplitude and subject mask from reference residual."""
    h, w = ref_rgb.shape[:2]
    ref_f = ref_rgb.astype(np.float32)
    base_f = np.full((h, w, 3), 255.0, dtype=np.float32) if base_rgb is None else base_rgb.astype(np.float32)
    res = ref_f - base_f
    hf = res - cv2.GaussianBlur(res, (0, 0), 2.0)

    if region_poly and len(region_poly) >= 3:
        m_u8 = np.zeros((h, w), dtype=np.uint8)
        poly_px = np.asarray([[int(round(p[0] * w)), int(round(p[1] * h))] for p in region_poly], dtype=np.int32)
        cv2.fillPoly(m_u8, [poly_px], 255)
        valid = m_u8 > 0
        out_poly = region_poly
    else:
        # Auto-focus on non-white subject interior
        valid = np.min(ref_rgb, axis=2) < 238
        ys, xs = np.where(valid)
        if len(xs) >= 10:
            x0, x1 = float(xs.min()) / w, float(xs.max()) / w
            y0, y1 = float(ys.min()) / h, float(ys.max()) / h
            out_poly = [[round(x0, 4), round(y0, 4)], [round(x1, 4), round(y0, 4)], [round(x1, 4), round(y1, 4)], [round(x0, 4), round(y1, 4)]]
        else:
            out_poly = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]

    amp = float(np.std(hf[valid])) if np.any(valid) else 3.0
    amp = max(1.5, min(9.0, amp))
    return {
        "poly": out_poly,
        "amplitude": round(amp, 3),
        "grain_scale": 1.15,
        "seed": int(seed),
        "opacity": 0.42,
        "feather": 0.02,
    }


def render_frequency_field_residual(
    w: int,
    h: int,
    coefficients: list[Any],
    block_size: int = 16,
    stride: int = 8,
    quant_step: float = 2.0,
    strength: float = 1.0,
    overlap: bool = True,
    scale: float = 1.0,
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Evaluate sparse DCT frequency_field into a tight signed float32 residual patch (zero quantization bias)."""
    if not coefficients or abs(float(strength)) <= 1e-4:
        return None
    b = max(4, int(block_size))
    st = max(2, int(stride)) if overlap else b
    b_sc = b * float(scale)
    st_sc = st * float(scale)

    # Group coefficients by (bx, by) for fast vectorized basis evaluation per active block
    blocks: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
    q_mult = float(quant_step) * float(strength)
    for c in coefficients:
        if not isinstance(c, (list, tuple)) or len(c) < 5:
            continue
        bx, by, u, v = int(c[0]), int(c[1]), int(c[2]), int(c[3])
        amp = float(c[4]) * q_mult
        if abs(amp) > 1e-5:
            blocks.setdefault((bx, by), []).append((u, v, amp))
    if not blocks:
        return None

    ux0, uy0, ux1, uy1 = w, h, 0, 0
    block_boxes: list[tuple[int, int, int, int, int, int, list[tuple[int, int, float]]]] = []
    for (bx, by), terms in blocks.items():
        fx0, fy0 = bx * st_sc, by * st_sc
        x0 = max(0, int(math.floor(fx0)))
        y0 = max(0, int(math.floor(fy0)))
        x1 = min(w, int(math.ceil(fx0 + b_sc)))
        y1 = min(h, int(math.ceil(fy0 + b_sc)))
        if x1 <= x0 or y1 <= y0:
            continue
        ux0, uy0 = min(ux0, x0), min(uy0, y0)
        ux1, uy1 = max(ux1, x1), max(uy1, y1)
        block_boxes.append((bx, by, x0, y0, x1, y1, terms))

    if not block_boxes or ux1 <= ux0 or uy1 <= uy0:
        return None

    pw, ph = ux1 - ux0, uy1 - uy0
    acc = np.zeros((ph, pw), dtype=np.float32)
    norm_c0 = math.sqrt(1.0 / b)
    norm_ck = math.sqrt(2.0 / b)

    for bx, by, x0, y0, x1, y1, terms in block_boxes:
        fx0, fy0 = bx * st_sc, by * st_sc
        tx = np.clip(((np.arange(x0, x1, dtype=np.float32) + 0.5) - fx0) / b_sc, 0.0, 1.0)
        ty = np.clip(((np.arange(y0, y1, dtype=np.float32) + 0.5) - fy0) / b_sc, 0.0, 1.0)

        # Continuous 2D DCT-II sum over active (u, v) terms
        patch_val = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
        for u, v, amp in terms:
            cu = norm_c0 if u == 0 else norm_ck
            cv = norm_c0 if v == 0 else norm_ck
            phi_x = cu * np.cos(math.pi * float(u) * tx)
            phi_y = cv * np.cos(math.pi * float(v) * ty)
            patch_val += amp * (phi_y[:, None] * phi_x[None, :])

        if overlap:
            # Smooth COLA Hann window: sin^2(pi * t)
            wx = np.sin(math.pi * tx) ** 2
            wy = np.sin(math.pi * ty) ** 2
            # Clamp borders at canvas edges so outer 1/2 stride doesn't fade to 0
            if bx == 0:
                wx = np.where(tx < 0.5, 1.0, wx)
            if fx0 + b_sc >= w - 0.5:
                wx = np.where(tx > 0.5, 1.0, wx)
            if by == 0:
                wy = np.where(ty < 0.5, 1.0, wy)
            if fy0 + b_sc >= h - 0.5:
                wy = np.where(ty > 0.5, 1.0, wy)
            patch_val *= (wy[:, None] * wx[None, :])

        acc[y0 - uy0:y1 - uy0, x0 - ux0:x1 - ux0] += patch_val

    return (ux0, uy0, ux1, uy1), acc


def render_frequency_field_rgba(
    w: int,
    h: int,
    coefficients: list[Any],
    block_size: int = 16,
    stride: int = 8,
    quant_step: float = 2.0,
    strength: float = 1.0,
    opacity: float = 1.0,
    overlap: bool = True,
    scale: float = 1.0,
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Render sparse DCT frequency_field as RGBA encoded around neutral 127.5 for layer compositing."""
    if float(opacity) <= 1e-4:
        return None
    res = render_frequency_field_residual(
        w, h, coefficients=coefficients, block_size=block_size, stride=stride,
        quant_step=quant_step, strength=strength, overlap=overlap, scale=scale,
    )
    if res is None:
        return None
    (ux0, uy0, ux1, uy1), acc = res
    gray = np.clip(np.rint(127.5 + 0.5 * acc), 0, 255).astype(np.uint8)
    out = np.zeros((uy1 - uy0, ux1 - ux0, 4), dtype=np.uint8)
    out[:, :, 0] = gray
    out[:, :, 1] = gray
    out[:, :, 2] = gray
    out[:, :, 3] = int(round(max(0.0, min(1.0, float(opacity))) * 255.0))
    return (ux0, uy0, ux1, uy1), out


def fit_frequency_field(
    ref_rgb: np.ndarray,
    base_rgb: np.ndarray | None = None,
    max_coeffs: int = 1024,
    block_size: int = 16,
    overlap: bool = True,
    quant_step: float = 2.0,
    exclude_dc: bool = True,
) -> dict[str, Any]:
    """Extract top sparse quantized 2D DCT residual coefficients for frequency_field."""
    h, w = ref_rgb.shape[:2]
    b = max(4, int(block_size))
    st = max(2, b // 2) if overlap else b

    ref_y = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    base_u8 = np.full((h, w, 3), 255, dtype=np.uint8) if base_rgb is None else base_rgb
    base_y = cv2.cvtColor(base_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    res_y = ref_y - base_y

    # Pad slightly so edge blocks are full B x B
    n_bx = max(1, (w - 1) // st + 1)
    n_by = max(1, (h - 1) // st + 1)
    pad_w = max(w, (n_bx - 1) * st + b)
    pad_h = max(h, (n_by - 1) * st + b)
    res_pad = np.pad(res_y, ((0, pad_h - h), (0, pad_w - w)), mode="edge")

    # Collect all candidate coefficients weighted by block overlap contribution
    cands: list[tuple[float, int, int, int, int, int]] = []
    q = max(0.25, float(quant_step))
    for by in range(n_by):
        y0 = by * st
        for bx in range(n_bx):
            x0 = bx * st
            blk = res_pad[y0:y0 + b, x0:x0 + b]
            dct_blk = cv2.dct(blk)
            if exclude_dc:
                dct_blk[0, 0] = 0.0
            # Rank by energy (abs magnitude)
            flat = np.abs(dct_blk)
            # Quick threshold to skip tiny noise
            ys_u, xs_v = np.where(flat >= q * 0.5)
            for v, u in zip(ys_u.tolist(), xs_v.tolist()):
                val = float(dct_blk[v, u])
                q_amp = int(round(val / q))
                if q_amp == 0:
                    continue
                cands.append((abs(val), bx, by, u, v, q_amp))

    cands.sort(key=lambda t: t[0], reverse=True)
    chosen = [[bx, by, u, v, q_amp] for _, bx, by, u, v, q_amp in cands[:max(0, int(max_coeffs))]]

    # Evaluate reconstructed result directly in float32 (zero 127.5->128 bias)
    rec = render_frequency_field_residual(
        w, h, coefficients=chosen, block_size=b, stride=st,
        quant_step=q, strength=1.0, overlap=overlap, scale=1.0,
    )
    out_f = base_u8.astype(np.float32).copy()
    if rec is not None:
        (x0, y0, x1, y1), acc = rec
        out_f[y0:y1, x0:x1] = np.clip(out_f[y0:y1, x0:x1] + acc[:, :, None], 0.0, 255.0)
    out_rgb = np.clip(np.rint(out_f), 0, 255).astype(np.uint8)
    diff = np.abs(ref_rgb.astype(np.float32) - out_rgb.astype(np.float32))
    return {
        "coefficients": chosen,
        "count": len(chosen),
        "block_size": b,
        "stride": st,
        "quant_step": q,
        "overlap": overlap,
        "mae": round(float(np.mean(diff)), 4),
        "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
        "rendered_rgb": out_rgb,
    }


DEFAULT_TEXTURE_DICT_PATH = Path(__file__).resolve().parents[1] / "assets" / "texture_dict" / "default_dict.json"


def load_texture_dictionary(dict_path: Path | None = None) -> dict[int, np.ndarray]:
    """Load shared texture atoms {atom_id: 2D float32 zero-mean unit-norm patch}."""
    p = dict_path or DEFAULT_TEXTURE_DICT_PATH
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    out: dict[int, np.ndarray] = {}
    for a in data.get("atoms", []):
        out[int(a["id"])] = np.asarray(a["patch"], dtype=np.float32)
    return out


def save_texture_atom_to_dict(
    patch_2d: np.ndarray,
    name: str,
    tags: list[str] | None = None,
    source: str = "brush",
    dict_path: Path | None = None,
    patch_size: int = 16,
) -> dict[str, Any]:
    """Precipitate a 2D residual/brush texture patch into the shared texture dictionary."""
    p = dict_path or DEFAULT_TEXTURE_DICT_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        data = {"v": 1, "patch_size": patch_size, "atoms": []}

    arr = cv2.resize(patch_2d.astype(np.float32), (patch_size, patch_size), interpolation=cv2.INTER_AREA)
    arr -= float(np.mean(arr))
    norm = float(np.linalg.norm(arr))
    if norm < 1e-6:
        raise ValueError("Texture patch has near-zero variance; cannot save empty atom")
    arr /= norm

    atoms = list(data.get("atoms", []))
    next_id = (max(int(a["id"]) for a in atoms) + 1) if atoms else 0
    entry = {
        "id": next_id,
        "name": str(name),
        "tags": [str(t) for t in (tags or ["custom"])],
        "size": patch_size,
        "source": source,
        "patch": [[round(float(v), 5) for v in row] for row in arr],
    }
    atoms.append(entry)
    data["atoms"] = atoms
    p.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return {"ok": True, "atom_id": next_id, "name": name, "total_atoms": len(atoms), "dict_path": str(p)}


def build_texture_dictionary(
    images_rgb: list[np.ndarray],
    n_atoms: int = 64,
    patch_size: int = 16,
    samples_per_image: int = 800,
    dict_path: Path | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Cluster high-frequency residual patches across training images into a shared dictionary."""
    ps = int(patch_size)
    patches: list[np.ndarray] = []
    rng = np.random.default_rng(42)

    for im in images_rgb:
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hf = gray - cv2.GaussianBlur(gray, (0, 0), 3.0)
        h, w = hf.shape
        if h <= ps + 2 or w <= ps + 2:
            continue
        # Sample high-variance patches
        cand_y = rng.integers(1, h - ps - 1, size=samples_per_image * 3)
        cand_x = rng.integers(1, w - ps - 1, size=samples_per_image * 3)
        scored: list[tuple[float, np.ndarray]] = []
        for y0, x0 in zip(cand_y.tolist(), cand_x.tolist()):
            sub = hf[y0:y0 + ps, x0:x0 + ps]
            sub_zm = sub - float(np.mean(sub))
            nrm = float(np.linalg.norm(sub_zm))
            if nrm > 8.0:
                scored.append((nrm, (sub_zm / nrm).reshape(-1)))
        scored.sort(key=lambda t: t[0], reverse=True)
        for _, vec in scored[:samples_per_image]:
            patches.append(vec)

    if len(patches) < n_atoms:
        raise ValueError(f"Insufficient high-variance patches ({len(patches)}) for {n_atoms} atoms")

    mat = np.asarray(patches, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1e-3)
    _, _, centers = cv2.kmeans(mat, int(n_atoms), None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    p = dict_path or DEFAULT_TEXTURE_DICT_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    atoms_out: list[dict[str, Any]] = []
    for idx in range(len(centers)):
        c = centers[idx].reshape(ps, ps)
        c -= float(np.mean(c))
        nrm = max(1e-6, float(np.linalg.norm(c)))
        c /= nrm
        atoms_out.append({
            "id": idx,
            "name": f"atom_{idx:02d}",
            "tags": [str(t) for t in (tags or ["shared"])],
            "size": ps,
            "source": "clustered",
            "patch": [[round(float(v), 5) for v in row] for row in c],
        })
    payload = {"v": 1, "patch_size": ps, "atoms": atoms_out}
    p.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return {"ok": True, "n_atoms": len(atoms_out), "samples_used": len(patches), "dict_path": str(p)}


def render_texture_stamps_residual(
    w: int,
    h: int,
    stamps: list[Any],
    dict_atoms: dict[int, np.ndarray] | None = None,
    strength_scale: float = 1.0,
    scale: float = 1.0,
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Evaluate instanced texture_stamp primitives into a tight signed float32 residual patch."""
    if not stamps or abs(float(strength_scale)) <= 1e-4:
        return None
    atoms = dict_atoms if dict_atoms is not None else load_texture_dictionary()
    if not atoms:
        return None

    ref_dim = float(max(w, h))
    ux0, uy0, ux1, uy1 = w, h, 0, 0
    prepared: list[tuple[int, int, int, int, np.ndarray, float]] = []
    win_cache: dict[tuple[int, int], np.ndarray] = {}

    for s in stamps:
        if not isinstance(s, (list, tuple)) or len(s) < 6:
            continue
        aid = int(s[0])
        atom = atoms.get(aid)
        if atom is None:
            continue
        cx, cy = float(s[1]) * w, float(s[2]) * h
        sz_px = max(4, int(round(float(s[3]) * ref_dim)))
        rot_deg = float(s[4])
        amp = float(s[5]) * float(strength_scale)
        if abs(amp) <= 1e-4:
            continue

        x0 = max(0, int(round(cx - sz_px * 0.5)))
        y0 = max(0, int(round(cy - sz_px * 0.5)))
        x1 = min(w, x0 + sz_px)
        y1 = min(h, y0 + sz_px)
        if x1 <= x0 or y1 <= y0:
            continue

        patch = cv2.resize(atom, (sz_px, sz_px), interpolation=cv2.INTER_CUBIC)
        rot_mod = rot_deg % 360.0
        if abs(rot_mod % 90.0) < 0.25:
            k_rot = int(round(rot_mod / 90.0)) % 4
            if k_rot:
                patch = np.rot90(patch, k_rot)
        else:
            m_rot = cv2.getRotationMatrix2D(((sz_px - 1) * 0.5, (sz_px - 1) * 0.5), rot_deg, 1.0)
            patch = cv2.warpAffine(patch, m_rot, (sz_px, sz_px), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        if (sz_px, sz_px) not in win_cache:
            wy = np.sin(np.linspace(0.0, math.pi, sz_px, dtype=np.float32))[:, None]
            wx = np.sin(np.linspace(0.0, math.pi, sz_px, dtype=np.float32))[None, :]
            win_cache[(sz_px, sz_px)] = wy * wx
        patch = patch * win_cache[(sz_px, sz_px)] * amp

        px0 = x0 - int(round(cx - sz_px * 0.5))
        py0 = y0 - int(round(cy - sz_px * 0.5))
        sub = patch[py0:py0 + (y1 - y0), px0:px0 + (x1 - x0)]
        ux0, uy0 = min(ux0, x0), min(uy0, y0)
        ux1, uy1 = max(ux1, x1), max(uy1, y1)
        prepared.append((x0, y0, x1, y1, sub, amp))

    if not prepared or ux1 <= ux0 or uy1 <= uy0:
        return None

    acc = np.zeros((uy1 - uy0, ux1 - ux0), dtype=np.float32)
    for x0, y0, x1, y1, sub, _ in prepared:
        acc[y0 - uy0:y1 - uy0, x0 - ux0:x1 - ux0] += sub
    return (ux0, uy0, ux1, uy1), acc


def render_texture_stamps_rgba(
    w: int,
    h: int,
    stamps: list[Any],
    dict_atoms: dict[int, np.ndarray] | None = None,
    strength_scale: float = 1.0,
    opacity: float = 1.0,
    scale: float = 1.0,
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Render instanced texture_stamp primitives as RGBA patch."""
    if float(opacity) <= 1e-4:
        return None
    res = render_texture_stamps_residual(
        w, h, stamps=stamps, dict_atoms=dict_atoms, strength_scale=strength_scale, scale=scale,
    )
    if res is None:
        return None
    (ux0, uy0, ux1, uy1), acc = res
    gray = np.clip(np.rint(127.5 + 0.5 * acc), 0, 255).astype(np.uint8)
    out = np.zeros((uy1 - uy0, ux1 - ux0, 4), dtype=np.uint8)
    out[:, :, 0] = gray
    out[:, :, 1] = gray
    out[:, :, 2] = gray
    out[:, :, 3] = int(round(max(0.0, min(1.0, float(opacity))) * 255.0))
    return (ux0, uy0, ux1, uy1), out


def fit_texture_dict(
    ref_rgb: np.ndarray,
    base_rgb: np.ndarray | None = None,
    dict_atoms: dict[int, np.ndarray] | None = None,
    max_stamps: int = 800,
    stamp_size_px: int = 20,
) -> dict[str, Any]:
    """Instantiate shared dictionary texture_stamps to reduce residual error on unseen images."""
    atoms = dict_atoms if dict_atoms is not None else load_texture_dictionary()
    if not atoms:
        raise ValueError("Shared texture dictionary is empty; build or save atoms first")

    h, w = ref_rgb.shape[:2]
    ref_dim = float(max(w, h))
    ref_y = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    base_u8 = np.full((h, w, 3), 255, dtype=np.uint8) if base_rgb is None else base_rgb
    base_y = cv2.cvtColor(base_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    res_y = ref_y - base_y

    sz = max(8, int(stamp_size_px))
    wy = np.sin(np.linspace(0.0, math.pi, sz, dtype=np.float32))[:, None]
    wx = np.sin(np.linspace(0.0, math.pi, sz, dtype=np.float32))[None, :]
    win = wy * wx

    # Precompute 4 rotated versions (0, 90, 180, 270) of every atom for ultra-fast matrix dot product
    cand_list: list[tuple[int, float, np.ndarray]] = []
    for aid, pat in atoms.items():
        p_sz = cv2.resize(pat, (sz, sz), interpolation=cv2.INTER_CUBIC)
        for k_rot in range(4):
            pr = np.rot90(p_sz, k_rot) * win
            n2 = float(np.sum(pr * pr))
            if n2 > 1e-6:
                cand_list.append((aid, float(k_rot * 90.0), pr / math.sqrt(n2)))

    atom_mat = np.stack([c[2].reshape(-1) for c in cand_list], axis=0)  # (M, sz*sz)
    bs = 8
    bh, bw = (h + bs - 1) // bs, (w + bs - 1) // bs
    err_map = np.abs(res_y)
    pad_h, pad_w = bh * bs - h, bw * bs - w
    block_max = np.pad(err_map, ((0, pad_h), (0, pad_w)), mode="constant").reshape(bh, bs, bw, bs).max(axis=(1, 3))

    stamps: list[list[Any]] = []
    half = sz // 2
    placed = 0
    rejects = 0
    while placed < max_stamps and rejects < 64:
        by, bx = divmod(int(np.argmax(block_max)), bw)
        if block_max[by, bx] < 2.0:
            break
        ry0, rx0 = by * bs, bx * bs
        ry1, rx1 = min(h, ry0 + bs), min(w, rx0 + bs)
        ly, lx = divmod(int(np.argmax(err_map[ry0:ry1, rx0:rx1])), rx1 - rx0)
        cx, cy = rx0 + lx, ry0 + ly

        x0 = max(0, cx - half)
        y0 = max(0, cy - half)
        x1 = min(w, x0 + sz)
        y1 = min(h, y0 + sz)
        if x1 - x0 != sz or y1 - y0 != sz:
            err_map[ry0:ry1, rx0:rx1] *= 0.25
            block_max[by, bx] = float(err_map[ry0:ry1, rx0:rx1].max())
            rejects += 1
            continue

        patch_res = res_y[y0:y1, x0:x1].reshape(-1)
        dots = atom_mat @ patch_res
        best_idx = int(np.argmax(np.abs(dots)))
        best_dot = float(dots[best_idx])
        if abs(best_dot) < 6.0:
            err_map[ry0:ry1, rx0:rx1] *= 0.25
            block_max[by, bx] = float(err_map[ry0:ry1, rx0:rx1].max())
            rejects += 1
            continue

        aid, rot_deg, unit_pat = cand_list[best_idx]
        # Note: unit_pat is already windowed & unit-norm, so raw amplitude on raw_win_pat = best_dot / norm(orig_win_pat)
        # Reconstruct exact strength factor for render_texture_stamps_rgba
        orig_win = cv2.resize(atoms[aid], (sz, sz), interpolation=cv2.INTER_CUBIC)
        if rot_deg != 0.0:
            orig_win = np.rot90(orig_win, int(rot_deg // 90))
        orig_win = orig_win * win
        orig_norm = max(1e-6, float(np.linalg.norm(orig_win)))
        strength = best_dot / orig_norm

        res_y[y0:y1, x0:x1] -= best_dot * unit_pat.reshape(sz, sz)
        err_map[y0:y1, x0:x1] = np.abs(res_y[y0:y1, x0:x1])
        for br in range(y0 // bs, min(bh, (y1 + bs - 1) // bs)):
            for bc in range(x0 // bs, min(bw, (x1 + bs - 1) // bs)):
                block_max[br, bc] = float(err_map[br * bs:min(h, (br + 1) * bs), bc * bs:min(w, (bc + 1) * bs)].max())

        stamps.append([
            aid,
            round((x0 + sz * 0.5) / w, 5),
            round((y0 + sz * 0.5) / h, 5),
            round(sz / ref_dim, 5),
            round(rot_deg, 1),
            round(strength, 2),
        ])
        placed += 1
        rejects = 0

    rec = render_texture_stamps_residual(w, h, stamps=stamps, dict_atoms=atoms, scale=1.0)
    out_f = base_u8.astype(np.float32).copy()
    if rec is not None:
        (x0, y0, x1, y1), acc = rec
        out_f[y0:y1, x0:x1] = np.clip(out_f[y0:y1, x0:x1] + acc[:, :, None], 0.0, 255.0)
    out_rgb = np.clip(np.rint(out_f), 0, 255).astype(np.uint8)
    diff = np.abs(ref_rgb.astype(np.float32) - out_rgb.astype(np.float32))
    return {
        "stamps": stamps,
        "count": len(stamps),
        "mae": round(float(np.mean(diff)), 4),
        "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
        "rendered_rgb": out_rgb,
    }


def auto_optimize_region(
    ref_rgb: np.ndarray,
    base_rgb: np.ndarray | None = None,
    region_bbox: list[float] | None = None,
    budget: int = 5000,
    mode: str = "hybrid",
    tag: str = "scene",
) -> dict[str, Any]:
    """High-level B-route commander optimizer: AdaptiveMesh + Gaussian2D (prune+realloc) + optional DCT/Fibers.

    Returns generated SceneIR nodes, rendered_rgb, mae, and cost stats without requiring the LLM
    to manage low-level primitive coordinates.
    """
    h, w = ref_rgb.shape[:2]
    b_total = max(50, int(budget))
    work_ref = ref_rgb
    work_base = base_rgb
    x0_px, y0_px, x1_px, y1_px = 0, 0, w, h

    if region_bbox and len(region_bbox) == 4:
        x0_px = max(0, min(w - 8, int(round(float(region_bbox[0]) * w))))
        y0_px = max(0, min(h - 8, int(round(float(region_bbox[1]) * h))))
        x1_px = max(x0_px + 8, min(w, int(round(float(region_bbox[2]) * w))))
        y1_px = max(y0_px + 8, min(h, int(round(float(region_bbox[3]) * h))))
        work_ref = ref_rgb[y0_px:y1_px, x0_px:x1_px]
        if base_rgb is not None:
            work_base = base_rgb[y0_px:y1_px, x0_px:x1_px]

    rh, rw = work_ref.shape[:2]
    nodes: list[dict[str, Any]] = []

    # 1. Base adaptive mesh (~10-12% of budget, capped 600) if starting from blank or full-scene
    gm_node = None
    cur_base = work_base
    if cur_base is None:
        gm_budget = min(600, max(36, int(b_total * 0.12)))
        gm_fit = fit_gradient_mesh(work_ref, max_points=gm_budget, min_spacing_px=6, mode="adaptive")
        gm_opt = optimize_adaptive_mesh_colors(work_ref, gm_fit["control_points"], iterations=4)
        pts = gm_opt["control_points"]
        if region_bbox:
            pts = [[round((x0_px + p[0] * rw) / w, 4), round((y0_px + p[1] * rh) / h, 4), p[2]] for p in pts]
        gm_node = {
            "id": f"gm_{tag}",
            "type": "gradient_mesh",
            "layer": "base",
            "tags": [tag],
            "mesh_mode": "adaptive",
            "pts": pts,
            "feather": 0.01,
            "opacity": 1.0,
        }
        nodes.append(gm_node)
        cur_base = gm_opt["mesh_rgb"]
        rem = max(0, b_total - len(pts))
    else:
        rem = b_total

    # 2. Allocate remaining budget across Gaussian2D + optional frequency_field + fiber_trace
    use_hybrid = (mode in ("hybrid", "auto")) and rem >= 800
    ff_budget = min(1024, max(0, int(rem * 0.18))) if (use_hybrid and not region_bbox) else 0
    ft_budget = min(300, max(0, int(rem * 0.06))) if use_hybrid else 0
    gs_budget = max(1, rem - ff_budget - ft_budget)

    fit_gs = fit_gaussian_splats(
        work_ref, base_rgb=cur_base, max_splats=gs_budget,
        min_radius_px=1.0, edge_weight=0.45, refine_steps=2,
    )
    # Prune lowest 10% visibility splats and reallocate to fine residual
    ref_1 = refine_gaussian_splats(work_ref, fit_gs["splats"], base_rgb=cur_base, iterations=4, prune_ratio=0.10)
    if ref_1["pruned"] > 0:
        realloc = fit_gaussian_splats(
            work_ref, base_rgb=ref_1["rendered_rgb"], max_splats=ref_1["pruned"],
            min_radius_px=0.95, edge_weight=0.55, refine_steps=2,
        )
        merged_gs = ref_1["splats"] + realloc["splats"]
    else:
        merged_gs = ref_1["splats"]

    ref_2 = refine_gaussian_splats(work_ref, merged_gs, base_rgb=cur_base, iterations=4)
    if gm_node is not None and not region_bbox:
        gm_joint = optimize_adaptive_mesh_colors(
            work_ref, gm_node["pts"], iterations=3,
            trans_map=ref_2["trans_map"], gauss_comp=ref_2["gauss_comp"],
        )
        gm_node["pts"] = gm_joint["control_points"]
        cur_base = gm_joint["mesh_rgb"]
        ref_2 = refine_gaussian_splats(work_ref, ref_2["splats"], base_rgb=cur_base, iterations=3)

    splats_out = ref_2["splats"]
    if region_bbox:
        ref_dim_sub = float(max(rw, rh))
        ref_dim_full = float(max(w, h))
        splats_out = [
            [
                round((x0_px + s[0] * rw) / w, 5),
                round((y0_px + s[1] * rh) / h, 5),
                round(s[2] * ref_dim_sub / ref_dim_full, 5),
                round(s[3] * ref_dim_sub / ref_dim_full, 5),
                s[4], s[5], s[6],
            ]
            for s in splats_out
        ]
    nodes.append({"id": f"gs_{tag}", "type": "gaussian_splat", "layer": "paint", "tags": [tag], "splats": splats_out})
    cur_rgb = ref_2["rendered_rgb"]

    # 3. Optional Hessian ridge fibers + sparse overlapping DCT polish
    if ft_budget > 0:
        ft_res = fit_fiber_trace(work_ref, base_rgb=cur_rgb, max_fibers=ft_budget, width_range=(0.45, 1.0), min_len_px=3.0)
        if ft_res["fibers"]:
            fibers_out = ft_res["fibers"]
            if region_bbox:
                fibers_out = [
                    [[[round((x0_px + p[0] * rw) / w, 4), round((y0_px + p[1] * rh) / h, 4)] for p in f[0]], f[1], f[2], f[3]]
                    for f in fibers_out
                ]
            nodes.append({"id": f"ft_{tag}", "type": "fiber_trace", "layer": "detail", "tags": [tag], "fibers": fibers_out})
            cur_rgb = ft_res["rendered_rgb"]

    if ff_budget > 0 and not region_bbox:
        ff_res = fit_frequency_field(work_ref, base_rgb=cur_rgb, max_coeffs=ff_budget, block_size=16, overlap=True, quant_step=2.0)
        if ff_res["coefficients"]:
            nodes.append({
                "id": f"ff_{tag}", "type": "frequency_field", "layer": "detail", "tags": [tag],
                "blend_mode": "linear_light", "block_size": 16, "stride": 8, "quant_step": 2.0,
                "strength": 1.0, "overlap": True, "coefficients": ff_res["coefficients"],
            })
            cur_rgb = ff_res["rendered_rgb"]

    diff = np.abs(work_ref.astype(np.float32) - cur_rgb.astype(np.float32))
    return {
        "nodes": nodes,
        "rendered_rgb": cur_rgb,
        "mae": round(float(np.mean(diff)), 4),
        "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
    }


def _adjust_color_val(
    col: str | list[int] | tuple[int, ...],
    brightness: float = 0.0,
    warmth: float = 0.0,
    saturation: float = 0.0,
) -> str:
    """Shift RGB brightness [-100,100], warmth [-50,50], and saturation [-1,1]."""
    r, g, b = [float(v) for v in _parse_color(col)]
    if saturation != 0.0:
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        fac = max(0.0, 1.0 + float(saturation))
        r = lum + (r - lum) * fac
        g = lum + (g - lum) * fac
        b = lum + (b - lum) * fac
    r += float(brightness) + float(warmth)
    g += float(brightness) + float(warmth) * 0.25
    b += float(brightness) - float(warmth)
    return _color_to_hex((int(round(max(0.0, min(255.0, r)))), int(round(max(0.0, min(255.0, g)))), int(round(max(0.0, min(255.0, b))))))


def _node_tags(node: dict[str, Any]) -> list[str]:
    raw = node.get("tags")
    if isinstance(raw, list) and raw:
        return [str(t) for t in raw]
    if node.get("tag"):
        return [str(node["tag"])]
    return ["untagged"]


def _node_stats(node: dict[str, Any]) -> tuple[int, list[float], str]:
    """Return (primitive_count, [x0,y0,x1,y1], mean_hex) for compact LLM summary."""
    ntype = node.get("type")
    xs: list[float] = []
    ys: list[float] = []
    cols: list[tuple[int, int, int]] = []
    cnt = 1

    if ntype == "gaussian_splat":
        splats = node.get("splats") or []
        cnt = len(splats) if splats else (1 if "center" in node else 0)
        for s in splats:
            xs.append(float(s[0]))
            ys.append(float(s[1]))
            cols.append(_parse_color(s[5]))
        if not splats and "center" in node:
            xs.append(float(node["center"][0]))
            ys.append(float(node["center"][1]))
            cols.append(_parse_color(node.get("color", "#000000")))
    elif ntype == "fiber_trace":
        fibers = node.get("fibers") or []
        cnt = len(fibers)
        for f in fibers:
            for px, py in f[0]:
                xs.append(float(px))
                ys.append(float(py))
            cols.append(_parse_color(f[2]))
    elif ntype == "gradient_mesh":
        pts = node.get("pts") or []
        cnt = len(pts)
        for p in pts:
            if isinstance(p, (list, tuple)) and len(p) >= 3 and isinstance(p[0], (int, float)):
                xs.append(float(p[0]))
                ys.append(float(p[1]))
                cols.append(_parse_color(p[2]))
    elif ntype == "brush_group":
        ops = node.get("ops") or []
        cnt = len(ops)
        for op in ops:
            args = op.get("args", {})
            for p in args.get("points", []) or []:
                if len(p) >= 2:
                    xs.append(float(p[0]))
                    ys.append(float(p[1]))
            for st in args.get("strokes", []) or []:
                for p in st.get("points", []) or []:
                    if len(p) >= 2:
                        xs.append(float(p[0]))
                        ys.append(float(p[1]))
            if "color" in args:
                cols.append(_parse_color(args["color"]))
    elif ntype == "curve":
        path = node.get("path")
        if isinstance(path, list):
            for p in path:
                if len(p) >= 2:
                    xs.append(float(p[0]))
                    ys.append(float(p[1]))
        col = node.get("color", "#1A1A1A")
        cols.append(_parse_color(col[0] if isinstance(col, list) else col))
    elif ntype == "frequency_field":
        coeffs = node.get("coefficients") or []
        cnt = len(coeffs)
        cols.append((128, 128, 128))
    elif ntype == "texture_stamp":
        stamps = node.get("stamps") or []
        cnt = len(stamps)
        for s in stamps:
            xs.append(float(s[1]))
            ys.append(float(s[2]))
        cols.append((128, 128, 128))

    bbox = [round(min(xs), 3), round(min(ys), 3), round(max(xs), 3), round(max(ys), 3)] if xs else [0.0, 0.0, 1.0, 1.0]
    if cols:
        arr = np.asarray(cols, dtype=np.float32).mean(axis=0)
        mean_hex = _color_to_hex((int(round(arr[0])), int(round(arr[1])), int(round(arr[2]))))
    else:
        mean_hex = "#808080"
    return cnt, bbox, mean_hex


class SceneIR:
    """Compact, editable Scene IR stored in session/scene.json."""

    def __init__(self, width: int, height: int, mode: str = "photo") -> None:
        self.width = int(width)
        self.height = int(height)
        self.mode = mode
        self.nodes: list[dict[str, Any]] = []

    def add_or_update_node(self, node: dict[str, Any]) -> dict[str, Any]:
        nid = node.get("id")
        if nid:
            for i, existing in enumerate(self.nodes):
                if existing.get("id") == nid:
                    self.nodes[i] = node
                    return node
        else:
            node["id"] = f"{node.get('type', 'node')}_{len(self.nodes) + 1}"
        self.nodes.append(node)
        return node

    def append_brush_op(self, layer: str, tag: str, cmd: str, args: dict[str, Any]) -> str:
        """Append a traditional brush operation into a semantic brush_group node."""
        clean_tag = str(tag or "untagged").strip() or "untagged"
        gid = f"brush_{layer}_{clean_tag}"
        for n in self.nodes:
            if n.get("id") == gid and n.get("type") == "brush_group":
                n.setdefault("ops", []).append({"cmd": cmd, "args": args})
                return gid
        self.nodes.append({
            "id": gid,
            "type": "brush_group",
            "layer": layer,
            "tags": [clean_tag],
            "ops": [{"cmd": cmd, "args": args}],
        })
        return gid

    def split_node_by_masks(
        self,
        node_id: str,
        masks: dict[str, np.ndarray],
        default_tag: str = "other",
    ) -> dict[str, Any]:
        """Split a gaussian_splat or fiber_trace node into semantic tag-grouped nodes."""
        idx = next((i for i, n in enumerate(self.nodes) if n.get("id") == node_id), None)
        if idx is None:
            raise ValueError(f"Node not found: {node_id!r}")
        node = self.nodes[idx]
        ntype = node.get("type")
        if ntype not in ("gaussian_splat", "fiber_trace"):
            raise ValueError(f"Cannot split node type {ntype!r}")

        def _pick_tag(nx: float, ny: float) -> str:
            for tname, m in masks.items():
                mh, mw = m.shape[:2]
                px = max(0, min(mw - 1, int(round(nx * mw))))
                py = max(0, min(mh - 1, int(round(ny * mh))))
                if float(m[py, px]) > 0.5:
                    return tname
            return default_tag

        groups: dict[str, list[Any]] = {}
        items = node.get("splats", []) if ntype == "gaussian_splat" else node.get("fibers", [])
        for it in items:
            if ntype == "gaussian_splat":
                t = _pick_tag(float(it[0]), float(it[1]))
            else:
                pts = it[0]
                mx = sum(float(p[0]) for p in pts) / max(1, len(pts))
                my = sum(float(p[1]) for p in pts) / max(1, len(pts))
                t = _pick_tag(mx, my)
            groups.setdefault(t, []).append(it)

        new_nodes: list[dict[str, Any]] = []
        key = "splats" if ntype == "gaussian_splat" else "fibers"
        prefix = "gs" if ntype == "gaussian_splat" else "ft"
        for tname, sub_items in groups.items():
            new_nodes.append({
                "id": f"{prefix}_{tname}",
                "type": ntype,
                "layer": node.get("layer", "paint"),
                "tags": [tname],
                key: sub_items,
            })
        self.nodes = self.nodes[:idx] + new_nodes + self.nodes[idx + 1:]
        return {"ok": True, "split_into": {n["id"]: len(n[key]) for n in new_nodes}}

    def query_summary(self, tag: str | None = None, include_nodes: bool = False) -> dict[str, Any]:
        """Return a token-saving semantic region summary (or single-tag drilldown)."""
        regions: dict[str, dict[str, Any]] = {}
        total_prims = 0
        matched_nodes: list[dict[str, Any]] = []

        for node in self.nodes:
            tags = _node_tags(node)
            cnt, bbox, mean_hex = _node_stats(node)
            total_prims += cnt
            if tag and tag not in tags:
                continue
            if include_nodes and tag:
                matched_nodes.append(node)
            for t in tags:
                entry = regions.setdefault(t, {
                    "nodes": [],
                    "types": [],
                    "primitives": 0,
                    "bbox": [1.0, 1.0, 0.0, 0.0],
                    "mean_color": mean_hex,
                })
                entry["nodes"].append(node.get("id"))
                nt = str(node.get("type"))
                if nt not in entry["types"]:
                    entry["types"].append(nt)
                entry["primitives"] += cnt
                entry["bbox"] = [
                    min(entry["bbox"][0], bbox[0]),
                    min(entry["bbox"][1], bbox[1]),
                    max(entry["bbox"][2], bbox[2]),
                    max(entry["bbox"][3], bbox[3]),
                ]
                entry["mean_color"] = mean_hex

        out: dict[str, Any] = {
            "total_nodes": len(self.nodes),
            "total_primitives": total_prims,
            "regions": regions,
        }
        if include_nodes and tag:
            out["matched_nodes"] = matched_nodes
        return out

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
        """Batch-edit all nodes matching tag or node_id (works on SceneIR & brush_group)."""
        if not tag and not node_id:
            raise ValueError("Provide `tag` or `node_id`")

        def _matches(n: dict[str, Any]) -> bool:
            if node_id and n.get("id") == node_id:
                return True
            if tag and tag in _node_tags(n):
                return True
            return False

        affected_layers: set[str] = set()
        affected_brush_layers: set[str] = set()
        affected_ids: list[str] = []

        if delete:
            kept: list[dict[str, Any]] = []
            for n in self.nodes:
                if _matches(n):
                    affected_ids.append(str(n.get("id")))
                    lname = str(n.get("layer", "paint"))
                    affected_layers.add(lname)
                    if n.get("type") == "brush_group":
                        affected_brush_layers.add(lname)
                else:
                    kept.append(n)
            self.nodes = kept
            return {
                "ok": True,
                "deleted": affected_ids,
                "affected_layers": sorted(affected_layers),
                "needs_brush_replay": sorted(affected_brush_layers),
            }

        op_fac = max(0.0, float(opacity_scale))
        for n in self.nodes:
            if not _matches(n):
                continue
            affected_ids.append(str(n.get("id")))
            lname = str(n.get("layer", "paint"))
            affected_layers.add(lname)
            ntype = n.get("type")

            if ntype == "gaussian_splat":
                for sp in n.get("splats") or []:
                    sp[5] = _adjust_color_val(sp[5], brightness, warmth, saturation)
                    sp[6] = round(max(0.0, min(1.0, float(sp[6]) * op_fac)), 4)
                if "color" in n:
                    n["color"] = _adjust_color_val(n["color"], brightness, warmth, saturation)
                    n["opacity"] = round(max(0.0, min(1.0, float(n.get("opacity", 1.0)) * op_fac)), 4)
            elif ntype == "gradient_mesh":
                for p in n.get("pts") or []:
                    if isinstance(p, (list, tuple)) and len(p) >= 3 and isinstance(p[0], (int, float)):
                        p[2] = _adjust_color_val(p[2], brightness, warmth, saturation)
                if op_fac != 1.0:
                    n["opacity"] = round(max(0.0, min(1.0, float(n.get("opacity", 1.0)) * op_fac)), 4)
            elif ntype == "fiber_trace":
                for f in n.get("fibers") or []:
                    f[2] = _adjust_color_val(f[2], brightness, warmth, saturation)
                    f[3] = round(max(0.0, min(1.0, float(f[3]) * op_fac)), 4)
            elif ntype == "curve":
                col = n.get("color", "#1A1A1A")
                if isinstance(col, list):
                    n["color"] = [_adjust_color_val(c, brightness, warmth, saturation) for c in col]
                else:
                    n["color"] = _adjust_color_val(col, brightness, warmth, saturation)
                if op_fac != 1.0:
                    op = n.get("opacity", 1.0)
                    n["opacity"] = [round(max(0.0, min(1.0, float(v) * op_fac)), 4) for v in op] if isinstance(op, list) else round(max(0.0, min(1.0, float(op) * op_fac)), 4)
            elif ntype == "texture_field":
                if op_fac != 1.0:
                    n["opacity"] = round(max(0.0, min(1.0, float(n.get("opacity", 0.45)) * op_fac)), 4)
            elif ntype == "frequency_field":
                if op_fac != 1.0:
                    n["strength"] = round(max(0.0, float(n.get("strength", 1.0)) * op_fac), 4)
            elif ntype == "texture_stamp":
                if op_fac != 1.0:
                    n["strength_scale"] = round(max(0.0, float(n.get("strength_scale", 1.0)) * op_fac), 4)
            elif ntype == "brush_group":
                affected_brush_layers.add(lname)
                for op in n.get("ops") or []:
                    args = op.get("args", {})
                    if "color" in args and args["color"] is not None:
                        args["color"] = list(_parse_color(_adjust_color_val(args["color"], brightness, warmth, saturation)))
                    if op_fac != 1.0 and "opacity" in args and args["opacity"] is not None:
                        args["opacity"] = round(max(0.05, min(1.0, float(args["opacity"]) * op_fac)), 4)
                    for st in args.get("strokes", []) or []:
                        if "color" in st and st["color"] is not None:
                            st["color"] = list(_parse_color(_adjust_color_val(st["color"], brightness, warmth, saturation)))
                        if op_fac != 1.0 and "opacity" in st and st["opacity"] is not None:
                            st["opacity"] = round(max(0.05, min(1.0, float(st["opacity"]) * op_fac)), 4)

        return {
            "ok": True,
            "edited": affected_ids,
            "affected_layers": sorted(affected_layers),
            "needs_brush_replay": sorted(affected_brush_layers),
        }

    def to_compact_json(self) -> str:
        payload = {"v": 1, "w": self.width, "h": self.height, "mode": self.mode, "nodes": self.nodes}
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

    def save(self, path: Path) -> None:
        path.write_text(self.to_compact_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SceneIR":
        data = json.loads(path.read_text(encoding="utf-8"))
        ir = cls(width=int(data.get("w", 1024)), height=int(data.get("h", 1024)), mode=str(data.get("mode", "photo")))
        ir.nodes = list(data.get("nodes", []))
        return ir

    def render_all(self, scale: float = 1.0) -> dict[str, np.ndarray]:
        """Re-render all scene nodes by layer at an arbitrary resolution scale (e.g. 1.0, 2.0, 4.0)."""
        tw = max(1, int(round(self.width * scale)))
        th = max(1, int(round(self.height * scale)))
        layers_rgba: dict[str, np.ndarray] = {}

        for node in self.nodes:
            ntype = node.get("type")
            lname = str(node.get("layer", "paint"))
            buf = layers_rgba.setdefault(lname, np.zeros((th, tw, 4), dtype=np.uint8))
            rendered = None
            if ntype == "curve":
                rendered = render_curve_rgba(
                    tw,
                    th,
                    path=node.get("path"),
                    width=node.get("w", 1.0),
                    color=node.get("color", "#1A1A1A"),
                    opacity=node.get("opacity", 1.0),
                    feather=node.get("feather", 0.5),
                    scale=scale,
                )
            elif ntype == "gradient_mesh":
                rendered = render_gradient_mesh_rgba(
                    tw,
                    th,
                    control_points=node.get("pts", []),
                    mesh_mode=node.get("mesh_mode", "scatter"),
                    region_poly=node.get("poly"),
                    feather=node.get("feather", 0.02),
                    opacity=node.get("opacity", 1.0),
                )
            elif ntype == "gaussian_splat":
                splats = node.get("splats")
                if not splats and "center" in node:
                    c_xy = node.get("center", [0.5, 0.5])
                    r_xy = node.get("radius", [0.05, 0.05])
                    splats = [[
                        c_xy[0], c_xy[1], r_xy[0], r_xy[1],
                        node.get("rotation", 0.0),
                        node.get("color", "#000000"),
                        node.get("opacity", 1.0),
                    ]]
                rendered = render_gaussian_splats_rgba(tw, th, splats=splats or [])
            elif ntype == "fiber_trace":
                rendered = render_fiber_trace_rgba(tw, th, fibers=node.get("fibers", []), scale=scale)
            elif ntype == "texture_field":
                rendered = render_texture_field_rgba(
                    tw,
                    th,
                    region_poly=node.get("poly"),
                    amplitude=node.get("amplitude", 4.5),
                    grain_scale=node.get("grain_scale", 1.2),
                    seed=node.get("seed", 42),
                    opacity=node.get("opacity", 0.45),
                    feather=node.get("feather", 0.02),
                    scale=scale,
                    mode=node.get("mode", "pores"),
                    pore_color=node.get("pore_color", "#7A4C37"),
                )
            elif ntype == "frequency_field":
                rendered = render_frequency_field_rgba(
                    tw,
                    th,
                    coefficients=node.get("coefficients", []),
                    block_size=node.get("block_size", 16),
                    stride=node.get("stride", 8),
                    quant_step=node.get("quant_step", 2.0),
                    strength=node.get("strength", 1.0),
                    opacity=node.get("opacity", 1.0),
                    overlap=node.get("overlap", True),
                    scale=scale,
                )
            elif ntype == "texture_stamp":
                rendered = render_texture_stamps_rgba(
                    tw,
                    th,
                    stamps=node.get("stamps", []),
                    strength_scale=node.get("strength_scale", 1.0),
                    opacity=node.get("opacity", 1.0),
                    scale=scale,
                )
            if rendered is not None:
                (x0, y0, x1, y1), patch = rendered
                bmode = str(node.get("blend_mode", "normal"))
                _blend_patch_inplace(buf[y0:y1, x0:x1], patch, bmode)
        return layers_rgba

    def render_composite(
        self,
        bg_color: tuple[int, int, int] = (255, 255, 255),
        scale: float = 1.0,
    ) -> np.ndarray:
        """Render all nodes sequentially onto bg_color respecting PS blend modes (normal/soft_light/linear_light)."""
        tw = max(1, int(round(self.width * scale)))
        th = max(1, int(round(self.height * scale)))
        comp = np.zeros((th, tw, 4), dtype=np.uint8)
        comp[:, :, :3] = np.asarray(bg_color, dtype=np.uint8)
        comp[:, :, 3] = 255

        for node in self.nodes:
            ntype = node.get("type")
            rendered = None
            if ntype == "curve":
                rendered = render_curve_rgba(
                    tw, th, path=node.get("path"), width=node.get("w", 1.0),
                    color=node.get("color", "#1A1A1A"), opacity=node.get("opacity", 1.0),
                    feather=node.get("feather", 0.5), scale=scale,
                )
            elif ntype == "gradient_mesh":
                rendered = render_gradient_mesh_rgba(
                    tw, th, control_points=node.get("pts", []),
                    mesh_mode=node.get("mesh_mode", "scatter"), region_poly=node.get("poly"),
                    feather=node.get("feather", 0.02), opacity=node.get("opacity", 1.0),
                )
            elif ntype == "gaussian_splat":
                splats = node.get("splats")
                if not splats and "center" in node:
                    c_xy = node.get("center", [0.5, 0.5])
                    r_xy = node.get("radius", [0.05, 0.05])
                    splats = [[c_xy[0], c_xy[1], r_xy[0], r_xy[1], node.get("rotation", 0.0), node.get("color", "#000000"), node.get("opacity", 1.0)]]
                rendered = render_gaussian_splats_rgba(tw, th, splats=splats or [])
            elif ntype == "fiber_trace":
                rendered = render_fiber_trace_rgba(tw, th, fibers=node.get("fibers", []), scale=scale)
            elif ntype == "texture_field":
                rendered = render_texture_field_rgba(
                    tw, th, region_poly=node.get("poly"), amplitude=node.get("amplitude", 4.5),
                    grain_scale=node.get("grain_scale", 1.2), seed=node.get("seed", 42),
                    opacity=node.get("opacity", 0.45), feather=node.get("feather", 0.02),
                    scale=scale, mode=node.get("mode", "pores"), pore_color=node.get("pore_color", "#7A4C37"),
                )
            elif ntype == "frequency_field":
                bmode = str(node.get("blend_mode", "linear_light"))
                if bmode == "linear_light":
                    res_f = render_frequency_field_residual(
                        tw, th, coefficients=node.get("coefficients", []),
                        block_size=node.get("block_size", 16), stride=node.get("stride", 8),
                        quant_step=node.get("quant_step", 2.0), strength=node.get("strength", 1.0),
                        overlap=node.get("overlap", True), scale=scale,
                    )
                    if res_f is not None:
                        (rx0, ry0, rx1, ry1), acc = res_f
                        op = max(0.0, min(1.0, float(node.get("opacity", 1.0))))
                        sub = comp[ry0:ry1, rx0:rx1, :3].astype(np.float32)
                        comp[ry0:ry1, rx0:rx1, :3] = np.clip(np.rint(sub + acc[:, :, None] * op), 0, 255).astype(np.uint8)
                    continue
                rendered = render_frequency_field_rgba(
                    tw, th, coefficients=node.get("coefficients", []),
                    block_size=node.get("block_size", 16), stride=node.get("stride", 8),
                    quant_step=node.get("quant_step", 2.0), strength=node.get("strength", 1.0),
                    opacity=node.get("opacity", 1.0), overlap=node.get("overlap", True), scale=scale,
                )
            elif ntype == "texture_stamp":
                bmode = str(node.get("blend_mode", "linear_light"))
                if bmode == "linear_light":
                    res_f = render_texture_stamps_residual(
                        tw, th, stamps=node.get("stamps", []),
                        strength_scale=node.get("strength_scale", 1.0), scale=scale,
                    )
                    if res_f is not None:
                        (rx0, ry0, rx1, ry1), acc = res_f
                        op = max(0.0, min(1.0, float(node.get("opacity", 1.0))))
                        sub = comp[ry0:ry1, rx0:rx1, :3].astype(np.float32)
                        comp[ry0:ry1, rx0:rx1, :3] = np.clip(np.rint(sub + acc[:, :, None] * op), 0, 255).astype(np.uint8)
                    continue
                rendered = render_texture_stamps_rgba(
                    tw, th, stamps=node.get("stamps", []),
                    strength_scale=node.get("strength_scale", 1.0),
                    opacity=node.get("opacity", 1.0), scale=scale,
                )
            if rendered is not None:
                (x0, y0, x1, y1), patch = rendered
                _blend_patch_inplace(comp[y0:y1, x0:x1], patch, str(node.get("blend_mode", "normal")))
        return comp[:, :, :3]

    def compute_cost_stats(self) -> dict[str, Any]:
        """Compute full information-cost statistics (raw JSON, gzip bytes, scalar params, primitive counts)."""
        import gzip
        import hashlib

        raw = self.to_compact_json().encode("utf-8")
        gz = gzip.compress(raw, compresslevel=9)
        by_type: dict[str, dict[str, int]] = {}
        total_prims = 0
        total_scalars = 0

        def _count_scalars(obj: Any) -> int:
            if isinstance(obj, (int, float, str, bool)):
                return 1
            if isinstance(obj, list):
                return sum(_count_scalars(x) for x in obj)
            if isinstance(obj, dict):
                return sum(_count_scalars(v) for v in obj.values())
            return 0

        for n in self.nodes:
            nt = str(n.get("type", "unknown"))
            cnt, _, _ = _node_stats(n)
            sc = _count_scalars(n)
            total_prims += cnt
            total_scalars += sc
            entry = by_type.setdefault(nt, {"nodes": 0, "primitives": 0, "scalars": 0})
            entry["nodes"] += 1
            entry["primitives"] += cnt
            entry["scalars"] += sc

        dict_dep_bytes = 0
        dict_hash = None
        dict_ver = None
        if "texture_stamp" in by_type and DEFAULT_TEXTURE_DICT_PATH.exists():
            d_raw = DEFAULT_TEXTURE_DICT_PATH.read_bytes()
            dict_dep_bytes = len(gzip.compress(d_raw, compresslevel=9))
            dict_hash = hashlib.sha256(d_raw).hexdigest()[:12]
            dict_ver = "v1"

        return {
            "total_nodes": len(self.nodes),
            "total_primitives": total_prims,
            "total_scalars": total_scalars,
            "json_bytes": len(raw),
            "gzip_bytes": len(gz),
            "dictionary_dependency_bytes": dict_dep_bytes,
            "dictionary_version": dict_ver,
            "dictionary_hash": dict_hash,
            "by_type": by_type,
        }


def _blend_patch_inplace(dst: np.ndarray, src: np.ndarray, blend_mode: str = "normal") -> None:
    """Composite uint8 RGBA patch using normal, soft_light, or linear_light PS blend mode."""
    if blend_mode == "normal" or not np.any(dst[:, :, 3] > 0):
        _alpha_over_inplace(dst, src)
        return
    sa = src[:, :, 3:4].astype(np.float32) / 255.0
    if not np.any(sa > 0):
        return
    b = dst[:, :, :3].astype(np.float32) / 255.0
    s = src[:, :, :3].astype(np.float32) / 255.0
    if blend_mode == "linear_light":
        blended = np.clip(b + 2.0 * s - 1.0, 0.0, 1.0)
    elif blend_mode == "soft_light":
        d_b = np.where(b <= 0.25, ((16.0 * b - 12.0) * b + 4.0) * b, np.sqrt(np.maximum(b, 0.0)))
        blended = np.where(s <= 0.5, b - (1.0 - 2.0 * s) * b * (1.0 - b), b + (2.0 * s - 1.0) * (d_b - b))
        blended = np.clip(blended, 0.0, 1.0)
    else:
        _alpha_over_inplace(dst, src)
        return
    out_rgb = (1.0 - sa) * b + sa * blended
    dst[:, :, :3] = np.clip(np.rint(out_rgb * 255.0), 0, 255).astype(np.uint8)


def _alpha_over_inplace(dst: np.ndarray, src: np.ndarray) -> None:
    """Standard Porter-Duff Source-Over composite on uint8 RGBA slices."""
    sa = src[:, :, 3:4].astype(np.float32) / 255.0
    if not np.any(sa > 0):
        return
    da = dst[:, :, 3:4].astype(np.float32) / 255.0
    out_a = sa + da * (1.0 - sa)
    safe_a = np.maximum(out_a, 1e-6)
    out_rgb = (src[:, :, :3].astype(np.float32) * sa + dst[:, :, :3].astype(np.float32) * da * (1.0 - sa)) / safe_a
    dst[:, :, :3] = np.clip(np.rint(out_rgb), 0, 255).astype(np.uint8)
    dst[:, :, 3:4] = np.clip(np.rint(out_a * 255.0), 0, 255).astype(np.uint8)
