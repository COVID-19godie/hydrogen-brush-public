"""ctypes wrapper for the C++ multi-bristle Chinese ink brush engine (_ink_brush.so)."""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
INK_SO_PATH = ROOT_DIR / "engine" / "_ink_brush.so"

INK_BRUSH_KINDS: dict[str, int] = {
    "langhao": 0,
    "yanghao": 1,
    "jianhao": 2,
    "kubi": 3,
}


def _load_ink_lib():
    lib = ctypes.CDLL(str(INK_SO_PATH))
    lib.ink_render_stroke.argtypes = [
        ctypes.c_int,     # width
        ctypes.c_int,     # height
        ctypes.c_int,     # brush_kind
        ctypes.c_uint32,  # seed
        ctypes.c_void_p,  # grain (float* or NULL)
        ctypes.c_void_p,  # pts13 (float*)
        ctypes.c_int,     # n_pts
        ctypes.c_void_p,  # out_pigment (float*)
        ctypes.c_void_p,  # out_water (float*)
        ctypes.c_void_p,  # out_rgb (float*)
    ]
    lib.ink_render_stroke.restype = None
    return lib


_INK_LIB = _load_ink_lib()


def is_ink_bristle_brush(brush_type: str) -> bool:
    return brush_type in INK_BRUSH_KINDS


def render_ink_stroke_buffers(
    w: int,
    h: int,
    brush_type: str,
    rich: dict[str, Any],
    *,
    grain: np.ndarray | None = None,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render a rich stroke through C++ multi-bristle physics into (pigment, water, rgb) float32 buffers."""
    arr6 = rich["points_6"]
    n = len(arr6)
    if n == 0:
        return (
            np.zeros((h, w), dtype=np.float32),
            np.zeros((h, w), dtype=np.float32),
            np.zeros((h, w, 3), dtype=np.float32),
        )

    pts13 = np.empty((n, 13), dtype=np.float32)
    pts13[:, 0:3] = arr6[:, 0:3]  # x_px, y_px, pressure
    pts13[:, 3] = rich["speed"]
    pts13[:, 4:6] = arr6[:, 4:6]  # xt, yt
    pts13[:, 6] = rich["ink"]
    pts13[:, 7] = rich["water"]
    pts13[:, 8] = rich["rotation"]
    pts13[:, 9] = rich["width_px"]
    pts13[:, 10:13] = np.clip(rich["color_rgb"] / 255.0, 0.0, 1.0)
    pts13 = np.ascontiguousarray(pts13, dtype=np.float32)

    grain_ptr = None
    grain_c = None
    if grain is not None:
        g2 = grain[:, :, 0] if grain.ndim == 3 else grain
        if g2.shape == (h, w):
            grain_c = np.ascontiguousarray(g2, dtype=np.float32)
            grain_ptr = grain_c.ctypes.data_as(ctypes.c_void_p)

    out_p = np.zeros((h, w), dtype=np.float32)
    out_w = np.zeros((h, w), dtype=np.float32)
    out_rgb = np.zeros((h, w, 3), dtype=np.float32)

    kind = INK_BRUSH_KINDS.get(brush_type, 0)
    _INK_LIB.ink_render_stroke(
        int(w),
        int(h),
        int(kind),
        ctypes.c_uint32(int(seed) & 0xFFFFFFFF),
        grain_ptr,
        pts13.ctypes.data_as(ctypes.c_void_p),
        int(n),
        out_p.ctypes.data_as(ctypes.c_void_p),
        out_w.ctypes.data_as(ctypes.c_void_p),
        out_rgb.ctypes.data_as(ctypes.c_void_p),
    )
    return out_p, out_w, out_rgb


def composite_ink_buffers_rgba(
    base_rgba: np.ndarray,
    pigment: np.ndarray,
    water: np.ndarray,
    rgb01: np.ndarray,
) -> np.ndarray:
    """Composite C++ ink stroke buffers onto an RGBA8 layer (used standalone or as fallback)."""
    # Effective optical ink alpha combines carbon pigment + slight wet-water sheen
    src_a = np.clip(np.maximum(pigment, water * 0.08), 0.0, 1.0)
    mask = src_a > 1e-4
    if not np.any(mask):
        return base_rgba

    out = base_rgba.astype(np.float32)
    dst_rgb = out[:, :, :3] / 255.0
    dst_a = out[:, :, 3] / 255.0

    src_a_e = src_a[:, :, None]
    dst_a_e = dst_a[:, :, None]
    out_a = src_a + dst_a * (1.0 - src_a)
    safe_a = np.maximum(out_a[:, :, None], 1e-5)

    # Porter-Duff Over in premultiplied space
    out_rgb = (rgb01 * src_a_e + dst_rgb * dst_a_e * (1.0 - src_a_e)) / safe_a
    res = np.empty_like(base_rgba)
    res[:, :, :3] = np.clip(out_rgb * 255.0, 0.0, 255.0).astype(np.uint8)
    res[:, :, 3] = np.clip(out_a * 255.0, 0.0, 255.0).astype(np.uint8)
    return res
