"""Background completion & anti-laziness checks for Chinese ink & painterly works.

Distinguishes intentional whitespace / xieyi simplicity from missing subjects,
flat monotone fills, or unfinished draft regions. Never imposes fixed stroke
counts or forced detail density on freehand/minimalist works.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _luminance01(rgb: np.ndarray) -> np.ndarray:
    f = rgb.astype(np.float32) / 255.0
    return 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]


def _edge_energy(lum: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy) / 4.0


def detect_completion_anomalies(
    canvas_rgb: np.ndarray,
    ref_rgb: np.ndarray | None = None,
    bg_color: tuple[int, int, int] = (244, 238, 224),
    grid: int = 4,
) -> dict[str, Any]:
    """Detect missing subjects, flat fills, or draft-only regions without penalizing whitespace."""
    h, w = canvas_rgb.shape[:2]
    can_lum = _luminance01(canvas_rgb)
    can_edge = _edge_energy(can_lum)
    bg_lum = (0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2]) / 255.0

    anomalies: list[dict[str, Any]] = []

    if ref_rgb is not None:
        if ref_rgb.shape[:2] != (h, w):
            ref_resized = cv2.resize(ref_rgb, (w, h), interpolation=cv2.INTER_AREA)
        else:
            ref_resized = ref_rgb
        ref_lum = _luminance01(ref_resized)
        ref_edge = _edge_energy(ref_lum)
        # Estimate reference background luminance from border median
        border = np.concatenate([ref_lum[0, :], ref_lum[-1, :], ref_lum[:, 0], ref_lum[:, -1]])
        ref_bg_lum = float(np.median(border))

        for r in range(grid):
            y0 = int(r * h / grid)
            y1 = int((r + 1) * h / grid)
            for c in range(grid):
                x0 = int(c * w / grid)
                x1 = int((c + 1) * w / grid)
                r_tile = ref_lum[y0:y1, x0:x1]
                c_tile = can_lum[y0:y1, x0:x1]
                r_ed = ref_edge[y0:y1, x0:x1]
                c_ed = can_edge[y0:y1, x0:x1]

                ref_ink = float(np.mean(np.abs(r_tile - ref_bg_lum)))
                ref_det = float(np.mean(r_ed))
                ref_std = float(np.std(r_tile))

                # Intentional whitespace in reference -> never flag
                if ref_ink < 0.04 and ref_det < 0.03:
                    continue

                can_ink = float(np.mean(np.abs(c_tile - bg_lum)))
                can_det = float(np.mean(c_ed))
                can_std = float(np.std(c_tile))

                reason = None
                if ref_ink > 0.08 and can_ink < 0.22 * ref_ink:
                    reason = "missing_subject"
                elif ref_std > 0.08 and ref_det > 0.05 and can_std < 0.25 * ref_std and can_det < 0.28 * ref_det:
                    reason = "flat_fill_or_draft"

                if reason is not None:
                    anomalies.append({
                        "tile": [r, c],
                        "bbox": [round(x0 / w, 3), round(y0 / h, 3), round(x1 / w, 3), round(y1 / h, 3)],
                        "reason": reason,
                        "ref_ink": round(ref_ink, 3),
                        "canvas_ink": round(can_ink, 3),
                    })
        return {"ok": len(anomalies) == 0, "mode": "reference", "anomalies": anomalies}

    # Freehand mode (no reference): protect whitespace & xieyi, catch only near-blank or flat-bucket fills
    ink_diff = np.abs(can_lum - bg_lum)
    painted_mask = ink_diff > 0.04
    painted_ratio = float(np.mean(painted_mask))
    if painted_ratio < 0.004:
        anomalies.append({
            "tile": [0, 0],
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "reason": "near_blank",
            "painted_ratio": round(painted_ratio, 4),
        })
    elif painted_ratio > 0.18:
        painted_vals = can_lum[painted_mask]
        tonal_std = float(np.std(painted_vals))
        edge_mean = float(np.mean(can_edge[painted_mask]))
        if tonal_std < 0.022 and edge_mean < 0.015:
            anomalies.append({
                "tile": [0, 0],
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "reason": "flat_monotone_fill",
                "tonal_std": round(tonal_std, 4),
            })

    return {"ok": len(anomalies) == 0, "mode": "freehand", "anomalies": anomalies}
