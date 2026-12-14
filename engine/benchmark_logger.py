"""Unified auto-logger for Hydrogen Brush benchmarks and painting sessions.

Dual-trigger design:
1. Benchmark scripts call ``record_benchmark_run`` / ``append_iteration_log`` when a run or suite completes.
2. Painting daemon ``checkpoint`` and ``finish`` hooks call ``record_session_archive`` so AI painting
   sessions automatically appear in ``benchmarks/leaderboard.json`` and ``plans/photo_reconstruction/ITERATION_LOG.md``.
"""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_LOCK = threading.Lock()
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LB_PATH = ROOT / "benchmarks" / "leaderboard.json"
DEFAULT_LOG_PATH = ROOT / "plans" / "photo_reconstruction" / "ITERATION_LOG.md"


def _compute_image_metrics(ref_rgb: np.ndarray, cur_rgb: np.ndarray) -> dict[str, float]:
    """Compute MAE, Edge MAE, and SSIM (if skimage is available) between two uint8 RGB images."""
    if ref_rgb.shape != cur_rgb.shape:
        return {}
    ref_f = ref_rgb.astype(np.float32)
    cur_f = cur_rgb.astype(np.float32)
    mae = float(np.mean(np.abs(ref_f - cur_f)))

    # Sobel / finite-diff gradient magnitude MAE for edge sharpness
    gx_r = np.abs(ref_f[:, 1:] - ref_f[:, :-1]).mean(axis=2)
    gy_r = np.abs(ref_f[1:, :] - ref_f[:-1, :]).mean(axis=2)
    gx_c = np.abs(cur_f[:, 1:] - cur_f[:, :-1]).mean(axis=2)
    gy_c = np.abs(cur_f[1:, :] - cur_f[:-1, :]).mean(axis=2)
    edge_mae = float(0.5 * (np.mean(np.abs(gx_r - gx_c)) + np.mean(np.abs(gy_r - gy_c))))

    ssim_val: float | None = None
    try:
        from skimage.metrics import structural_similarity as ssim
        ssim_val = float(ssim(ref_rgb, cur_rgb, channel_axis=2, data_range=255))
    except Exception:
        pass

    # High-frequency residual correlation (sigma=1.5 luma high-pass)
    ref_y = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    cur_y = cv2.cvtColor(cur_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hf_r = ref_y - cv2.GaussianBlur(ref_y, (0, 0), 1.5)
    hf_c = cur_y - cv2.GaussianBlur(cur_y, (0, 0), 1.5)
    denom = float(np.linalg.norm(hf_r) * np.linalg.norm(hf_c))
    hf_corr = float(np.sum(hf_r * hf_c) / denom) if denom > 1e-8 else 0.0

    out: dict[str, float] = {
        "mae": round(mae, 4),
        "edge_mae": round(edge_mae, 4),
        "hf_corr": round(hf_corr, 4),
    }
    if ssim_val is not None:
        out["ssim"] = round(ssim_val, 4)
    return out


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def upsert_leaderboard_entry(
    entry: dict[str, Any],
    lb_path: Path = DEFAULT_LB_PATH,
) -> dict[str, Any]:
    """Insert or update an entry in ``benchmarks/leaderboard.json``."""
    with _LOCK:
        if lb_path.exists():
            data = json.loads(lb_path.read_text(encoding="utf-8"))
        else:
            data = {"v": 1, "runs": []}
        runs: list[dict[str, Any]] = list(data.get("runs", []))
        item = dict(entry)
        if not item.get("id"):
            item["id"] = f"run_{len(runs) + 1}_{datetime.now().strftime('%H%M%S')}"
        item.setdefault("updated_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        replaced = False
        for i, existing in enumerate(runs):
            if existing.get("id") == item["id"]:
                runs[i] = item
                replaced = True
                break
        if not replaced:
            runs.insert(0, item)
        data["runs"] = runs
        lb_path.parent.mkdir(parents=True, exist_ok=True)
        lb_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return item


def append_iteration_log(
    *,
    title: str,
    stage: str = "M3.5",
    metrics: str = "",
    summary: str,
    next_step: str = "",
    log_path: Path = DEFAULT_LOG_PATH,
    dedup_key: str | None = None,
) -> str:
    """Append a structured iteration log section to ``ITERATION_LOG.md``."""
    if not title.strip() or not summary.strip():
        return ""
    with _LOCK:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        existing = log_path.read_text(encoding="utf-8") if log_path.exists() else "# 迭代日志\n"
        if dedup_key and dedup_key in existing:
            return existing
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        block = [f"\n## [{stage}] {title.strip()}（{ts}）"]
        if dedup_key:
            block.append(f"<!-- auto-log-id: {dedup_key} -->")
        if metrics.strip():
            block.append(f"- **关键指标**：{metrics.strip()}")
        block.append(f"- **变更与发现**：{summary.strip()}")
        if next_step.strip():
            block.append(f"- **下一步**：{next_step.strip()}")
        new_text = existing.rstrip() + "\n" + "\n".join(block) + "\n"
        log_path.write_text(new_text, encoding="utf-8")
        return new_text


def record_benchmark_run(
    *,
    run_id: str,
    name: str,
    track: str = "algorithm",
    commander: str = "Python",
    level: str = "L0",
    genre: str = "Portrait",
    primitives: int = 0,
    mae: float | None = None,
    glasses_mae: float | None = None,
    beard_mae: float | None = None,
    ssim: float | None = None,
    edge_mae: float | None = None,
    hf_corr: float | None = None,
    gzip_kb: float | None = None,
    dict_dep_kb: float = 0.0,
    gzip_bytes: int | None = None,
    independent_bytes: int | None = None,
    time_s: float | None = None,
    fit_s: float | None = None,
    replay_s: float | None = None,
    inference_s: float | None = None,
    e2e_s: float | None = None,
    token_cost: int | None = None,
    ref_hash: str | None = None,
    init_scene_hash: str | None = None,
    model_version: str | None = None,
    repeat_idx: int | None = None,
    image_path: str | None = None,
    compare_path: str | None = None,
    scene_path: str | None = None,
    notes: str = "",
    auto_log: bool = False,
    stage: str = "M3.5",
    next_step: str = "",
    lb_path: Path = DEFAULT_LB_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
) -> dict[str, Any]:
    """Record a benchmark run into leaderboard.json and optionally append to ITERATION_LOG.md."""
    entry = upsert_leaderboard_entry(
        {
            "id": run_id,
            "name": name,
            "track": track,
            "commander": commander,
            "level": level,
            "genre": genre,
            "primitives": primitives,
            "mae": mae,
            "glasses_mae": glasses_mae,
            "beard_mae": beard_mae,
            "ssim": ssim,
            "edge_mae": edge_mae,
            "hf_corr": hf_corr,
            "gzip_kb": gzip_kb,
            "dict_dep_kb": dict_dep_kb,
            "gzip_bytes": gzip_bytes,
            "independent_bytes": independent_bytes,
            "time_s": time_s,
            "fit_s": fit_s,
            "replay_s": replay_s,
            "inference_s": inference_s,
            "e2e_s": e2e_s,
            "token_cost": token_cost,
            "ref_hash": ref_hash,
            "init_scene_hash": init_scene_hash,
            "model_version": model_version,
            "repeat_idx": repeat_idx,
            "image_path": image_path,
            "compare_path": compare_path,
            "scene_path": scene_path,
            "notes": notes,
        },
        lb_path=lb_path,
    )
    if auto_log:
        parts = []
        if ssim is not None:
            parts.append(f"SSIM {ssim:.4f}")
        if mae is not None:
            parts.append(f"MAE {mae:.3f}")
        if edge_mae is not None:
            parts.append(f"Edge MAE {edge_mae:.3f}")
        if gzip_kb is not None:
            parts.append(f"Gzip {gzip_kb:.1f} KB (+dict {dict_dep_kb:.1f} KB)")
        if time_s is not None:
            parts.append(f"耗时 {time_s:.2f}s")
        append_iteration_log(
            title=f"自动归档：{name}（{genre}）",
            stage=stage,
            metrics=" · ".join(parts),
            summary=notes or f"{commander} 在 {genre} 上完成 {name}（{primitives} 图元）。",
            next_step=next_step,
            log_path=log_path,
            dedup_key=f"bench:{run_id}",
        )
    return entry


def record_session_archive(
    *,
    session_id: str,
    ai_name: str,
    title: str,
    event: str,
    stage: str,
    cur_rgb: np.ndarray,
    ref_rgb: np.ndarray | None,
    scene_ir: Any | None,
    image_path: str | None,
    scene_path: str | None,
    elapsed_s: float,
    note: str = "",
    lb_path: Path = DEFAULT_LB_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
) -> dict[str, Any] | None:
    """Auto-archive a painting session on ``checkpoint`` or ``finish``.

    Only records if the session has a reference image or scene nodes (so empty init tests don't clutter).
    """
    has_scene = bool(scene_ir is not None and getattr(scene_ir, "nodes", None))
    if ref_rgb is None and not has_scene:
        return None

    metrics = _compute_image_metrics(ref_rgb, cur_rgb) if ref_rgb is not None else {}
    cost = scene_ir.compute_cost_stats() if has_scene else {}

    gzip_bytes = int(cost["gzip_bytes"]) if cost.get("gzip_bytes") else None
    dep_bytes = int(cost.get("dictionary_dependency_bytes", 0))
    independent_bytes = (gzip_bytes + dep_bytes) if gzip_bytes is not None else None
    gzip_kb = round(gzip_bytes / 1024.0, 2) if gzip_bytes is not None else None
    dict_dep_kb = round(dep_bytes / 1024.0, 2)
    primitives = int(cost.get("total_primitives", 0))
    ref_hash = sha256_bytes(ref_rgb.tobytes()) if ref_rgb is not None else None

    # Preserve distinct process snapshots (initial, checkpoints, final) instead of overwriting
    base_id = f"session_{ai_name}_{session_id}"
    snap_id = f"{base_id}_{event}_{stage}"
    display_name = f"{title or session_id} [{event}:{stage}]"
    entry = upsert_leaderboard_entry(
        {
            "id": snap_id if event == "checkpoint" else base_id,
            "name": display_name,
            "track": "model",
            "commander": ai_name,
            "level": "Session",
            "genre": "Session",
            "primitives": primitives,
            "mae": metrics.get("mae"),
            "ssim": metrics.get("ssim"),
            "edge_mae": metrics.get("edge_mae"),
            "hf_corr": metrics.get("hf_corr"),
            "gzip_kb": gzip_kb,
            "dict_dep_kb": dict_dep_kb,
            "gzip_bytes": gzip_bytes,
            "independent_bytes": independent_bytes,
            "time_s": round(elapsed_s, 2),
            "e2e_s": round(elapsed_s, 2),
            "ref_hash": ref_hash,
            "image_path": image_path,
            "scene_path": scene_path,
            "notes": note or f"自动归档（{event} / {stage}）",
        },
        lb_path=lb_path,
    )

    if event == "finish":
        parts = []
        if metrics.get("ssim") is not None:
            parts.append(f"SSIM {metrics['ssim']:.4f}")
        if metrics.get("mae") is not None:
            parts.append(f"MAE {metrics['mae']:.3f}")
        if metrics.get("hf_corr") is not None:
            parts.append(f"HF相关 {metrics['hf_corr']:.3f}")
        if independent_bytes is not None:
            parts.append(f"独立总字节 {independent_bytes} B ({gzip_kb:.1f} KB)")
        parts.append(f"耗时 {elapsed_s:.1f}s")
        append_iteration_log(
            title=f"画室完成归档：{ai_name} / {title or session_id}",
            stage="Session",
            metrics=" · ".join(parts),
            summary=note or f"`{ai_name}` 完成绘画会话 `{session_id}`，产物已自动归档至榜单。",
            log_path=log_path,
            dedup_key=f"finish:{base_id}",
        )
    return entry
