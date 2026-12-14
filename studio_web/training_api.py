"""Training monitor API: on-demand win log sync + TensorBoard event parser."""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:  # pragma: no cover
    EventAccumulator = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
WIN_TB_DIR = ROOT / "training" / "experiments" / "win_tb"
LOCAL_TB_DIR = ROOT / "training" / "experiments" / "tb"
REMOTE_TB_DIR = os.environ.get("HYDROGEN_REMOTE_TB_DIR", "")
WIN_HOSTS = tuple(
    h.strip()
    for h in os.environ.get("HYDROGEN_TRAINING_HOSTS", "").split(",")
    if h.strip()
)

_sync_lock = threading.Lock()
_sync_state: dict[str, Any] = {
    "syncing": False,
    "host": None,
    "last_sync_at": 0.0,
    "last_error": "",
    "win_running": False,
    "win_cmd": "",
    "total_epochs": 40,
}

_ea_cache_lock = threading.Lock()
_ea_cache: dict[str, tuple[int, dict[str, Any]]] = {}


def _pick_win_host() -> str | None:
    cached = _sync_state.get("host")
    candidates = ([cached] if cached else []) + [h for h in WIN_HOSTS if h != cached]
    for host in candidates:
        try:
            r = subprocess.run(
                ["ssh", "-o", "ConnectTimeout=3", "-o", "BatchMode=yes", host, "echo ok"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if r.returncode == 0:
                return host
        except (subprocess.SubprocessError, OSError):
            continue
    return None


def _do_sync() -> None:
    try:
        host = _pick_win_host()
        if not host:
            with _sync_lock:
                _sync_state["last_error"] = "无法连接 win 节点"
                _sync_state["win_running"] = False
            return

        WIN_TB_DIR.mkdir(parents=True, exist_ok=True)
        r_scp = subprocess.run(
            ["scp", "-q", "-r", "-o", "ConnectTimeout=4", f"{host}:{REMOTE_TB_DIR}/.", str(WIN_TB_DIR)],
            capture_output=True,
            text=True,
            timeout=20,
        )

        win_running = False
        win_cmd = ""
        total_epochs = _sync_state.get("total_epochs", 40)
        ps_cmd = (
            "C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -Command "
            "\"Get-CimInstance Win32_Process -Filter \\\"name like 'python%'\\\" | "
            "Select-Object -ExpandProperty CommandLine\""
        )
        try:
            r_ps = subprocess.run(
                ["ssh", "-o", "ConnectTimeout=4", "-o", "BatchMode=yes", host, ps_cmd],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if r_ps.returncode == 0:
                for line in r_ps.stdout.splitlines():
                    if "multi_stroke_net" in line or "training.model" in line:
                        win_running = True
                        win_cmd = line.strip()
                        m = re.search(r"--epochs\s+(\d+)", win_cmd)
                        if m:
                            total_epochs = int(m.group(1))
                        break
        except (subprocess.SubprocessError, OSError):
            pass

        with _sync_lock:
            _sync_state["host"] = host
            _sync_state["last_sync_at"] = time.time()
            _sync_state["last_error"] = "" if r_scp.returncode == 0 else (r_scp.stderr.strip() or "日志同步失败")
            _sync_state["win_running"] = win_running
            _sync_state["win_cmd"] = win_cmd
            _sync_state["total_epochs"] = total_epochs
    finally:
        with _sync_lock:
            _sync_state["syncing"] = False


def trigger_sync(force: bool = False, min_interval: float = 12.0) -> dict[str, Any]:
    with _sync_lock:
        now = time.time()
        should_run = (not _sync_state["syncing"]) and (force or (now - _sync_state["last_sync_at"] >= min_interval))
        if should_run:
            _sync_state["syncing"] = True
            t = threading.Thread(target=_do_sync, daemon=True)
            t.start()
        return dict(_sync_state)


def _discover_runs() -> dict[str, Path]:
    runs: dict[str, Path] = {}
    for base in (WIN_TB_DIR, LOCAL_TB_DIR):
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            if child.is_dir() and any(child.glob("events.out.tfevents.*")):
                runs[child.name] = child
    return runs


def _run_mtime_ns(run_dir: Path) -> int:
    mtimes = [p.stat().st_mtime_ns for p in run_dir.glob("events.out.tfevents.*") if p.is_file()]
    return max(mtimes, default=0)


def _load_run_data(run_name: str, run_dir: Path) -> dict[str, Any]:
    if EventAccumulator is None:
        return {"scalars": {}, "images": {}, "image_steps": [], "summary": {}}

    mtime = _run_mtime_ns(run_dir)
    with _ea_cache_lock:
        cached = _ea_cache.get(run_name)
        if cached and cached[0] == mtime:
            return cached[1]

    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0, "images": 200})
    ea.Reload()
    tags = ea.Tags()

    scalars: dict[str, list[dict[str, float]]] = {}
    for tag in tags.get("scalars", []):
        events = ea.Scalars(tag)
        scalars[tag] = [
            {"step": int(e.step), "value": float(e.value), "wall_time": float(e.wall_time)}
            for e in events
        ]

    images_by_step: dict[int, bytes] = {}
    image_tags = tags.get("images", [])
    primary_img_tag = "val/preview_before_gt_pred" if "val/preview_before_gt_pred" in image_tags else (image_tags[0] if image_tags else "")
    if primary_img_tag:
        for ev in ea.Images(primary_img_tag):
            images_by_step[int(ev.step)] = ev.encoded_image_string

    val_series = scalars.get("loss/val", [])
    train_series = scalars.get("loss/train", [])
    ref_series = val_series if val_series else train_series
    latest_epoch = int(ref_series[-1]["step"]) if ref_series else 0
    best_pt = min(ref_series, key=lambda x: x["value"]) if ref_series else None

    ep_events = scalars.get("train/epoch_s", [])
    ep_times = [p["value"] for p in ep_events]
    avg_epoch_s = sum(ep_times) / len(ep_times) if ep_times else 0.0
    # Use recent epochs (skipping epoch 1 warmup when >= 2 epochs exist) for accurate ETA.
    tail_times = ep_times[1:][-3:] if len(ep_times) >= 2 else ep_times
    recent_epoch_s = sum(tail_times) / len(tail_times) if tail_times else 0.0
    start_ts = (ep_events[0]["wall_time"] - ep_events[0]["value"]) if ep_events else 0.0
    last_ep_ts = ep_events[-1]["wall_time"] if ep_events else 0.0
    mem_series = scalars.get("system/peak_memory_mb", [])
    peak_mem = mem_series[-1]["value"] if mem_series else 0.0
    lr_series = scalars.get("train/lr", [])
    latest_lr = lr_series[-1]["value"] if lr_series else 0.0

    payload = {
        "scalars": scalars,
        "images": images_by_step,
        "image_steps": sorted(images_by_step.keys()),
        "summary": {
            "latest_epoch": latest_epoch,
            "latest_train_loss": train_series[-1]["value"] if train_series else None,
            "latest_val_loss": val_series[-1]["value"] if val_series else None,
            "best_loss": best_pt["value"] if best_pt else None,
            "best_epoch": int(best_pt["step"]) if best_pt else None,
            "avg_epoch_s": round(avg_epoch_s, 2),
            "recent_epoch_s": round(recent_epoch_s, 2),
            "start_ts": start_ts,
            "last_ep_ts": last_ep_ts,
            "total_logged_s": round(sum(ep_times), 1),
            "peak_memory_mb": round(peak_mem, 1),
            "latest_lr": latest_lr,
            "mtime": mtime / 1e9 if mtime else 0.0,
        },
    }
    with _ea_cache_lock:
        _ea_cache[run_name] = (mtime, payload)
    return payload


def install_training(app: FastAPI) -> None:
    @app.get("/api/training/runs")
    def training_runs(sync: int = 1, force: int = 0):
        sync_info = trigger_sync(force=bool(force)) if sync else dict(_sync_state)
        runs_map = _discover_runs()
        items = []
        for name, rdir in runs_map.items():
            data = _load_run_data(name, rdir)
            items.append({
                "name": name,
                "source": "win" if rdir.parent == WIN_TB_DIR else "local",
                **data["summary"],
                "image_count": len(data["image_steps"]),
            })
        items.sort(key=lambda x: x.get("mtime", 0.0), reverse=True)
        return {"runs": items, "sync": sync_info}

    @app.get("/api/training/run/{run_name}")
    def training_run_detail(run_name: str, sync: int = 1, force: int = 0):
        sync_info = trigger_sync(force=bool(force)) if sync else dict(_sync_state)
        runs_map = _discover_runs()
        rdir = runs_map.get(run_name)
        if rdir is None:
            raise HTTPException(404, detail=f"未找到训练记录: {run_name}")
        data = _load_run_data(run_name, rdir)
        total_epochs = sync_info.get("total_epochs", 40) or 40
        latest_ep = data["summary"].get("latest_epoch", 0)
        recent_s = data["summary"].get("recent_epoch_s") or data["summary"].get("avg_epoch_s", 0.0)
        start_ts = data["summary"].get("start_ts", 0.0)
        last_ep_ts = data["summary"].get("last_ep_ts", 0.0)
        now = time.time()
        if sync_info.get("win_running") and start_ts > 0:
            elapsed_s = max(0.0, now - start_ts)
            in_flight_s = max(0.0, now - last_ep_ts) if last_ep_ts > 0 else 0.0
            remaining_eps = max(0, total_epochs - latest_ep)
            eta_s = max(0.0, remaining_eps * recent_s - min(in_flight_s, recent_s * 0.9)) if recent_s > 0 and remaining_eps > 0 else 0.0
            expected_total_s = elapsed_s + eta_s
            eta_finish_ts = (now + eta_s) if eta_s > 0 else 0.0
        else:
            elapsed_s = data["summary"].get("total_logged_s", 0.0)
            eta_s = 0.0
            expected_total_s = elapsed_s
            eta_finish_ts = 0.0
        return {
            "name": run_name,
            "summary": {
                **data["summary"],
                "total_epochs": total_epochs,
                "elapsed_s": round(elapsed_s, 1),
                "eta_s": round(eta_s, 1),
                "expected_total_s": round(expected_total_s, 1),
                "eta_finish_ts": eta_finish_ts,
            },
            "scalars": data["scalars"],
            "image_steps": data["image_steps"],
            "sync": sync_info,
        }

    @app.get("/api/training/image")
    def training_image(run: str, step: int):
        runs_map = _discover_runs()
        rdir = runs_map.get(run)
        if rdir is None:
            raise HTTPException(404)
        data = _load_run_data(run, rdir)
        img_bytes = data["images"].get(step)
        if img_bytes is None:
            fallback = rdir / "latest_preview.png"
            if fallback.is_file():
                img_bytes = fallback.read_bytes()
            else:
                raise HTTPException(404)
        return Response(img_bytes, media_type="image/png", headers={"Cache-Control": "private, max-age=60"})
