"""Benchmark leaderboard & iteration log API for studio_web."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


class BenchmarkEntryReq(BaseModel):
    id: str | None = None
    name: str
    track: str = "model"
    commander: str = "4B"
    level: str = "L1"
    genre: str = "Portrait"
    primitives: int = 0
    mae: float | None = None
    glasses_mae: float | None = None
    beard_mae: float | None = None
    ssim: float | None = None
    edge_mae: float | None = None
    hf_corr: float | None = None
    gzip_kb: float | None = None
    dict_dep_kb: float = 0.0
    gzip_bytes: int | None = None
    independent_bytes: int | None = None
    time_s: float | None = None
    fit_s: float | None = None
    replay_s: float | None = None
    inference_s: float | None = None
    e2e_s: float | None = None
    token_cost: int | None = None
    ref_hash: str | None = None
    init_scene_hash: str | None = None
    model_version: str | None = None
    repeat_idx: int | None = None
    image_path: str | None = None
    compare_path: str | None = None
    scene_path: str | None = None
    notes: str = ""


class IterationLogAppendReq(BaseModel):
    title: str
    stage: str = "M3.5"
    metrics: str = ""
    summary: str
    next_step: str = ""


class IterationLogSaveReq(BaseModel):
    content: str


def install_benchmark(app: FastAPI, root: Path) -> None:
    lb_path = root / "benchmarks" / "leaderboard.json"
    log_path = root / "plans" / "photo_reconstruction" / "ITERATION_LOG.md"

    def _read_lb() -> dict[str, Any]:
        if not lb_path.exists():
            return {"v": 1, "runs": []}
        return json.loads(lb_path.read_text(encoding="utf-8"))

    def _write_lb(data: dict[str, Any]) -> None:
        lb_path.parent.mkdir(parents=True, exist_ok=True)
        lb_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @app.get("/api/benchmark/leaderboard")
    def get_leaderboard() -> dict[str, Any]:
        data = _read_lb()
        log_md = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        return {"ok": True, **data, "log_markdown": log_md}

    @app.post("/api/benchmark/entry")
    def upsert_entry(req: BenchmarkEntryReq) -> dict[str, Any]:
        data = _read_lb()
        runs = list(data.get("runs", []))
        item = req.model_dump()
        if not item.get("id"):
            item["id"] = f"run_{len(runs) + 1}_{datetime.now().strftime('%H%M%S')}"
        replaced = False
        for i, existing in enumerate(runs):
            if existing.get("id") == item["id"]:
                runs[i] = item
                replaced = True
                break
        if not replaced:
            runs.insert(0, item)
        data["runs"] = runs
        _write_lb(data)
        return {"ok": True, "entry": item, "total": len(runs)}

    @app.get("/api/benchmark/log")
    def get_log() -> dict[str, Any]:
        content = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        return {"ok": True, "content": content, "path": str(log_path)}

    @app.post("/api/benchmark/log/append")
    def append_log(req: IterationLogAppendReq) -> dict[str, Any]:
        if not req.title.strip() or not req.summary.strip():
            raise HTTPException(status_code=400, detail="title and summary are required")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        existing = log_path.read_text(encoding="utf-8") if log_path.exists() else "# 迭代日志\n"
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        block = [f"\n## [{req.stage}] {req.title.strip()}（{ts}）"]
        if req.metrics.strip():
            block.append(f"- **关键指标**：{req.metrics.strip()}")
        block.append(f"- **迭代记录**：{req.summary.strip()}")
        if req.next_step.strip():
            block.append(f"- **下一步**：{req.next_step.strip()}")
        updated = existing.rstrip() + "\n" + "\n".join(block) + "\n"
        log_path.write_text(updated, encoding="utf-8")
        return {"ok": True, "content": updated}

    @app.post("/api/benchmark/log/save")
    def save_log(req: IterationLogSaveReq) -> dict[str, Any]:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(req.content, encoding="utf-8")
        return {"ok": True, "bytes": len(req.content.encode("utf-8"))}
