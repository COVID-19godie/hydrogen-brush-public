"""Tests for engine.benchmark_logger dual-trigger auto-logging."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from engine.benchmark_logger import (
    append_iteration_log,
    record_benchmark_run,
    record_session_archive,
)
from engine.scene_ir import SceneIR


def test_record_benchmark_run_and_dedup_log(tmp_path: Path) -> None:
    lb = tmp_path / "leaderboard.json"
    log = tmp_path / "ITERATION_LOG.md"

    entry = record_benchmark_run(
        run_id="test_run_1",
        name="K_test",
        track="algorithm",
        commander="Python",
        genre="Portrait",
        primitives=5000,
        mae=3.21,
        ssim=0.9123,
        edge_mae=4.5,
        gzip_kb=166.4,
        dict_dep_kb=0.0,
        time_s=12.3,
        notes="test benchmark run",
        auto_log=True,
        stage="M3.5",
        lb_path=lb,
        log_path=log,
    )
    assert entry["id"] == "test_run_1"
    data = json.loads(lb.read_text(encoding="utf-8"))
    assert len(data["runs"]) == 1
    assert data["runs"][0]["ssim"] == 0.9123

    # Calling again with same dedup_key should not duplicate log block
    append_iteration_log(
        title="Duplicate",
        stage="M3.5",
        summary="should be skipped",
        log_path=log,
        dedup_key="bench:test_run_1",
    )
    md = log.read_text(encoding="utf-8")
    assert md.count("auto-log-id: bench:test_run_1") == 1


def test_record_session_archive_checkpoint_and_finish(tmp_path: Path) -> None:
    lb = tmp_path / "leaderboard.json"
    log = tmp_path / "ITERATION_LOG.md"

    ref = np.full((32, 32, 3), 120, dtype=np.uint8)
    cur = np.full((32, 32, 3), 122, dtype=np.uint8)
    scene = SceneIR(32, 32)

    # checkpoint updates leaderboard without spamming ITERATION_LOG.md
    ckpt = record_session_archive(
        session_id="s1",
        ai_name="claude",
        title="portrait_study",
        event="checkpoint",
        stage="detail",
        cur_rgb=cur,
        ref_rgb=ref,
        scene_ir=scene,
        image_path="/tmp/ckpt.png",
        scene_path=None,
        elapsed_s=5.2,
        lb_path=lb,
        log_path=log,
    )
    assert ckpt is not None
    assert ckpt["mae"] == 2.0
    assert not log.exists()

    # finish updates same leaderboard row and appends to ITERATION_LOG.md
    fin = record_session_archive(
        session_id="s1",
        ai_name="claude",
        title="portrait_study",
        event="finish",
        stage="final",
        cur_rgb=cur,
        ref_rgb=ref,
        scene_ir=scene,
        image_path="/tmp/final.png",
        scene_path=None,
        elapsed_s=10.5,
        lb_path=lb,
        log_path=log,
    )
    assert fin is not None
    assert fin["hf_corr"] is not None
    assert fin["ref_hash"] is not None
    data = json.loads(lb.read_text(encoding="utf-8"))
    # checkpoint and finish are preserved as distinct process snapshots
    assert len(data["runs"]) == 2
    assert any("[finish:final]" in r["name"] for r in data["runs"])
    assert any("[checkpoint:detail]" in r["name"] for r in data["runs"])
    assert "画室完成归档：claude / portrait_study" in log.read_text(encoding="utf-8")
