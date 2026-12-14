from __future__ import annotations

import io
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from engine import agent_log, session_trace


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def test_stdin_tee_captures_and_truncates_without_altering_stream(monkeypatch) -> None:
    payload = "abc" * 100
    fake_in = io.StringIO(payload)
    monkeypatch.setattr(sys, "stdin", fake_in)

    with agent_log.capture_with_stdin() as (out, err, sin):
        # Simulate small limit on tee while preserving full read for caller
        sin.max_bytes = 10
        read_back = sys.stdin.read()
        print("ok")

    assert read_back == payload
    assert sin.truncated is True
    assert len(sin.text().encode("utf-8")) == 10
    assert out.text().strip() == "ok"


def test_record_session_trace_writes_three_files_and_filters_codex_window(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    sessions_root = ws / "sessions"
    work_dir = sessions_root / "codex" / "demo_work"
    work_dir.mkdir(parents=True)

    # Mock ~/.codex with state_5.sqlite + rollout-*.jsonl
    codex_home = tmp_path / ".codex"
    rollout_dir = codex_home / "sessions" / "2026" / "12" / "14"
    rollout_dir.mkdir(parents=True)
    rollout = rollout_dir / "rollout-demo.jsonl"

    now = time.time()
    events = [
        # Old event from previous painting (outside 5m pre-window) -> should be excluded
        {
            "timestamp": _iso(now - 900),
            "type": "response_item",
            "payload": {"type": "message", "role": "assistant", "phase": "final_answer", "content": [{"type": "output_text", "text": "old painting"}]},
        },
        # Developer prompt inside window -> should be excluded
        {
            "timestamp": _iso(now - 60),
            "type": "response_item",
            "payload": {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "system prompt"}]},
        },
        # User prompt inside window -> should be included
        {
            "timestamp": _iso(now - 30),
            "type": "response_item",
            "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "画乔布斯肖像"}]},
        },
        # Reasoning inside window -> summary included, encrypted_content stripped
        {
            "timestamp": _iso(now - 20),
            "type": "response_item",
            "payload": {"type": "reasoning", "summary": [{"type": "summary_text", "text": "先铺大色块再刻画五官"}], "encrypted_content": "SECRET_BLOB"},
        },
        # Assistant commentary inside window -> included
        {
            "timestamp": _iso(now - 10),
            "type": "response_item",
            "payload": {"type": "message", "role": "assistant", "phase": "commentary", "content": [{"type": "output_text", "text": "正在起稿"}]},
        },
    ]
    rollout.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n", encoding="utf-8")

    db = codex_home / "state_5.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE threads (rollout_path TEXT, archived INTEGER, cwd TEXT, updated_at INTEGER)")
        conn.execute("INSERT INTO threads VALUES (?, 0, ?, ?)", (str(rollout), str(ws.resolve()), int(now)))
        conn.commit()

    # Non-existent work dir should be a safe no-op
    session_trace.record_session_trace(
        sessions_root=sessions_root,
        workspace_root=ws,
        ai="codex",
        name="missing_work",
        cmd="stroke",
        argv=["--ai", "codex", "-s", "missing_work", "stroke"],
        ok=True,
        stdout_text="{}",
        stderr_text="",
        codex_home=codex_home,
    )
    assert not (sessions_root / "codex" / "missing_work").exists()

    # Existing work dir should receive all 3 files
    stroke_json = json.dumps({"points": [[10, 20], [30, 40]], "width": 8})
    session_trace.record_session_trace(
        sessions_root=sessions_root,
        workspace_root=ws,
        ai="codex",
        name="demo_work",
        cmd="stroke",
        argv=["--ai", "codex", "-s", "demo_work", "stroke", "-f", "-"],
        ok=True,
        stdout_text='{"ok": true, "frames": 1}',
        stderr_text="",
        stdin_text=stroke_json,
        elapsed=0.42,
        codex_home=codex_home,
    )

    tc_path = work_dir / "tool_calls.jsonl"
    cd_path = work_dir / "codex_dialog.jsonl"
    md_path = work_dir / "gpt_process.md"

    assert tc_path.is_file()
    assert cd_path.is_file()
    assert md_path.is_file()

    tc_entries = [json.loads(ln) for ln in tc_path.read_text(encoding="utf-8").splitlines()]
    assert len(tc_entries) == 1
    assert tc_entries[0]["cmd"] == "stroke"
    assert tc_entries[0]["stdin"] == stroke_json
    assert tc_entries[0]["elapsed_s"] == 0.42

    cd_entries = [json.loads(ln) for ln in cd_path.read_text(encoding="utf-8").splitlines()]
    texts = json.dumps(cd_entries, ensure_ascii=False)
    assert "画乔布斯肖像" in texts
    assert "先铺大色块再刻画五官" in texts
    assert "正在起稿" in texts
    assert "old painting" not in texts
    assert "system prompt" not in texts
    assert "SECRET_BLOB" not in texts

    md_text = md_path.read_text(encoding="utf-8")
    assert "GPT 调用与绘画过程：codex / demo_work" in md_text
    assert "工具调用 `stroke`" in md_text
    assert "画乔布斯肖像" in md_text
