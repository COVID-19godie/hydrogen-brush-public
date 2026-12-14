"""Per-work session tracing into ``sessions/<ai>/<work>/``.

Writes three self-contained files inside each artwork's session directory:
- ``tool_calls.jsonl``: full CLI tool invocations (full args, stdin/file payload up to 2 MB, stdout/stderr, elapsed time).
- ``codex_dialog.jsonl``: read-only local snapshot of the matching Codex rollout dialog & reasoning events
  within the artwork's active time window (from 5 minutes before first call to latest call).
- ``gpt_process.md``: human-readable chronological timeline merging tool calls and Codex dialog/reasoning.

All operations are best-effort and never raise into the caller.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_PAYLOAD_BYTES = 2 * 1024 * 1024  # 2 MB cap per stdin/file payload
PRE_WINDOW_SEC = 300.0  # 5 minutes before first recorded call
POST_WINDOW_SEC = 60.0  # 1 minute after latest recorded call

_CODEX_NAMES = {"codex", "gpt", "chatgpt", "openai"}


def _is_codex_ai(ai: str) -> bool:
    low = (ai or "").strip().lower()
    return any(tok in low for tok in _CODEX_NAMES)


def resolve_session_dir(sessions_root: Path, ai: str, name: str) -> Path | None:
    """Return existing session directory for (ai, name), or None if not found."""
    if not name or name == "unnamed":
        return None
    direct = sessions_root / ai / name
    if direct.is_dir():
        return direct
    if sessions_root.is_dir():
        ai_low = ai.lower()
        for child in sessions_root.iterdir():
            if child.is_dir() and child.name.lower() == ai_low:
                cand = child / name
                if cand.is_dir():
                    return cand
    return None


def _truncate_bytes(text: str, limit: int = MAX_PAYLOAD_BYTES) -> tuple[str, bool]:
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= limit:
        return text, False
    sliced = raw[:limit].decode("utf-8", errors="ignore")
    return sliced, True


def _extract_file_payload(argv: list[str]) -> tuple[str | None, bool]:
    """If argv specifies ``-f <path>`` or ``--file <path>`` (not '-'), read up to 2 MB."""
    path_str: str | None = None
    for i, arg in enumerate(argv):
        if arg in ("-f", "--file") and i + 1 < len(argv):
            path_str = argv[i + 1]
            break
        if arg.startswith("--file="):
            path_str = arg.split("=", 1)[1]
            break
    if not path_str or path_str == "-":
        return None, False
    p = Path(path_str)
    if not p.is_file():
        return None, False
    try:
        size = p.stat().st_size
        with p.open("r", encoding="utf-8", errors="replace") as f:
            content = f.read(MAX_PAYLOAD_BYTES + 1)
        text, trunc = _truncate_bytes(content)
        return text, trunc or (size > MAX_PAYLOAD_BYTES)
    except Exception:
        return None, False


def _parse_iso_ts(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        s = ts.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s).timestamp()
    except Exception:
        return None


def _fmt_local(epoch: float | None, fallback: str = "") -> str:
    if epoch is None:
        return fallback
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(epoch))


def _find_codex_rollout(workspace_root: Path, codex_home: Path | None = None) -> Path | None:
    """Locate the latest active Codex rollout jsonl for workspace_root (read-only)."""
    home = codex_home or (Path.home() / ".codex")
    db_path = home / "state_5.sqlite"
    sessions_base = home / "sessions"
    if not db_path.is_file() or not sessions_base.is_dir():
        return None
    root_str = str(workspace_root.resolve())
    try:
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.3)) as conn:
            row = conn.execute(
                "SELECT rollout_path FROM threads WHERE archived=0 AND (cwd=? OR cwd LIKE ?) "
                "ORDER BY updated_at DESC LIMIT 1",
                (root_str, root_str + "/%"),
            ).fetchone()
    except Exception:
        return None
    if not row or not row[0]:
        return None
    rollout = Path(row[0])
    try:
        if rollout.is_file() and rollout.resolve().is_relative_to(sessions_base.resolve()):
            return rollout
    except Exception:
        return None
    return None


def _compact_codex_event(ev: dict[str, Any]) -> dict[str, Any] | None:
    """Keep dialog, reasoning summary, and tool call events; drop developer prompts & encrypted blobs."""
    etype = ev.get("type")
    ts = ev.get("timestamp")
    pl = ev.get("payload") or {}
    if not isinstance(pl, dict):
        return None

    if etype == "response_item":
        ptype = pl.get("type")
        role = pl.get("role")
        if ptype == "message":
            if role not in ("user", "assistant"):
                return None
            texts = []
            for item in pl.get("content") or []:
                if isinstance(item, dict):
                    t = item.get("text")
                    if isinstance(t, str) and t.strip():
                        texts.append(t)
            if not texts:
                return None
            return {
                "timestamp": ts,
                "kind": "message",
                "role": role,
                "phase": pl.get("phase"),
                "text": "\n".join(texts),
            }
        if ptype == "reasoning":
            summaries = []
            for s in pl.get("summary") or []:
                if isinstance(s, dict) and isinstance(s.get("text"), str) and s["text"].strip():
                    summaries.append(s["text"].strip())
            if not summaries:
                return None
            return {
                "timestamp": ts,
                "kind": "reasoning",
                "summary": "\n".join(summaries),
            }
        if ptype in ("function_call", "custom_tool_call"):
            return {
                "timestamp": ts,
                "kind": "tool_call",
                "name": pl.get("name"),
                "call_id": pl.get("call_id"),
                "input": pl.get("arguments") if ptype == "function_call" else pl.get("input"),
            }
        if ptype in ("function_call_output", "custom_tool_call_output"):
            out_val = pl.get("output")
            if isinstance(out_val, str) and len(out_val) > 4000:
                out_val = out_val[:4000] + "…"
            return {
                "timestamp": ts,
                "kind": "tool_output",
                "call_id": pl.get("call_id"),
                "output": out_val,
            }
        return None

    if etype == "event_msg":
        mtype = pl.get("type")
        if mtype in ("task_started", "task_complete", "turn_aborted"):
            out: dict[str, Any] = {"timestamp": ts, "kind": "event", "event": mtype}
            if mtype == "task_complete" and pl.get("last_agent_message"):
                out["last_agent_message"] = pl.get("last_agent_message")
            return out
        if mtype in ("agent_reasoning", "agent_message", "user_message"):
            txt = pl.get("text") or pl.get("message") or ""
            if isinstance(txt, str) and txt.strip():
                return {"timestamp": ts, "kind": mtype, "text": txt.strip()}
    return None


def sync_codex_dialog(
    session_dir: Path,
    workspace_root: Path,
    start_ts: float,
    end_ts: float,
    codex_home: Path | None = None,
) -> list[dict[str, Any]]:
    """Extract Codex dialog/reasoning events within [start_ts - 5m, end_ts + 1m] into codex_dialog.jsonl."""
    rollout = _find_codex_rollout(workspace_root, codex_home=codex_home)
    if rollout is None:
        return []

    win_start = start_ts - PRE_WINDOW_SEC
    win_end = end_ts + POST_WINDOW_SEC
    extracted: list[dict[str, Any]] = []
    try:
        with rollout.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                ev_ts = _parse_iso_ts(ev.get("timestamp"))
                if ev_ts is not None and (ev_ts < win_start or ev_ts > win_end):
                    continue
                compact = _compact_codex_event(ev)
                if compact is not None:
                    compact["ts"] = ev_ts
                    extracted.append(compact)
    except Exception:
        return []

    if extracted:
        dialog_path = session_dir / "codex_dialog.jsonl"
        with dialog_path.open("w", encoding="utf-8") as f:
            for item in extracted:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return extracted


def _load_tool_calls(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    items: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            items.append(json.loads(ln))
        except Exception:
            continue
    return items


def _render_process_md(
    ai: str,
    name: str,
    tool_calls: list[dict[str, Any]],
    dialog_events: list[dict[str, Any]],
) -> str:
    timeline: list[tuple[float, int, str]] = []

    for tc in tool_calls:
        ts = float(tc.get("ts") or 0.0)
        t_str = tc.get("time") or _fmt_local(ts)
        status = "成功" if tc.get("ok") else "**失败**"
        cmd = tc.get("cmd") or "?"
        args_str = " ".join(tc.get("argv") or [])
        elapsed = tc.get("elapsed_s", 0.0)
        parts = [f"### [{t_str}] 工具调用 `{cmd}`（{status}，{elapsed}s）", f"- 命令：`brush_cli.py {args_str}`"]
        if tc.get("stdin"):
            preview = tc["stdin"][:600] + ("…" if len(tc["stdin"]) > 600 or tc.get("stdin_truncated") else "")
            parts.append(f"- stdin 输入：\n```json\n{preview}\n```")
        elif tc.get("file_payload"):
            preview = tc["file_payload"][:600] + (
                "…" if len(tc["file_payload"]) > 600 or tc.get("file_payload_truncated") else ""
            )
            parts.append(f"- 文件输入：\n```json\n{preview}\n```")
        out_txt = (tc.get("stdout") or "").strip()
        err_txt = (tc.get("stderr") or "").strip()
        if out_txt:
            parts.append(f"- 输出：`{out_txt[:400]}{'…' if len(out_txt) > 400 else ''}`")
        if err_txt:
            parts.append(f"- 错误：`{err_txt[:400]}{'…' if len(err_txt) > 400 else ''}`")
        timeline.append((ts, 1, "\n".join(parts)))

    for ev in dialog_events:
        ts = float(ev.get("ts") or 0.0)
        t_str = _fmt_local(ts, ev.get("timestamp") or "")
        kind = ev.get("kind")
        if kind == "message":
            role_label = "用户" if ev.get("role") == "user" else f"GPT ({ev.get('phase') or 'reply'})"
            body = (ev.get("text") or "").strip()
            timeline.append((ts, 0, f"### [{t_str}] {role_label}\n\n{body}"))
        elif kind == "reasoning":
            timeline.append((ts, 0, f"### [{t_str}] GPT 思考摘要\n\n> {ev.get('summary', '').strip()}"))
        elif kind == "event":
            timeline.append((ts, 0, f"- [{t_str}] 会话事件：`{ev.get('event')}`"))

    timeline.sort(key=lambda x: (x[0], x[1]))
    header = [
        f"# GPT 调用与绘画过程：{ai} / {name}",
        "",
        f"- 更新时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 工具调用：{len(tool_calls)} 次（详单见 `tool_calls.jsonl`）",
        f"- Codex 对话与思考事件：{len(dialog_events)} 条（详单见 `codex_dialog.jsonl`）",
        "",
        "---",
        "",
    ]
    return "\n".join(header + [block for _, _, block in timeline]) + "\n"


def record_session_trace(
    *,
    sessions_root: Path,
    workspace_root: Path,
    ai: str,
    name: str,
    cmd: str,
    argv: list[str],
    ok: bool,
    stdout_text: str,
    stderr_text: str,
    stdin_text: str = "",
    stdin_truncated: bool = False,
    elapsed: float = 0.0,
    codex_home: Path | None = None,
) -> None:
    """Append full tool call to ``tool_calls.jsonl``, sync Codex dialog, and refresh ``gpt_process.md``."""
    try:
        session_dir = resolve_session_dir(sessions_root, ai, name)
        if session_dir is None:
            return

        now_epoch = time.time()
        now_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now_epoch))

        stdin_clean, trunc_in = _truncate_bytes(stdin_text) if stdin_text else ("", False)
        file_payload, file_trunc = (None, False) if stdin_clean else _extract_file_payload(argv)
        out_clean, out_trunc = _truncate_bytes(stdout_text) if stdout_text else ("", False)
        err_clean, err_trunc = _truncate_bytes(stderr_text) if stderr_text else ("", False)

        entry: dict[str, Any] = {
            "ts": round(now_epoch, 3),
            "time": now_str,
            "ai": ai,
            "name": name,
            "cmd": cmd,
            "argv": argv,
            "ok": ok,
            "elapsed_s": round(elapsed, 3),
        }
        if stdin_clean:
            entry["stdin"] = stdin_clean
            if stdin_truncated or trunc_in:
                entry["stdin_truncated"] = True
        if file_payload is not None:
            entry["file_payload"] = file_payload
            if file_trunc:
                entry["file_payload_truncated"] = True
        if out_clean:
            entry["stdout"] = out_clean
            if out_trunc:
                entry["stdout_truncated"] = True
        if err_clean:
            entry["stderr"] = err_clean
            if err_trunc:
                entry["stderr_truncated"] = True

        tc_path = session_dir / "tool_calls.jsonl"
        with tc_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        tool_calls = _load_tool_calls(tc_path)
        start_ts = min((float(x.get("ts") or now_epoch) for x in tool_calls), default=now_epoch)
        end_ts = max((float(x.get("ts") or now_epoch) for x in tool_calls), default=now_epoch)

        dialog_events: list[dict[str, Any]] = []
        if _is_codex_ai(ai) or os.environ.get("BRUSH_SYNC_CODEX_DIALOG") == "1":
            dialog_events = sync_codex_dialog(
                session_dir,
                workspace_root,
                start_ts=start_ts,
                end_ts=end_ts,
                codex_home=codex_home,
            )

        md_path = session_dir / "gpt_process.md"
        md_path.write_text(_render_process_md(ai, name, tool_calls, dialog_events), encoding="utf-8")
    except Exception:
        pass
