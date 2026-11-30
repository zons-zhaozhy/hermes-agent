#!/usr/bin/env python3
"""Replay historical guard blocks against the CURRENT guard code (read-only).

A guard change is only proven by replaying what it blocked before: this script reads the
state database read-only, finds tool results that a guard refused, feeds the original
arguments back through today's guard, and reports how many blocks would remain.

Two payload forms are read: text ``[GuardName] ...`` and structured ``{"error": "[GuardName] ..."}``.
A bracketed line whose tag equals the tool name (``[terminal] ran ...``) is the tool's own
output prefix, not a block; ``[Duplicate tool output ...]`` is the context compressor, not a guard.

Replays:
  scratch_writes    every blocked write_file/patch whose target path is a throwaway location today
  error_discipline  full per-session terminal sequence through ErrorDiscipline's pre/post hooks

Usage: python scripts/guard_replay.py [--days 30] [--state-db PATH] [--json]
Exit code is always 0: this is a report, a high count is a finding rather than a failure.
"""
from __future__ import annotations

import argparse
import collections
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from plugins._shared_state import clear_session
from plugins.discipline import error_discipline
from plugins.guards.terminal_semantics import path_is_scratch

_COMPRESSOR_TAG = "Duplicate tool output"
_DEMOTED_NOTICE = " output demoted at compaction"
_WRITE_TOOLS = ("write_file", "patch")
_SAMPLE_LINES = 12


def parse_block_tag(content: Optional[str], tool_name: str) -> Optional[str]:
    """Return the guard tag if *content* is a guard block of *tool_name*, else None.

    Contract:
      Preconditions: content is a stored tool-result string (may be None or empty).
      Postconditions: no side effects; None for tool output prefixes and compressor placeholders.
    """
    if not content:
        return None
    text = content
    if content.startswith("{"):
        try:
            payload = json.loads(content)
        except ValueError:
            return None
        if not isinstance(payload, dict):
            return None
        error = payload.get("error")
        if not error:
            return None
        text = str(error)
    if not text.startswith("["):
        return None
    close = text.find("]")
    if close < 2:
        return None
    tag = text[1:close].strip()
    # The runtime's own "<tool> output demoted at compaction" notice carries the tool
    # name plus explanatory words (and for wrapped calls the recorded tool name is the
    # wrapper), so neither equality with the tool name nor a prefix on it catches it all.
    if tag == tool_name or _DEMOTED_NOTICE in tag:
        return None
    if tag.startswith(_COMPRESSOR_TAG):
        return None
    return tag


def _calls_of(tool_calls_json: str) -> list[tuple[str, str, str]]:
    """Parse an assistant row's ``tool_calls`` into ``(call_id, name, arguments_json)``.

    Contract:
      Preconditions: tool_calls_json is the stored JSON column text.
      Postconditions: malformed entries are skipped; no exception escapes.
    """
    try:
        raw = json.loads(tool_calls_json)
    except ValueError:
        return []
    out: list[tuple[str, str, str]] = []
    if not isinstance(raw, list):
        return out
    for call in raw:
        if not isinstance(call, dict):
            continue
        fn = call.get("function")
        if not isinstance(fn, dict):
            continue
        call_id = call.get("id")
        if isinstance(call_id, str):
            out.append((call_id, str(fn.get("name", "")), str(fn.get("arguments", ""))))
    return out


def _path_of(arguments_json: str) -> str:
    """Target path of a file-write call (its ``path`` argument).

    Contract:
      Preconditions: arguments_json is the call's stored argument text.
      Postconditions: "" when unavailable.
    """
    try:
        args = json.loads(arguments_json)
    except ValueError:
        return ""
    if not isinstance(args, dict):
        return ""
    value = args.get("path")
    return value if isinstance(value, str) else ""


def load_blocks(con: sqlite3.Connection, since: float) -> list[dict[str, Any]]:
    """Collect every historical guard block with its original call arguments.

    Contract:
      Preconditions: con opened read-only on a Hermes state database.
      Postconditions: rows ordered by message id; each carries session_id, call_id,
        guard, tool_name, args_json, path.
    """
    call_args: dict[str, tuple[str, str]] = {}
    for (tool_calls_json,) in con.execute(
        "SELECT tool_calls FROM messages "
        "WHERE role='assistant' AND tool_calls IS NOT NULL AND timestamp>?",
        (since,),
    ):
        for call_id, name, arguments_json in _calls_of(tool_calls_json):
            call_args[call_id] = (name, arguments_json)
    blocks: list[dict[str, Any]] = []
    for session_id, msg_id, call_id, content in con.execute(
        "SELECT session_id, id, tool_call_id, content FROM messages "
        "WHERE role='tool' AND content IS NOT NULL AND timestamp>? ORDER BY id",
        (since,),
    ):
        name, arguments_json = call_args.get(call_id, ("", ""))
        tag = parse_block_tag(content, name)
        if tag is None:
            continue
        blocks.append(
            {
                "session_id": session_id,
                "msg_id": msg_id,
                "call_id": call_id,
                "guard": tag,
                "tool_name": name,
                "args_json": arguments_json,
                "path": _path_of(arguments_json),
            }
        )
    return blocks


def replay_scratch_writes(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Count blocked file writes whose target is a throwaway location under today's rule.

    Contract:
      Preconditions: blocks from load_blocks.
      Postconditions: returns total (blocked file writes with a resolvable path),
        now_scratch (target is throwaway today), by_guard counts and samples.
    """
    by_guard: collections.Counter[str] = collections.Counter()
    total = 0
    now_scratch = 0
    samples: list[tuple[str, str]] = []
    for block in blocks:
        if block["tool_name"] not in _WRITE_TOOLS or not block["path"]:
            continue
        total += 1
        if path_is_scratch(block["path"]):
            now_scratch += 1
            by_guard[block["guard"]] += 1
            if len(samples) < 8:
                samples.append((block["guard"], block["path"]))
    return {"total": total, "now_scratch": now_scratch, "by_guard": dict(by_guard), "samples": samples}


def replay_error_discipline(con: sqlite3.Connection, blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Replay each session's terminal sequence through ErrorDiscipline's pre/post hooks.

    Contract:
      Preconditions: con read-only; blocks from load_blocks.
      Postconditions: for each historically blocked ErrorDiscipline terminal call,
        today's pre-hook verdict decides kept (still blocked) or released (no verdict).
    """
    targets: dict[str, set[str]] = collections.defaultdict(set)
    for block in blocks:
        if block["guard"] == "ErrorDiscipline" and block["tool_name"] == "terminal":
            targets[block["session_id"]].add(block["call_id"])
    kept: list[str] = []
    released: list[str] = []
    for session_id, call_ids in targets.items():
        sid = f"replay-{session_id}"
        clear_session(sid)
        pending: dict[str, str] = {}
        blocked_now: set[str] = set()
        rows = con.execute(
            "SELECT role, tool_call_id, tool_calls, content FROM messages "
            "WHERE session_id=? AND (role='assistant' OR role='tool') ORDER BY id",
            (session_id,),
        )
        for role, tool_call_id, tool_calls, content in rows:
            if role == "assistant" and tool_calls:
                for call_id, name, arguments_json in _calls_of(tool_calls):
                    if name != "terminal":
                        continue
                    try:
                        args = json.loads(arguments_json)
                    except ValueError:
                        continue
                    if not isinstance(args, dict):
                        continue
                    pending[call_id] = arguments_json
                    if error_discipline.on_pre_tool_call(session_id=sid, tool_name="terminal", args=args) is not None:
                        blocked_now.add(call_id)
            elif role == "tool" and tool_call_id and tool_call_id in pending:
                try:
                    args = json.loads(pending[tool_call_id])
                except ValueError:
                    continue
                if not isinstance(args, dict):
                    continue
                was_blocked = tool_call_id in call_ids or tool_call_id in blocked_now
                error_discipline.on_post_tool_call(
                    session_id=sid,
                    tool_name="terminal",
                    args=args,
                    result=content or "",
                    status="blocked" if was_blocked else "",
                    error_type="plugin_block" if was_blocked else "",
                )
        for call_id in call_ids:
            try:
                command = str(json.loads(pending.get(call_id, "{}")).get("command", ""))
            except ValueError:
                command = ""
            (kept if call_id in blocked_now else released).append(command)
        clear_session(sid)
    return {"kept": kept, "released": released}


def default_state_db() -> Path:
    """State database of the active profile (never a hardcoded home).

    Contract:
      Preconditions: none.
      Postconditions: returns ``<hermes home>/state.db``.
    """
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home()) / "state.db"


def print_report(scratch: dict[str, Any], discipline: dict[str, Any], json_out: bool) -> None:
    """Render the replay report as text or JSON (commands are printed in full, never truncated).

    Contract:
      Preconditions: results from the two replay functions.
      Postconditions: writes to stdout only.
    """
    if json_out:
        print(json.dumps({"scratch_writes": scratch, "error_discipline": discipline}, ensure_ascii=False, indent=2))
        return
    print("== blocked file writes, re-judged by today's throwaway-location rule ==")
    print(f"blocked file writes with a path: {scratch['total']}  target throwaway today: {scratch['now_scratch']}")
    for guard, count in sorted(scratch["by_guard"].items(), key=lambda kv: -kv[1]):
        print(f"  {guard}: {count}")
    print("\n== ErrorDiscipline (full per-session sequence replay) ==")
    print(f"historical {len(discipline['kept']) + len(discipline['released'])}  "
          f"still blocked {len(discipline['kept'])}  released {len(discipline['released'])}")
    for label in ("kept", "released"):
        for command in discipline[label][:_SAMPLE_LINES]:
            print(f"  [{label}] {command}")


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point.

    Contract:
      Preconditions: none.
      Postconditions: prints the report; returns 0.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--state-db", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    opts = parser.parse_args(argv)
    state_db = opts.state_db or default_state_db()
    con = sqlite3.connect(f"file:{state_db}?mode=ro", uri=True)
    since = time.time() - opts.days * 86400
    blocks = load_blocks(con, since)
    print(f"state_db={state_db} window_days={opts.days} historical_blocks={len(blocks)}")
    scratch = replay_scratch_writes(blocks)
    discipline = replay_error_discipline(con, blocks)
    con.close()
    print_report(scratch, discipline, opts.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
