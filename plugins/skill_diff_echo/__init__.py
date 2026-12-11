"""skill_manage result diff echo (v2: unified diff from disk before/after).

Hooks:
  transform_tool_result  on success, append a standard unified diff (difflib, @@ hunks)
                         of what actually changed on disk

The "before" text is the one skill_manage read before writing
(``tools.skill_manager_tool.take_pre_write_text``), keyed on the name and file the write was
called with. This plugin never resolves a skill name: that lookup walks the skill dirs, and
the tool has already done it for the very write being echoed.

The v1 behavior (old/new string echo rebuilt from call args) is the fallback when no text
was recorded (write that never reached the disk, unresolvable skill).
Fail-open: any internal error leaves the original result untouched.
"""

from __future__ import annotations

import difflib
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("plugins.skill_diff_echo")

_MAX_CHARS_PER_OP = 2000
# create/edit/patch/write_file replace text and record what they replaced; the removals have
# no "after" text to diff and get a marker instead.
_TEXT_WRITE_ACTIONS = {"patch", "edit", "create", "write_file"}  # tools-ok: skill diff 动作名词典（动作语义非 guard 工具拦截面）
_REMOVAL_ACTIONS = {"remove_file", "delete"}
_OP_KEYS = ("action", "name", "content", "file_path", "file_content",
            "old_string", "new_string", "replace_all")


def transform_tool_result(tool_name: str, args: dict[str, Any], result: Any, **_: Any) -> str | None:
    """Append a unified diff of actual disk changes to a successful skill_manage result.

    Contract:
        Postconditions — success result keeps its prefix and gains one diff section
        per write op; ops without recorded text fall back to the v1 args echo; any
        failure returns None (original result untouched).
    """
    try:
        if tool_name != "skill_manage" or not isinstance(args, dict) or not isinstance(result, str):
            return None
        parsed = json.loads(result)
        if not (isinstance(parsed, dict) and parsed.get("success")):
            return None
        sections = [s for s in (_diff_for_op(op) for op in _collect_ops(args)) if s]
        if not sections:
            return None
        return result + "\n\n[skill_diff] " + str(len(sections)) + " op(s):\n" + "\n".join(sections)
    except Exception:
        logger.warning("skill_diff_echo failed, returning original result", exc_info=True)
        return None


def _collect_ops(args: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize flat single-op args and the atomic batch shape into one list."""
    if isinstance(args.get("operations"), list) and args["operations"]:
        return [op for op in args["operations"] if isinstance(op, dict)]
    return [{k: args.get(k) for k in _OP_KEYS if k in args}]


def _take_replaced_text(op: dict[str, Any]) -> tuple[Path, str] | None:
    """The text this op's write replaced, as the tool recorded it; None when nothing was.

    Contract:
        Preconditions — op is a skill_manage write op; the tool ran it in this process.
        Postconditions — the record is removed (one op, one take); a nameless op takes nothing.
    """
    from tools.skill_manager_tool import take_pre_write_text

    name = op.get("name")
    if not isinstance(name, str) or not name:
        return None
    return take_pre_write_text(name, op.get("file_path"))


def _unified(before: str, current: str, label: str) -> str:
    """Render difflib.unified_diff without the ---/+++ header lines (label shown separately)."""
    lines = list(difflib.unified_diff(
        before.splitlines(keepends=False),
        current.splitlines(keepends=False),
        fromfile=label + " (before)",
        tofile=label + " (after)",
        n=2))
    if len(lines) <= 2:
        return "(no textual change on disk)\n"
    return "".join(ln + "\n" for ln in lines[2:])


def _clip(text: str, limit: int = _MAX_CHARS_PER_OP) -> str:
    """Clip a text block to limit chars, appending a marker when truncated."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"...(+{len(text) - limit} chars)"


def _diff_for_op(op: dict[str, Any]) -> str:
    """One op -> unified diff from the text its write replaced, or the v1 args echo.

    Contract:
        Preconditions — op is one skill_manage operation of a successful call.
        Postconditions — a text write with a record yields the disk before/after diff;
        every other op yields the args echo or a removal marker; an op with nothing
        to show returns "".
    """
    action = op.get("action") or "?"
    label = op.get("name") or op.get("file_path") or "?"
    if action in _TEXT_WRITE_ACTIONS:
        taken = _take_replaced_text(op)
        if taken is not None:
            target, before = taken
            current = (target.read_text(encoding="utf-8-sig") if target.exists() else "")
            return f"--- {label} ({action}, unified diff disk before/after)\n{_clip(_unified(before, current, str(target)))}"
    return _fallback_echo(op, action, label)


def _echo_full_file(text: str) -> str:
    """Full-file echo body: head+tail+count when long, every line when short."""
    lines = text.splitlines()
    if len(lines) > 10:
        return ("".join(f"+{ln}\n" for ln in lines[:5]) + f"...({len(lines)} lines total)\n" +
                "".join(f"+{ln}\n" for ln in lines[-5:]))
    return "".join(f"+{ln}\n" for ln in lines)


def _fallback_echo(op: dict[str, Any], action: str, label: str) -> str:
    """v1 behavior: echo the call args when the tool recorded no replaced text."""
    old, new = op.get("old_string"), op.get("new_string")
    if isinstance(old, str) and isinstance(new, str):
        body = "".join(f"-{ln}\n" for ln in old.splitlines()) + \
               "".join(f"+{ln}\n" for ln in new.splitlines())
        return f"--- {label} ({action}, fallback args echo)\n{_clip(body)}"
    for key in ("content", "file_content"):
        if isinstance(op.get(key), str):
            n = len(op[key].splitlines())
            return f"--- {label} ({action}, {n} lines, fallback full-file echo)\n{_clip(_echo_full_file(op[key]))}"
    if action in _REMOVAL_ACTIONS:
        return f"--- {label} ({action}, file removed, no snapshot)"
    return ""


def register(ctx: Any) -> None:
    """Plugin entry: register the tool-result transform hook."""
    ctx.register_hook("transform_tool_result", transform_tool_result)
    logger.info("skill_diff_echo v2 registered: skill_manage results carry unified diffs")
