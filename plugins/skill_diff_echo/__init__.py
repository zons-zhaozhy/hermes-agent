"""skill_manage result diff echo (v2: unified diff from disk before/after).

Hooks:
  pre_tool_call          snapshot target file contents on disk BEFORE skill_manage runs
  transform_tool_result  on success, append a standard unified diff (difflib, @@ hunks)
                         of what actually changed on disk

v1 behavior (old/new string echo rebuilt from call args) survives as the
fallback when no snapshot is available (hook miss, unresolvable skill path).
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
_WRITE_ACTIONS = {"patch", "edit", "create", "write_file", "remove_file", "delete"}  # tools-ok: skill diff 动作名词典（动作语义非 guard 工具拦截面）
_OP_KEYS = ("action", "name", "content", "file_path", "file_content",
            "old_string", "new_string", "replace_all")

# (op_index, resolved_target_path) -> disk content before the call ("" = file
# absent). Populated by on_tool_start, consumed once by transform_tool_result.
_snapshots: dict[tuple[int, str], str] = {}


def on_tool_start(**kwargs: Any) -> None:
    """Snapshot target files on disk before skill_manage mutates them.

    Rides the fail-open ``on_tool_start`` observer on purpose: resolving a skill by
    name walks the skill dirs, and on a loaded host that outran the 5s pre_tool_call
    budget — which failed the call closed and benched the callback for every tool.

    Contract:
        Preconditions — kwargs carry tool_name/args; only skill_manage write actions snapshot.
        Postconditions — _snapshots holds pre-call disk text (or "" for absent files);
        resolution failure stores nothing (transform falls back to v1 echo).
    """
    try:
        if kwargs.get("tool_name") != "skill_manage":
            return
        ops = _collect_ops(kwargs.get("args") or {})
        for idx, target in _targets(ops).items():
            _snapshots[(idx, str(target))] = (target.read_text(encoding="utf-8-sig")
                                              if target.exists() else "")
    except Exception:
        logger.warning("skill_diff_echo pre-snapshot failed", exc_info=True)


def transform_tool_result(tool_name: str, args: dict[str, Any], result: Any, **_: Any) -> str | None:
    """Append a unified diff of actual disk changes to a successful skill_manage result.

    Contract:
        Postconditions — success result keeps its prefix and gains one diff section
        per write op; ops without a snapshot fall back to the v1 args echo; any
        failure returns None (original result untouched).
    """
    try:
        if tool_name != "skill_manage" or not isinstance(args, dict) or not isinstance(result, str):
            return None
        parsed = json.loads(result)
        if not (isinstance(parsed, dict) and parsed.get("success")):
            return None
        ops = _collect_ops(args)
        targets = _targets(ops)
        sections = [s for s in (_diff_for_op(op, idx, targets.get(idx)) for idx, op in enumerate(ops)) if s]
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


def _targets(ops: list[dict[str, Any]]) -> dict[int, Path]:
    """Write-op index -> on-disk target, resolved through the skill lookup's batch form.

    Contract:
        Postconditions — every resolvable write op maps to skill_dir/SKILL.md or its
        supporting file; unresolvable names are absent. The bare names of a batch are
        answered by one walk of the skill dirs (``_find_skills``); a lone name and a
        categorized path each go to the single-name lookup they always used.

    The lookup rules live in ``tools.skill_manager_tool`` only — a copy here would
    silently stop covering a tier added there.
    """
    from tools.skill_manager_tool import _find_skill, _find_skills

    write_ops = [(idx, op) for idx, op in enumerate(ops) if op.get("action") in _WRITE_ACTIONS]
    bare = {op["name"] for _, op in write_ops
            if op.get("name") and "/" not in op["name"] and "\\" not in op["name"]}
    # A lone name pays exactly the single lookup it always did; one walk answers a batch.
    found = _find_skills(sorted(bare)) if len(bare) > 1 else {}
    targets: dict[int, Path] = {}
    for idx, op in write_ops:
        name = op.get("name") or ""
        hit = found.get(name)
        if hit is None and name not in found:
            hit = _find_skill(name) if name else None
        if hit and hit.get("path"):
            targets[idx] = _target_under(Path(hit["path"]), op)
    return targets


def _target_under(skill_dir: Path, op: dict[str, Any]) -> Path:
    """A write op's file inside its skill dir: the supporting file, or SKILL.md.

    Contract:
        Preconditions — skill_dir is the op's resolved skill directory.
        Postconditions — a create action targets SKILL.md; any other action with a
        file_path targets that supporting file, else SKILL.md.
    """
    rel = op.get("file_path")
    if rel and op.get("action") != "create":
        return skill_dir / rel
    return skill_dir / "SKILL.md"


def _unified(snapshot: str, current: str, label: str) -> str:
    """Render difflib.unified_diff without the ---/+++ header lines (label shown separately)."""
    lines = list(difflib.unified_diff(
        snapshot.splitlines(keepends=False),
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


def _diff_for_op(op: dict[str, Any], idx: int, target: Path | None = None) -> str:
    """One op -> unified diff from its pre-call snapshot, or the v1 args echo."""
    action = op.get("action") or "?"
    label = op.get("name") or op.get("file_path") or "?"
    if action in _WRITE_ACTIONS:
        snap = None
        if target is not None:
            snap = _snapshots.pop((idx, str(target)), None)
            if snap is not None:
                current = (target.read_text(encoding="utf-8-sig") if target.exists() else "")
                body = _unified(snap, current, str(target))
                return f"--- {label} ({action}, unified diff disk before/after)\n{_clip(body)}"
    return _fallback_echo(op, action, label)


def _echo_full_file(text: str) -> str:
    """Full-file echo body: head+tail+count when long, every line when short."""
    lines = text.splitlines()
    if len(lines) > 10:
        return ("".join(f"+{ln}\n" for ln in lines[:5]) + f"...({len(lines)} lines total)\n" +
                "".join(f"+{ln}\n" for ln in lines[-5:]))
    return "".join(f"+{ln}\n" for ln in lines)


def _fallback_echo(op: dict[str, Any], action: str, label: str) -> str:
    """v1 behavior: echo the call args when no disk snapshot is available."""
    old, new = op.get("old_string"), op.get("new_string")
    if isinstance(old, str) and isinstance(new, str):
        body = "".join(f"-{ln}\n" for ln in old.splitlines()) + \
               "".join(f"+{ln}\n" for ln in new.splitlines())
        return f"--- {label} ({action}, fallback args echo)\n{_clip(body)}"
    for key in ("content", "file_content"):
        if isinstance(op.get(key), str):
            n = len(op[key].splitlines())
            return f"--- {label} ({action}, {n} lines, fallback full-file echo)\n{_clip(_echo_full_file(op[key]))}"
    if action in ("remove_file", "delete"):
        return f"--- {label} ({action}, file removed, no snapshot)"
    return ""


def register(ctx: Any) -> None:
    """Plugin entry: register the tool-start snapshot and tool-result transform hooks."""
    ctx.register_hook("on_tool_start", on_tool_start)
    ctx.register_hook("transform_tool_result", transform_tool_result)
    logger.info("skill_diff_echo v2 registered: skill_manage results carry unified diffs")
