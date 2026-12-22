# dupcheck-ok: 已查重,无等价实现——test_probe 管写测试前先探测, write_run_split 管语法没过不准跑, 均不管「写完跑没跑」
"""guards.post_write_run — 改完必跑：改过的源码没在会话里跑过点名它的检查，换文件时提醒。

Motivation: 套件此前只守两端——写前(先读后写/四轴/查重)与运行前(语法没过不准跑),
写完之后、宣布完成之前没有机制。结果是要么改完不跑就收尾, 要么一口气改一批文件再跑,
错误漂到提交门禁才被接住。本护栏把「每次编辑后跑一次聚焦检查」落成会话内的机器记账:
  post_tool_call  写入非测试 .py 源码 → 进「待跑」表; terminal/execute_code 的命令
                  (不论退出码)点名了该文件或其同名测试 → 移出。
  pre_tool_call   再次写入时, 若「待跑」表非空且本次目标不在其中 → block(提醒级),
                  列出未跑文件与项目登记的运行命令。
放行边界:
  - 测试文件、__init__.py、scratch 目录下的文件不登记
  - 写入内容含行内豁免 ``# run-ok`` 不登记
  - 同一文件连续改不提醒; cron 会话不提醒
Contract:
  Preconditions: plugin system fires pre/post_tool_call with tool_name/args(+result)。
  Postconditions: on_pre_tool_call 返回 {} 或 {"action": "block", "message": str}, 不抛异常;
    自身故障一律放行并记日志。
  Invariants: 「待跑」表只因写入而增长, 只因点名运行而减少; 判不出成败的结果不作运行证据。
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

from plugins._shared_state import get_session_state
from plugins.guards import session_policy
from plugins.guards.pre_write import _write_targets_of
from plugins.guards.test_probe import _new_content, _run_hint, is_test_path, repo_root
from plugins.guards.tool_classification import STANDARD_WRITE_TOOLS
from plugins.read_think_gate_terminal import _target_is_scratch

logger = logging.getLogger(__name__)

_NAMESPACE = "post_write_run_guard"
_WAIVER_MARK = "# run-ok"
_MAX_PENDING = 50
_RUN_TOOLS = ("terminal", "execute_code")
_RUN_HINTS = ("pytest", "run_tests", "python", "compile", "ruff", "mypy")


def tracked_code_path(path: str) -> bool:
    """是否纳入记账：.py 源码，排除测试文件与包文件。"""
    name = os.path.basename(str(path))
    return name.endswith(".py") and name != "__init__.py" and not is_test_path(path)


def run_names(path: str) -> tuple[str, ...]:
    """一条命令点名该文件时可能出现的写法：文件名，及其同名测试的两种命名。"""
    name = os.path.basename(str(path))
    stem = name[:-3]
    return (name, f"test_{stem}", f"{stem}_test")


def _is_run(command: str, path: str) -> bool:
    lowered = command.lower()
    return any(n.lower() in lowered for n in run_names(path)) and any(h in lowered for h in _RUN_HINTS)


def _ran_command(kwargs: dict) -> Optional[str]:
    """取本次运行类调用的命令文本；结果里没有退出码或状态的不算运行证据。"""
    if kwargs.get("tool_name") not in _RUN_TOOLS:
        return None
    result = kwargs.get("result")
    data: Any = result
    if isinstance(result, str):
        try:
            data = json.loads(result)
        except ValueError:  # loud-ok: 解析不了的结果不作证据, 按没跑处理
            logger.warning("guards.post_write_run: tool result unparsable", exc_info=True)
            return None
    if not isinstance(data, dict) or not ("exit_code" in data or "status" in data):
        return None
    args = kwargs.get("args") or {}
    return str(args.get("command") or args.get("code") or "") or None


def _pending(sid: str) -> dict[str, None]:
    return get_session_state(sid, _NAMESPACE).setdefault("pending", {})


def on_post_tool_call(**kwargs: Any) -> None:
    """写源码进「待跑」表；点名待跑文件的运行命令把它移出。"""
    try:
        sid = str(kwargs.get("session_id", "") or kwargs.get("task_id", "") or "")
        if not sid:
            return
        args = kwargs.get("args") or {}
        if kwargs.get("tool_name") in STANDARD_WRITE_TOOLS:
            content = _new_content(str(kwargs.get("tool_name")), args)
            if _WAIVER_MARK in content:
                return
            pending = _pending(sid)
            for target in _write_targets_of(str(kwargs.get("tool_name")), args):
                if tracked_code_path(target) and not _target_is_scratch(target):
                    pending[os.path.abspath(target)] = None
            for stale in list(pending)[:-_MAX_PENDING]:
                del pending[stale]
            return
        command = _ran_command(kwargs)
        if not command:
            return
        pending = _pending(sid)
        for path in [p for p in pending if _is_run(command, p)]:
            del pending[path]
    except Exception:  # noqa: D5 — 守卫自身故障不得拖垮工具调用
        logger.warning("guards.post_write_run: post hook failed", exc_info=True)


def on_pre_tool_call(**kwargs: Any) -> dict[str, Any]:
    """pre_tool_call hook: 待跑表非空且本次写的是别的文件时提醒。"""
    try:
        if kwargs.get("tool_name", "") not in STANDARD_WRITE_TOOLS:
            return {}
        sid = str(kwargs.get("session_id", "") or kwargs.get("task_id", "") or "")
        if not sid or session_policy.is_cron_session(sid):
            return {}
        pending = _pending(sid)
        if not pending:
            return {}
        args = kwargs.get("args") or {}
        targets = {os.path.abspath(t) for t in _write_targets_of(str(kwargs.get("tool_name")), args)}
        if targets & set(pending):
            return {}
        roots = {root for root in (repo_root(p) for p in pending) if root}
        hint = f"；{_run_hint(next(iter(roots)))}" if roots else ""
        names = ", ".join(sorted(os.path.basename(p) for p in pending))
        return {
            "action": "block",
            "message": (
                f"[POST-WRITE-RUN] 这些文件改过后，本会话还没跑过点名它们的检查：{names}。"
                "写下一个文件前先跑一次聚焦检查，看到结果再继续——改完不跑，错误会一路漂到提交门禁才被接住"
                f"{hint}。\n"
                "  纯常量或文案改动、确实无需运行的，在该行写 `# run-ok: <理由>`。"
            ),
        }
    except Exception:  # noqa: D5 — 守卫自身故障不得拖垮工具调用
        logger.warning("guards.post_write_run: check failed", exc_info=True)
        return {}


def register(ctx) -> None:
    ctx.register_hook("pre_tool_call", on_pre_tool_call)
    ctx.register_hook("post_tool_call", on_post_tool_call)
    logger.info("guards.post_write_run registered")
