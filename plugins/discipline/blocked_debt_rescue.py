"""blocked_debt_rescue —— 写操作被拦时口头挂账蒸发的捞回提醒。

病例（2026-11-15 实测两例）：施工/巡检轮被写门禁拦下，账目停在会话内存态
即蒸发；模型回复「待下一轮有写授权时再写」，下一轮常常不存在。
todo_debt（finish_guard/todo_debt.py）只消费「已成功写进 todo_list」的账——
被拦的回合 todo_list 写入本身也被拦或根本没写，账目从未落盘。

判据（机械可查）：任务窗口内存在拦截痕迹（tool 结果含失败标记）、assistant
说过「挂账/登记/下一轮/待办」类措辞、且窗口内没有任何成功的 todo_list 快照
→ 注入一次「当轮把账落进 todo_list 或当轮处置」的提醒。每会话 cap 2，不拦。
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger("hermes.plugins.blocked_debt_rescue")

_FAILURE_MARKERS = ("已拦截", "已被拦截", "failed argument validation", "The tool was NOT invoked")
_DEBT_WORDS = ("挂账", "登记", "下一轮", "待下一", "下个回合", "以后再")
_TODO_SNAPSHOT_MARK = '"todos"'
_MAX_INJECTS = 2


def _msg_text(msg: Any) -> str:
    """消息内容扁平化为纯文本。

    Contract:
      Preconditions: msg 为 None/str/list/dict 任意形态
      Postconditions: 返回 str；非 dict 或 content 非 str/list 返回 ""
    """
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def _window(history: list) -> list:
    """取最近一条 user 消息之后的任务窗口。

    Contract:
      Preconditions: history 为消息 dict 列表（容忍 None/非 dict 项）
      Postconditions: 返回 list[dict]；无 user 消息时返回 []
    """
    last_user = -1
    for i, msg in enumerate(history):
        if isinstance(msg, dict) and msg.get("role") == "user":
            last_user = i
    return [m for m in history[last_user + 1:] if isinstance(m, dict)] if last_user >= 0 else []


def _on_pre_llm_call(**kwargs: Any) -> Optional[dict[str, Any]]:
    try:
        from plugins._shared_state import get_session_state

        window = _window(kwargs.get("conversation_history") or [])
        if not window:
            return None
        has_block = any(
            m.get("role") == "tool" and any(k in _msg_text(m) for k in _FAILURE_MARKERS)
            for m in window
        )
        if not has_block:
            return None
        announced = any(
            m.get("role") == "assistant" and any(k in _msg_text(m) for k in _DEBT_WORDS)
            for m in window
        )
        if not announced:
            return None
        wrote_todo = any(
            m.get("role") == "tool" and _TODO_SNAPSHOT_MARK in _msg_text(m)
            for m in window
        )
        if wrote_todo:
            return None
        sid = str(kwargs.get("session_id") or kwargs.get("task_id") or "__default__")
        state = get_session_state(sid, "blocked_debt_rescue")
        if state.get("injected_count", 0) >= _MAX_INJECTS:
            return None
        state["injected_count"] = state.get("injected_count", 0) + 1
        return {
            "context": (
                "【被拦捞账 blocked-debt-rescue】上一回合有写操作被拦截，而你说过"
                "要把事项挂账/留到下一轮——那笔账没有落进任何持久介质，会话结束即"
                "蒸发。当轮二选一：①用 todo_list 把事项登记成 pending（写不进就"
                "换合法通道再试一次）；②当轮直接处置掉，不许以「待下一轮」收尾。"
            )
        }
    except Exception:
        logger.exception("blocked_debt_rescue hook failed")
        return None


def register(ctx: Any) -> None:
    """Register the blocked-debt-rescue pre-LLM hook."""
    ctx.register_hook("pre_llm_call", _on_pre_llm_call)
    logger.info("blocked_debt_rescue registered——被拦账目当轮落盘(非阻断)")
