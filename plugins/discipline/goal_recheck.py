"""goal_recheck —— 连续纠偏无效时强制回头复核目标（双环学习停阀）。

背景（近 14 天调用账本 + 拦截账本审计）：现有坚持执行护栏只往「继续做」
一个方向推（persistence_enforcer / lazy_blocker），没有任何机制质疑目标
本身。同一任务里连续多个回合被拦截/报错而模型仍在原地加码时，最可能的
根因不是动作不够多，而是目标或判据本身有问题。

本守卫是**非阻断**提醒：同一 user 任务窗口内出现 >= _TRIGGER_TURNS 个
含拦截/报错痕迹的工具回合、且窗口内从未出现「判据」字样的复盘时，向下一
轮注入一次重述目标的要求（每会话封顶 _MAX_INJECTS 次，防止噪音循环）。
不拦任何工具调用——停不停、改不改目标由模型结合用户意图自行判断。

Contract:
  Preconditions: pre_llm_call kwargs 含 conversation_history（list[dict]），
    tool 结果为 role="tool" 的消息（content 可为 str 或 parts）
  Postconditions: 命中且未超封顶返回 {"context": ...}；不命中/超封顶返回
    None；永不 raise
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger("hermes.plugins.goal_recheck")

_NAMESPACE = "goal_recheck"
_MAX_INJECTS = 2      # 每会话注入封顶
_TRIGGER_TURNS = 3    # 触发阈值：连续含拦截/报错痕迹的工具回合数
# 拦截/校验失败的稳定文本锚（护栏文案与桥接校验文案的公共片段）
_FAILURE_MARKERS = ("已拦截", "已被拦截", "failed argument validation",
                    "The tool was NOT invoked", "tool_error")


def _msg_text(msg: Any) -> str:
    """消息内容扁平化为纯文本。

    Contract:
      Preconditions: msg 为 None/str/list/dict 任意形态
      Postconditions: 返回 str；非 dict 或 content 非 str/list 返回 ""
    """
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p.get("text", "") for p in content if isinstance(p, dict)
        )
    return ""


def _failure_turns_since_last_user(history: list) -> int:
    """最近一条 user 消息之后，含失败痕迹的工具回合数（每个 assistant
    工具调用回合最多计一次）。窗口内 assistant 文本出现「判据」视为已复核。

    Contract:
      Preconditions: history 为消息 dict 列表（容忍 None/非 dict 项）
      Postconditions: 返回 int >= 0；无 user 消息或已复核时返回 0
    """
    last_user = -1
    for i, msg in enumerate(history):
        if isinstance(msg, dict) and msg.get("role") == "user":
            last_user = i
    if last_user < 0:
        return 0
    window = [m for m in history[last_user + 1:] if isinstance(m, dict)]
    if any("判据" in _msg_text(m) for m in window if m.get("role") == "assistant"):
        return 0
    failed = 0
    in_failed_turn = False
    for msg in window:
        role = msg.get("role")
        if role == "assistant":
            in_failed_turn = False
        elif role == "tool":
            if any(marker in _msg_text(msg) for marker in _FAILURE_MARKERS):
                if not in_failed_turn:
                    failed += 1
                    in_failed_turn = True
    return failed


def _build_injection(failed_turns: int) -> dict[str, str]:
    return {
        "context": (
            f"【目标复核 goal-recheck】同一任务里已有 {failed_turns} 个回合出现"
            "拦截或报错，尚未取得新进展。原地加码前先停下来，用两三句重述："
            "当前目标是什么、成功判据是什么（做到什么算成、看到什么算错、最后"
            "一步怎么核实），并明确『继续/调整目标/放弃』三者选哪个。若继续，"
            "下一轮只做一件事并给出判据。"
        )
    }


def _on_pre_llm_call(**kwargs: Any) -> Optional[dict[str, Any]]:
    try:
        from plugins._shared_state import get_session_state

        sid = kwargs.get("session_id", "") or kwargs.get("task_id", "") or "__default__"
        state = get_session_state(sid, _NAMESPACE)
        if state.get("injected_count", 0) >= _MAX_INJECTS:
            return None
        failed_turns = _failure_turns_since_last_user(kwargs.get("conversation_history") or [])
        if failed_turns < _TRIGGER_TURNS:
            return None
        state["injected_count"] = state.get("injected_count", 0) + 1
        return _build_injection(failed_turns)
    except Exception:  # hook 异常绝不影响 agent loop
        logger.exception("goal_recheck hook failed")
        return None


def register(ctx: Any) -> None:
    """Register the goal-recheck pre-LLM hook."""
    ctx.register_hook("pre_llm_call", _on_pre_llm_call)
    logger.info("goal_recheck registered——连续纠偏无效复核目标(非阻断)")
