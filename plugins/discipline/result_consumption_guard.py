"""result_consumption_guard —— 后台/子代理结果未消费即收尾的拦截提醒。

病例（2026-11-25 实测）：端到端验证后台进程 proc_51a1433a3313 挂死数小时，
模型未等未查就宣布交付；同类：delegate 子代理结果返回后无人消费即停轮。
全库审计（2026-11-30）：finish_guard / persistence_enforcer 均无对应机制。

判据（机械可查）：任务窗口内某后台进程 id（proc_ 前缀）出现在工具结果里、
且之后的任何 assistant 文本都未再引用该 id，而模型最近一条回复含完成措辞
→ 注入一次「先消费结果再收尾」提醒。每 id 只注一次（cap 3），不拦工具。
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger("hermes.plugins.result_consumption_guard")

_COMPLETION_WORDS = ("完成", "交付", "搞定", "收尾", "已落地")
_PROC_PREFIX = "proc_"
_MAX_INJECTS = 3


def _extract_proc_ids(text: str) -> set[str]:
    """提取文本里的后台进程 id（``proc_`` 前缀 + 字母数字尾段）。

    Contract: Postconditions: 前缀前必须是词边界（前一个字符不是字母数字/
    下划线），避免误命中 ``xproc_1`` 之类字样；纯 str 方法实现。
    """
    ids: set[str] = set()
    index = text.find(_PROC_PREFIX)
    while index != -1:
        boundary_ok = index == 0 or not (
            text[index - 1].isalnum() or text[index - 1] == "_"
        )
        cursor = index + len(_PROC_PREFIX)
        while cursor < len(text) and (text[cursor].isalnum() or text[cursor] in "_-"):
            cursor += 1
        token = text[index + len(_PROC_PREFIX):cursor].rstrip("_-")
        if boundary_ok and token:
            ids.add(_PROC_PREFIX + token)
        index = text.find(_PROC_PREFIX, max(cursor, index + 1))
    return ids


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


def _pending_proc_ids(history: list) -> set[str]:
    """窗口（最近一条 user 之后）内「出现过但此后再未被 assistant 引用」的后台进程 id 集。

    Contract:
      Preconditions: history 为消息 dict 列表（容忍 None/非 dict 项）
      Postconditions: 返回 proc_ 前缀 id 的 set；无 user 消息返回空集
    """
    last_user = -1
    for i, msg in enumerate(history):
        if isinstance(msg, dict) and msg.get("role") == "user":
            last_user = i
    if last_user < 0:
        return set()
    window = [m for m in history[last_user + 1:] if isinstance(m, dict)]
    seen: set[str] = set()
    consumed: set[str] = set()
    for msg in window:
        text = _msg_text(msg)
        ids = _extract_proc_ids(text)
        if msg.get("role") == "tool":
            seen |= ids
        elif msg.get("role") == "assistant":
            consumed |= ids & seen
    return seen - consumed


def _on_pre_llm_call(**kwargs: Any) -> Optional[dict[str, Any]]:
    try:
        from plugins._shared_state import get_session_state

        history = kwargs.get("conversation_history") or []
        pending = _pending_proc_ids(list(history))
        if not pending:
            return None
        last_assistant = ""
        for msg in reversed(history):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                last_assistant = _msg_text(msg)
                break
        if not any(word in last_assistant for word in _COMPLETION_WORDS):
            return None
        sid = str(kwargs.get("session_id") or kwargs.get("task_id") or "__default__")
        state = get_session_state(sid, "result_consumption_guard")
        injected = state.setdefault("injected_ids", [])
        fresh = [pid for pid in sorted(pending) if pid not in injected]
        if not fresh or len(injected) >= _MAX_INJECTS:
            return None
        injected.extend(fresh)
        return {
            "context": (
                f"【结果消费守卫】以下后台任务的结果你还没有看过就准备收尾："
                f"{', '.join(fresh)}。完成声明只覆盖本轮重新验证过的范围——先用 "
                f"process_manage 轮询/取回这些进程的输出（或确认其已退出并给出"
                f"退出证据），再把结论写进回复；取不回就如实写「未查证」并留下"
                f"消费路径，禁止凭想象补结果。"
            )
        }
    except Exception:
        logger.exception("result_consumption_guard hook failed")
        return None


def register(ctx: Any) -> None:
    """Register the result-consumption pre-LLM hook."""
    ctx.register_hook("pre_llm_call", _on_pre_llm_call)
    logger.info("result_consumption_guard registered——后台结果未消费禁收尾(非阻断)")
