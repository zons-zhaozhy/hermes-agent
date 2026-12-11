"""上一回合窗口——挂在 pre_llm_call 上的收尾类提醒守卫共用的消息窗口取法。

为什么需要它：pre_llm_call 每个回合只咨询一次，而且在本轮用户消息已经追加进历史之后
（agent/turn_context.py 的 build_turn_context）。守卫拿到的历史最后一条是本轮的 user 消息，
所以「最后一条用户消息之后」永远是空的——按它取窗口的守卫在运行时一次都不会触发
（近 7 天 2592 个真实会话回放：三个收尾类守卫触发次数均为 0）。

这些守卫要看的其实是刚结束的那个回合：上一条用户消息之后、本轮用户消息之前的那一段。
"""

from __future__ import annotations

from typing import Any


def previous_turn_window(history: list) -> list[dict[str, Any]]:
    """最近一个回合的消息：运行时取本轮新消息之前的那一段。

    Contract:
      Preconditions: history 为 pre_llm_call 收到的消息列表（容忍 None / 非字典项）。
      Postconditions: 历史以 user 消息结尾（运行时形状）时，返回倒数第二条 user 之后、
        最后一条 user 之前的消息；历史停在回合中间（直接调用、回放）时，返回最后一条
        user 之后的消息。没有这样的回合时返回空列表。
    """
    user_indexes = [
        index for index, msg in enumerate(history)
        if isinstance(msg, dict) and msg.get("role") == "user"
    ]
    if not user_indexes:
        return []
    last = user_indexes[-1]
    if last != len(history) - 1:
        return [msg for msg in history[last + 1:] if isinstance(msg, dict)]
    if len(user_indexes) < 2:
        return []
    return [msg for msg in history[user_indexes[-2] + 1: last] if isinstance(msg, dict)]
