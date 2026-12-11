"""三个收尾类提醒守卫按运行时真实形状仍能触发。

运行时形状（agent/turn_context.py）：本轮用户消息先追加进历史，pre_llm_call 守卫随后才被
咨询，所以守卫拿到的历史最后一条是 user，「刚结束的那个回合」是倒数第二条用户消息之后、
最后一条用户消息之前的那一段。近 7 天真实会话回放：按「最后一条用户消息之后」取窗口，
三个守卫触发次数均为 0；按上一回合取窗口，本该触发 265 次。
"""

from __future__ import annotations

from plugins._shared_state import clear_session
from plugins.discipline import blocked_debt_rescue, goal_recheck, result_consumption_guard
from plugins.discipline._turn_window import previous_turn_window


def _user(text: str) -> dict:
    return {"role": "user", "content": text}


def _assistant(text: str) -> dict:
    return {"role": "assistant", "content": text}


def _tool(text: str) -> dict:
    return {"role": "tool", "content": text}


def _runtime_history(*finished_turn: dict) -> list[dict]:
    """上一回合的消息 + 本轮刚进历史的新用户消息。"""
    return [_user("把端到端验证跑完"), *finished_turn, _user("继续")]


def _fires(guard, history: list[dict], sid: str):
    clear_session(sid)
    return guard._on_pre_llm_call(session_id=sid, conversation_history=history) is not None


# ── 窗口本身 ────────────────────────────────────────────────────────────

def test_window_is_the_turn_before_the_new_user_message() -> None:
    history = [_user("a"), _assistant("甲"), _user("b"), _assistant("乙"), _tool("丙"), _user("c")]
    window = previous_turn_window(history)
    # 期望: 只取「b」之后、「c」之前；更早的回合与本轮新消息都不在窗口里
    assert [m["content"] for m in window] == ["乙", "丙"]


def test_history_ending_inside_a_turn_keeps_that_turn() -> None:
    history = [_user("a"), _assistant("甲"), _tool("乙")]
    # 期望: 历史不以用户消息结尾时，最近一条用户消息之后的回合就是窗口
    assert [m["content"] for m in previous_turn_window(history)] == ["甲", "乙"]


def test_first_turn_has_no_finished_turn() -> None:
    assert previous_turn_window([_user("你好")]) == []  # 期望: 首个回合之前没有已结束的回合
    assert previous_turn_window([]) == []  # 期望: 空历史返回空窗口
    assert previous_turn_window([None, 42, _user("x")]) == []  # 期望: 容忍非字典项


# ── 三个守卫按运行时形状触发 ────────────────────────────────────────────

def test_unconsumed_background_result_is_still_raised() -> None:
    finished = [
        _tool('{"status": "running", "session_id": "proc_abc123", "notify": true}'),
        _assistant("验证完成，已交付。"),
    ]
    out = result_consumption_guard._on_pre_llm_call(
        session_id="rc-runtime-1", conversation_history=_runtime_history(*finished)
    )
    assert out is not None and "proc_abc123" in out["context"]  # 期望: 上一回合没收尾干净仍被点名


def test_repeated_failures_still_trigger_goal_recheck() -> None:
    blocked = _tool('{"error": "[ToolSafety] 已拦截：禁止删除"}')
    finished = [
        _user("把缓存清掉"), blocked, _assistant("换个办法"), blocked, _assistant("再换"), blocked,
        _assistant("继续尝试"),
    ]
    history = [_user("开头"), *finished, _user("继续")]
    assert _fires(goal_recheck, history, "gr-runtime-1")  # 期望: 上一回合连续被拦仍要求复核目标


def test_blocked_debt_is_still_raised() -> None:
    finished = [_tool('{"error": "The tool was NOT invoked: 已拦截"}'), _assistant("这笔账登记到下一轮再写。")]
    assert _fires(blocked_debt_rescue, _runtime_history(*finished), "bd-runtime-1")  # 期望: 挂账蒸发仍被捞回


def test_the_new_user_message_alone_triggers_nothing() -> None:
    history = [_user("第一问"), _assistant("答完了"), _user("后台任务 proc_abc123 的结果我还没看，先别收尾")]
    # 期望: 判定只看上一回合，本轮用户消息里的内容不会被当成本回合的工具结果或助手表态
    assert not _fires(result_consumption_guard, history, "rc-runtime-2")
    assert not _fires(blocked_debt_rescue, history, "bd-runtime-2")
