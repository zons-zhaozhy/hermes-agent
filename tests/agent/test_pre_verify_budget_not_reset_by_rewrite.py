"""pre_verify 续跑预算：重写一段文字不算「干了新活」，不得把 attempt 清零。

事故形态（2026-12-23 15:42-15:46 实测）：读-想门禁在等用户授权时，finish_guard 要求
回复转达授权请求；模型重说一次结论就过了一次 API 调用，而 _pre_verify_attempt 拿
「模型调用数前进」当作「有产出」，于是 attempt 每次都被清零，`attempt >= 3` 的上限
永远到不了。agent.log 该 5 分钟内 6 次强制续跑全是 attempt=0，用户屏幕被同一结论
刷了六遍。

真正表示「做了新工作」的是：上次提醒之后出现过工具结果消息（role=tool）。重写一段
文字只经过一次 API 调用，没有工具执行，不算。
"""

from __future__ import annotations

from types import SimpleNamespace


def _messages_with_tool_after(nudge_idx: int, n: int = 1) -> list[dict]:
    msgs = [
        {"role": "user", "content": "看看这个仓库"},
        {"role": "assistant", "content": "结论如下…"},
        {"role": "user", "content": "[finish_guard] 续跑提醒", "flag": True},
    ]
    for i in range(n):
        msgs.append({"role": "assistant", "tool_calls": [{"id": f"c{i}"}]})
        msgs.append({"role": "tool", "content": "ok"})
    msgs.append({"role": "assistant", "content": "重说一遍结论…"})
    return msgs


def test_rewrite_without_tool_does_not_reset_budget() -> None:
    """被打回后只重写一段文字（无工具执行）→ 预算保留，上限才拦得住。"""
    from agent.turn_stop_gates import _pre_verify_attempt

    msgs = [
        {"role": "user", "content": "看看这个仓库"},
        {"role": "user", "content": "[finish_guard] 续跑提醒", "flag": True},
        {"role": "assistant", "content": "重说一遍结论…"},
    ]
    agent = SimpleNamespace(
        _api_call_count=9, _pre_verify_nudges=2, _pre_verify_nudge_api_calls=8,
    )
    assert _pre_verify_attempt(agent, msgs) == 2  # 期望: 重写文字不重置预算


def test_tool_call_after_nudge_resets_budget() -> None:
    """被打回后真的调用了工具 → 那是干新活，预算清零。"""
    from agent.turn_stop_gates import _pre_verify_attempt

    agent = SimpleNamespace(
        _api_call_count=9, _pre_verify_nudges=2, _pre_verify_nudge_api_calls=8,
    )
    assert _pre_verify_attempt(agent, _messages_with_tool_after(2)) == 0  # 期望: 有工具执行即重置


def test_no_prior_nudge_budget_untouched() -> None:
    """还没有任何续跑提醒 → 计数原样，不因缺字段报错。"""
    from agent.turn_stop_gates import _pre_verify_attempt

    agent = SimpleNamespace(_api_call_count=1, _pre_verify_nudges=0)
    assert _pre_verify_attempt(agent, [{"role": "user", "content": "hi"}]) == 0
