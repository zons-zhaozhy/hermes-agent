"""turn_stop_gates 续跑预算「生产力重置」回归测试。

事故形态（2026-12-23 停轮根因④）：_pre_verify_nudges 按次计数，续跑提醒每发
一次消耗一格，模型干了活也照样消耗——强制续跑 3 次后核心放行收轮，长任务必然
「做完一段就停」，用户只能反复发「继续」（12 月实测 165 次催促）。防死循环的
本意是拦「连续空转」：模型在上次提醒之后又做过实际工作，说明续跑是生产性的，
不应消耗预算。

2026-12-23 15:42 修正：初版把「模型调用数前进」当作「做了新工作」，而重写一次
回复本身就是一次模型调用，于是每次提醒后条件都成立、预算被永远清零，
`attempt >= 3` 的上限失效（agent.log 5 分钟内 6 次强制续跑全是 attempt=0，
同一结论在用户屏幕上刷了六遍）。判据改为：上次提醒之后出现过工具结果消息。
"""

from __future__ import annotations

from types import SimpleNamespace


def _attempt(api_calls: int, nudges: int, recorded: int, messages=None) -> int:
    # import 在测试体内：保证在未含实现的 HEAD 上红在断言层而非收集层（red_proof 契约）
    from agent.turn_stop_gates import _pre_verify_attempt

    return _pre_verify_attempt(SimpleNamespace(
        _api_call_count=api_calls,
        _pre_verify_nudges=nudges,
        _pre_verify_nudge_api_calls=recorded,
    ), messages)


_NUDGE = {"role": "user", "content": "[finish_guard] 续跑提醒", "flag": True}


def test_productive_progress_resets_budget() -> None:
    """上次提醒后又跑过工具（干了活）→ 预算清零。"""
    msgs = [
        {"role": "user", "content": "看看这个仓库"},
        _NUDGE,
        {"role": "assistant", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "content": "ok"},
    ]
    assert _attempt(api_calls=9, nudges=2, recorded=3, messages=msgs) == 0


def test_rewrite_without_tool_keeps_budget() -> None:
    """上次提醒后只重写了一段文字（模型调用数前进但无工具执行）→ 预算保留。"""
    msgs = [
        {"role": "user", "content": "看看这个仓库"},
        _NUDGE,
        {"role": "assistant", "content": "重说一遍同一结论…"},
    ]
    assert _attempt(api_calls=9, nudges=2, recorded=3, messages=msgs) == 2


def test_unproductive_keeps_budget() -> None:
    """上次提醒后没有新的模型调用（纯空转）→ 预算保留。"""
    assert _attempt(api_calls=3, nudges=2, recorded=3) == 2  # 期望: 空转继续计数


def test_first_stop_untouched() -> None:
    """从未发过提醒的回合 → 计数原样（0），不因缺属性报错。"""
    from agent.turn_stop_gates import _pre_verify_attempt

    assert _pre_verify_attempt(
        SimpleNamespace(_api_call_count=1, _pre_verify_nudges=0)
    ) == 0  # 期望: 未提醒不重置也不报错
