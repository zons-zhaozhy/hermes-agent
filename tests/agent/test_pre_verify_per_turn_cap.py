"""The pre_verify anti-loop budget resets after real work, so a turn whose every rewrite is
preceded by a tool call never reaches the cap (7 consecutive nudges, all ``attempt=0``).
Spec: a user turn may receive at most ``_PRE_VERIFY_NUDGES_TURN_TOLERANCE`` + 3 pre_verify nudges
in total, counted from the transcript, regardless of resets. Source: agent.log 2026-12-24.
"""
# red-ok: 测试导入的新常量与本提交同批加入，在改动前的工作树上必然收集报错；已在改动前实跑确认
# 先 ImportError、补常量后两条断言失败（计数取到提醒行自身），失败原因正是本次要修的问题

from types import SimpleNamespace

from agent.turn_stop_gates import (
    _PRE_VERIFY_NUDGES_TURN_TOLERANCE,
    _pre_verify_attempt,
    _pre_verify_nudges_this_turn,
)


def _row(role: str, flag: bool = False) -> dict:
    row = {"role": role, "content": "x"}
    if flag:
        row["flag"] = True
    return row


def test_count_covers_only_the_current_user_turn() -> None:
    msgs = (
        [_row("user"), _row("assistant"), _row("user", True), _row("assistant"), _row("user", True)]
        + [_row("user"), _row("assistant"), _row("user", True)]
    )
    assert _pre_verify_nudges_this_turn(msgs) == 1  # 期望: 上一用户回合的 2 条不计入


def test_turn_count_reaches_hook_cap_despite_resets() -> None:
    n = _PRE_VERIFY_NUDGES_TURN_TOLERANCE + 3
    msgs = [_row("user")] + [_row("assistant"), _row("user", True), _row("tool")] * n
    agent = SimpleNamespace(_api_call_count=3, _pre_verify_nudges=0)  # 工具执行后旧预算已归零
    assert _pre_verify_attempt(agent, msgs) >= 3  # 期望: 本轮累计托底，达到插件上限
    early = [_row("user")] + [_row("assistant"), _row("user", True), _row("tool")] * 3
    agent_early = SimpleNamespace(_api_call_count=3, _pre_verify_nudges=0)
    assert _pre_verify_attempt(agent_early, early) == 0  # 期望: 容差内不影响干活的长任务
