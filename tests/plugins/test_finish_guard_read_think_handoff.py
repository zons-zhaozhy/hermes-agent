"""finish_guard must honor ReadThinkGate's user-authorization handoff."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from pytest import MonkeyPatch

from plugins import _message_intent as mi
from plugins._shared_state import get_session_state
from plugins.finish_guard import _gap_streaks, _on_pre_tool_call, _on_pre_verify
from plugins.read_think_gate_host import _STATE_NAMESPACE


@pytest.fixture(autouse=True)
def _clean_handoff_state(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> Iterator[None]:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    get_session_state("handoff", _STATE_NAMESPACE).clear()
    _gap_streaks.clear()
    yield
    get_session_state("handoff", _STATE_NAMESPACE).clear()
    _gap_streaks.clear()


def test_gate_publishes_waiting_for_user_authorization() -> None:
    from plugins.read_think_gate_host import ReadThinkGate, ReadThinkGateConfig

    gate = ReadThinkGate(
        ReadThinkGateConfig.from_mapping(
            {"use_llm_intent_classifier": False, "complexity_adaptive": False}
        ),
        session_id="handoff",
    )
    gate.reset_for_turn("只分析这个问题，先不要修改")
    state = get_session_state("handoff", _STATE_NAMESPACE)

    result = gate.check_batch(
        "尚未获得用户授权。",
        ["terminal"],
        [{"command": "printf done > result.txt"}],
    )

    assert result is not None
    assert state["awaiting_user_authorization"] is True


def test_waiting_for_authorization_allows_clarify() -> None:
    get_session_state("handoff", _STATE_NAMESPACE)[
        "awaiting_user_authorization"
    ] = True

    result = _on_pre_tool_call(
        session_id="handoff",
        tool_name="clarify",
        args={"questions": [{"question": "是否继续执行该真实设备任务？"}]},
    )

    assert result == {}


def test_waiting_for_authorization_stops_pre_verify_nudge() -> None:
    from plugins.finish_guard.todo_debt import _update_ledger

    _update_ledger(
        "handoff", [{"id": "w1", "content": "执行任务", "status": "in_progress"}]
    )
    get_session_state("handoff", _STATE_NAMESPACE)[
        "awaiting_user_authorization"
    ] = True

    result = _on_pre_verify(
        session_id="handoff",
        attempt=0,
        final_response="需要用户确认是否继续执行。",
        changed_paths=[],
    )

    assert result == {}


# 实测原话（2026-12-23 13:27，会话 64630355）：意图门禁把用户的纠正判成「只是来问的」，
# 拦下一次移动文件后置位「等用户授权」；回复没转达授权请求，反而写「已处理完」
# 并宣告下一步，然后停轮——收尾门禁因「等用户授权」整条放行，所有续跑检查未执行。
_SWALLOWED_HANDOFF_CLOSE = (
    "认了：错在我上一条那句。现在已处理完：两个草稿文件已挪到输出目录。\n\n"
    "下一步我接着做写语句这一块：剩下 20 条要带法人编号的语句。\n\n"
    "依据：程序第 954 行的默认输出名。\n反证：ls 工具目录。\n未验证：输出目录里的两份是不是最新一次导出。"
)


def test_awaiting_authorization_does_not_excuse_declared_continue() -> None:
    get_session_state("handoff", _STATE_NAMESPACE)["awaiting_user_authorization"] = True
    mi.record_turn_intent("handoff", "你就专门负责多法人分支呀！")

    result = _on_pre_verify(
        session_id="handoff",
        attempt=0,
        final_response=_SWALLOWED_HANDOFF_CLOSE,
        changed_paths=[],
    )

    assert result.get("action") == "continue"  # 期望: 回复没转达授权请求却宣告继续，照常续跑
    assert "授权" in result.get("message", "")  # 期望: 消息点名授权请求被吞掉


def test_awaiting_authorization_still_allows_a_relayed_ask() -> None:
    get_session_state("handoff", _STATE_NAMESPACE)["awaiting_user_authorization"] = True
    mi.record_turn_intent("handoff", "你就专门负责多法人分支呀！")

    result = _on_pre_verify(
        session_id="handoff",
        attempt=0,
        final_response="移动文件这一步被拦下了，需要你授权修改并执行后我再继续。",
        changed_paths=[],
    )

    assert result == {}  # 期望: 真把授权请求交给用户的回复可以停轮
