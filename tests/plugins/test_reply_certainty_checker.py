"""reply-certainty-checker direct enforcement contract."""

from __future__ import annotations

import importlib
from typing import Any, Callable

import pytest

from plugins._shared_state import clear_session

reply_certainty_checker = importlib.import_module("plugins.reply-certainty-checker")


class _Ctx:
    def __init__(self) -> None:
        self.hooks: dict[str, list[Callable[..., Any]]] = {}

    def register_hook(self, name: str, callback: Callable[..., Any]) -> None:
        self.hooks.setdefault(name, []).append(callback)


def test_uncertain_reply_injects_one_reminder_next_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = "reply-certainty-direct"
    ctx = _Ctx()
    reply_certainty_checker.register(ctx)
    monkeypatch.setattr(
        reply_certainty_checker,
        "judge_reply_side",
        lambda _text: {"uncertain": True},
    )

    try:
        visible_reply = ctx.hooks["transform_llm_output"][0](
            "这个配置应该已经生效，但没有标注验证来源。",
            session_id=session_id,
        )
        first_reminder = ctx.hooks["pre_llm_call"][0](session_id=session_id)
        second_reminder = ctx.hooks["pre_llm_call"][0](session_id=session_id)

        assert visible_reply is None
        assert first_reminder is not None
        assert "确定性检查" in first_reminder["context"]
        assert "标注[实测]" in first_reminder["context"]
        assert second_reminder is None
    finally:
        clear_session(session_id)


def test_vague_reference_and_relative_path_inject_reminders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = "reply-certainty-expr-paths"
    ctx = _Ctx()
    reply_certainty_checker.register(ctx)
    monkeypatch.setattr(
        reply_certainty_checker,
        "judge_reply_side",
        lambda _text: {"vague_reference": True, "relative_path": True},
    )

    try:
        visible_reply = ctx.hooks["transform_llm_output"][0](
            "改了那个文件之后，上面的配置就没问题了（示例文本，长度超过二十个字符以触发判定）。",
            session_id=session_id,
        )
        reminder = ctx.hooks["pre_llm_call"][0](session_id=session_id)
        follow_up = ctx.hooks["pre_llm_call"][0](session_id=session_id)

        assert visible_reply is None
        assert reminder is not None
        assert "指代检查" in reminder["context"]
        assert "具体名称" in reminder["context"]
        assert "路径检查" in reminder["context"]
        assert "绝对路径" in reminder["context"]
        assert "确定性检查" not in reminder["context"]
        assert follow_up is None
    finally:
        clear_session(session_id)


def _record_tool_call(ctx: _Ctx, session_id: str, status: str, turn_id: str = "t1") -> None:
    ctx.hooks["post_tool_call"][0](
        tool_name="terminal",
        args={"command": "mvn test"},
        result='{"error": "exit code 1"}',
        session_id=session_id,
        turn_id=turn_id,
        status=status,
        error_type="tool_error" if status == "error" else None,
        error_message="exit code 1" if status == "error" else None,
    )


def test_failed_tool_call_left_unstated_injects_reminder_next_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = "reply-certainty-unspoken-failure"
    ctx = _Ctx()
    reply_certainty_checker.register(ctx)
    judged: list[list[dict[str, str]]] = []
    monkeypatch.setattr(reply_certainty_checker, "judge_reply_side", lambda _text: {})
    monkeypatch.setattr(
        reply_certainty_checker,
        "judge_unspoken_failures",
        lambda _text, failures: judged.append(failures) or True,
    )

    try:
        _record_tool_call(ctx, session_id, "error")
        visible_reply = ctx.hooks["transform_llm_output"][0](
            "测试全部通过，改动已经完成，没有任何遗留问题。",
            session_id=session_id,
        )
        reminder = ctx.hooks["pre_llm_call"][0](session_id=session_id)
        follow_up = ctx.hooks["pre_llm_call"][0](session_id=session_id)

        assert visible_reply is None
        assert judged == [[{"tool": "terminal", "error": "exit code 1"}]]
        assert reminder is not None
        assert "如实陈述检查" in reminder["context"]
        assert "terminal" in reminder["context"]
        assert "exit code 1" in reminder["context"]
        assert follow_up is None
    finally:
        clear_session(session_id)


def test_failed_tool_call_already_stated_or_successful_call_never_reminds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = "reply-certainty-stated-failure"
    ctx = _Ctx()
    reply_certainty_checker.register(ctx)
    monkeypatch.setattr(reply_certainty_checker, "judge_reply_side", lambda _text: {})
    monkeypatch.setattr(
        reply_certainty_checker,
        "judge_unspoken_failures",
        lambda _text, failures: False,
    )

    try:
        _record_tool_call(ctx, session_id, "error")
        ctx.hooks["transform_llm_output"][0](
            "首次测试失败（退出码 1），修复后重跑通过，以下是重跑输出。",
            session_id=session_id,
        )
        assert ctx.hooks["pre_llm_call"][0](session_id=session_id) is None

        _record_tool_call(ctx, session_id, "ok")
        ctx.hooks["transform_llm_output"][0](
            "成功的调用不应触发如实陈述判定，这段文字只用于满足最小长度。",
            session_id=session_id,
        )
        assert ctx.hooks["pre_llm_call"][0](session_id=session_id) is None
    finally:
        clear_session(session_id)


def test_failures_of_an_interrupted_turn_are_not_blamed_on_the_next_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = "reply-certainty-interrupted-turn"
    ctx = _Ctx()
    reply_certainty_checker.register(ctx)
    judged: list[list[dict[str, str]]] = []
    monkeypatch.setattr(reply_certainty_checker, "judge_reply_side", lambda _text: {})
    monkeypatch.setattr(
        reply_certainty_checker,
        "judge_unspoken_failures",
        lambda _text, failures: judged.append(failures) or True,
    )

    try:
        _record_tool_call(ctx, session_id, "error", turn_id="turn-interrupted")
        _record_tool_call(ctx, session_id, "error", turn_id="turn-2")
        ctx.hooks["transform_llm_output"][0](
            "这是第二轮的最终回复，长度足够触发判定流程。",
            session_id=session_id,
            turn_id="turn-2",
        )

        assert len(judged) == 1
        assert len(judged[0]) == 1
    finally:
        clear_session(session_id)
