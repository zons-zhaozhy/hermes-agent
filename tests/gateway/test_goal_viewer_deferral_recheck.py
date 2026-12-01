"""A viewer-driven deferral must not strand an active goal (2026-12-01 23:34, session local-810bde8c…):
the TUI had sent session.automation traffic within 30 s, so the post-turn hook deferred the goal
continuation to it and returned — with no re-check. The TUI never judged; the goal sat at 0/200
until the user typed again. Other sessions only recovered because their registration had gone
stale by the time the hook ran."""
from __future__ import annotations

import asyncio
from types import MethodType, SimpleNamespace

import pytest

from gateway import run_goals


@pytest.mark.asyncio
async def test_viewer_driven_deferral_schedules_a_recheck(monkeypatch):
    monkeypatch.setattr("gateway.session_viewer_automation.viewer_driven", lambda *a, **k: True)
    scheduled = []
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "call_later", lambda delay, fn, *a, **k: scheduled.append((delay, fn)) or "timer")
    calls = []
    runner = SimpleNamespace(
        _terminal_result_for_post_turn_hooks=lambda result: None,
        _final_text_for_post_turn_hooks=run_goals.GatewayGoalsMixin._final_text_for_post_turn_hooks,
        _log_viewer_driven_goal_deferral=_async_noop,
        _post_turn_goal_continuation=lambda **kw: calls.append(kw) or asyncio.sleep(0),
    )
    runner._schedule_viewer_deferral_recheck = MethodType(run_goals.GatewayGoalsMixin._schedule_viewer_deferral_recheck, runner)
    source = SimpleNamespace(chat_id="local-abc")
    await run_goals.GatewayGoalsMixin._run_post_turn_hooks(
        runner, agent_result={"final_response": "done"}, source=source, is_internal=False, event=None,
    )
    assert calls == [], "a fresh viewer still gets the deferral"
    assert len(scheduled) == 1, "but the gateway must come back and check on the goal"
    delay, _fn = scheduled[0]
    from gateway.session_viewer_automation import STALE_VIEWER_AUTOMATION_SECONDS
    assert delay > STALE_VIEWER_AUTOMATION_SECONDS


async def _async_noop(*a, **k):
    return None
