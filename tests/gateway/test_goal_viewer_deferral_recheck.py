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


def _runner(monkeypatch, *, viewer_active, calls):
    from gateway import run_goals as rg

    async def _noop(*a, **k):
        return None

    class _Store:
        async def get_or_create_session(self, source, touch_activity=False):
            return SimpleNamespace(session_id=source.chat_id)

    class _Goals:
        def __init__(self, session_id=None, **k):
            pass

        def is_active(self):
            return True

    runner = SimpleNamespace(
        _terminal_result_for_post_turn_hooks=lambda result: None,
        _final_text_for_post_turn_hooks=rg.GatewayGoalsMixin._final_text_for_post_turn_hooks,
        _log_viewer_driven_goal_deferral=_noop,
        async_session_store=_Store(),
        _post_turn_goal_continuation=lambda **kw: calls.append(kw) or asyncio.sleep(0),
    )
    runner._schedule_viewer_deferral_recheck = MethodType(
        rg.GatewayGoalsMixin._schedule_viewer_deferral_recheck, runner)
    monkeypatch.setattr("gateway.session_viewer_automation.viewer_driven", lambda *a, **k: viewer_active[0])
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda runner: None)
    monkeypatch.setattr("hermes_cli.goals.GoalManager", _Goals)
    return runner


async def _arm_recheck(monkeypatch, runner):
    """Run the post-turn hook under a fresh viewer and hand back the armed timer callback."""
    scheduled = []
    monkeypatch.setattr(asyncio.get_running_loop(), "call_later",
                        lambda delay, fn, *a, **k: scheduled.append(fn) or "timer")
    await run_goals.GatewayGoalsMixin._run_post_turn_hooks(
        runner, agent_result={"final_response": "done"}, source=SimpleNamespace(chat_id="local-abc"),
        is_internal=False, event=None,
    )
    assert len(scheduled) == 1
    return scheduled[0]


@pytest.mark.asyncio
async def test_recheck_resumes_the_goal_once_the_viewer_went_quiet(monkeypatch):
    calls = []
    viewer_active = [True]
    runner = _runner(monkeypatch, viewer_active=viewer_active, calls=calls)
    fire = await _arm_recheck(monkeypatch, runner)
    assert calls == []  # deferred at hook time
    viewer_active[0] = False  # the TUI never judged; 35 s later its registration is stale
    await fire()
    assert len(calls) == 1 and calls[0]["final_response"] == "done"
    assert calls[0]["source"].chat_id == "local-abc"


@pytest.mark.asyncio
async def test_recheck_leaves_a_still_driving_viewer_alone(monkeypatch):
    calls = []
    runner = _runner(monkeypatch, viewer_active=[True], calls=calls)
    fire = await _arm_recheck(monkeypatch, runner)
    await fire()
    assert calls == []  # viewer still sending session.automation: nothing is enqueued
