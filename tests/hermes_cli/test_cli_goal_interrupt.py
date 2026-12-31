"""Tests for CLI goal-continuation interrupt handling.

Covers:
- Ctrl+C during a /goal turn auto-pauses the goal (no more continuations).
- Empty/whitespace-only responses skip the judge (no phantom continuations).
- Clean response without interrupt still drives the judge + enqueues.

These tests exercise ``_maybe_continue_goal_after_turn`` directly on a
minimal ``HermesCLI`` stub (pattern used elsewhere in tests/cli).
"""

from __future__ import annotations

import queue
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ──────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────

@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME so SessionDB.state_meta writes stay hermetic."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    # Bust the goal module's DB cache so it re-resolves HERMES_HOME each test.
    from hermes_cli.goals import manager as goals
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()

def _make_cli_with_goal(session_id: str, goal_text: str = "build a thing"):
    """Build a minimal HermesCLI stub with an active goal wired in."""
    from cli import HermesCLI
    from hermes_cli.goals import GoalManager

    cli = HermesCLI.__new__(HermesCLI)
    # State the hook + helpers touch directly.
    cli._pending_input = queue.Queue()
    cli._last_turn_interrupted = False
    cli.conversation_history = []
    # `_get_goal_manager()` reads `self.session_id` directly, not
    # `self.agent.session_id`. Match the production lookup.
    cli.session_id = session_id
    cli.agent = MagicMock()
    cli.agent.session_id = session_id

    mgr = GoalManager(session_id=session_id, default_max_turns=5)
    mgr.set(goal_text)
    cli._goal_manager = mgr
    return cli, mgr

# ──────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────

class TestInterruptAutoPause:

    def test_interrupted_turn_is_resumable(self, hermes_home):
        """After auto-pause from Ctrl+C, /goal resume puts it back to active."""
        sid = f"sid-resume-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = True
        cli.conversation_history = [
            {"role": "assistant", "content": "partial"},
        ]
        with patch("hermes_cli.goals.manager.judge_goal"):
            cli._maybe_continue_goal_after_turn()
        assert mgr.state.status == "paused"

        mgr.resume()
        assert mgr.state.status == "active"

class TestHealthyTurnStillRuns:
    def test_clean_response_enqueues_continuation_when_judge_says_continue(
        self, hermes_home,
    ):
        """Sanity check: the hook still works in the happy path."""
        sid = f"sid-healthy-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = False
        cli.conversation_history = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "did some work, more to do"},
        ]

        # Force the judge to say "continue" without touching the network.
        with patch(
            "hermes_cli.goals.manager.judge_goal",
            return_value=("continue", "needs more steps", False, None, False),
        ):
            cli._maybe_continue_goal_after_turn()

        # Continuation prompt must be queued.
        assert not cli._pending_input.empty()
        queued = cli._pending_input.get_nowait()
        assert "Continuing toward your standing goal" in queued
        assert mgr.state.status == "active"

    def test_clean_response_marks_done_when_judge_says_done(self, hermes_home):
        sid = f"sid-done-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = False
        cli.conversation_history = [
            {"role": "assistant", "content": "all finished, here's the result"},
        ]

        with patch(
            "hermes_cli.goals.manager.judge_goal",
            return_value=("done", "goal satisfied", False, None, False),
        ):
            cli._maybe_continue_goal_after_turn()

        assert cli._pending_input.empty()
        assert mgr.state.status == "done"


class TestInterruptSource:
    """Only a USER cancellation pauses; a Hermes-side cancellation is judged, not paused."""

    def test_background_review_supersede_is_judged_not_paused(self, hermes_home):
        """A fork-preemption exit reason must not read as the user abandoning the goal."""
        sid = f"sid-bgsupersede-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = True
        cli._last_turn_interrupt_reason = (
            "interrupted_during_api_call(background_review_superseded)"
        )
        cli.conversation_history = [
            {"role": "assistant", "content": "did some work, more to do"},
        ]
        with patch(
            "hermes_cli.goals.manager.judge_goal",
            return_value=("continue", "needs more steps", False, None, False),
        ):
            cli._maybe_continue_goal_after_turn()

        state = mgr.state
        assert state is not None
        assert state.status == "active"  # 期望: 系统侧取消不暂停 goal
        assert state.paused_reason is None  # 期望: 不留 Ctrl+C 暂停原因

    def test_user_interrupt_still_pauses(self, hermes_home):
        """Ctrl+C keeps the historical auto-pause."""
        sid = f"sid-usercc-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = True
        cli._last_turn_interrupt_reason = "interrupted_by_user"
        cli.conversation_history = [{"role": "assistant", "content": "partial"}]

        with patch("hermes_cli.goals.manager.judge_goal"):
            cli._maybe_continue_goal_after_turn()

        state = mgr.state
        assert state is not None
        assert state.status == "paused"  # 期望: 用户中断仍暂停

    def test_user_message_handover_is_judged_not_paused(self, hermes_home):
        """A message that preempted the turn hands control over; the goal keeps going."""
        sid = f"sid-handover-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = True
        cli._last_turn_interrupt_reason = "interrupted_by_user"
        cli._last_turn_interrupt_message = "客户表里机构是空？"
        cli.conversation_history = [
            {"role": "assistant", "content": "did some work, more to do"},
        ]
        with patch(
            "hermes_cli.goals.manager.judge_goal",
            return_value=("continue", "needs more steps", False, None, False),
        ):
            cli._maybe_continue_goal_after_turn()

        state = mgr.state
        assert state is not None
        assert state.status == "active"  # 期望: 用户插话接管不暂停 goal

    def test_bare_ctrl_c_without_message_still_pauses(self, hermes_home):
        """A bare Ctrl+C (no preempting message) keeps the auto-pause."""
        sid = f"sid-barecc-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = True
        cli._last_turn_interrupt_reason = "interrupted_by_user"
        cli._last_turn_interrupt_message = None
        cli.conversation_history = [{"role": "assistant", "content": "partial"}]
        with patch("hermes_cli.goals.manager.judge_goal"):
            cli._maybe_continue_goal_after_turn()

        state = mgr.state
        assert state is not None
        assert state.status == "paused"  # 期望: 裸 Ctrl+C 仍暂停


class TestMirrorResyncOnExternalWrite:
    """Another writer moved state_meta; the CLI's frozen mirror must resync
    before the active check so a done/cleared goal stops the loop and the dock."""

    def test_cleared_by_another_writer_stops_judging_and_repaints(self, hermes_home):
        sid = f"sid-resync-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        from hermes_cli.goals import clear_goal
        clear_goal(sid)  # out-of-band write: DB row changes, the mirror does not
        assert mgr.state is not None and mgr.state.status == "active"  # 期望: 镜像仍冻结在 active
        with patch("hermes_cli.goals.manager.judge_goal") as judge:
            cli._maybe_continue_goal_after_turn()
        assert not judge.called  # 期望: 库已 cleared，不再评估
        assert not mgr.has_goal()  # 期望: 镜像从库重读，dock 行消失

    def test_done_by_another_writer_stops_judging(self, hermes_home):
        sid = f"sid-resync-done-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        from hermes_cli.goals import GoalManager, save_goal
        other = GoalManager(session_id=mgr.session_id, default_max_turns=5)
        assert other.state is not None
        other.state.status = "done"
        save_goal(mgr.session_id, other.state)  # a distinct object, like another process
        with patch("hermes_cli.goals.manager.judge_goal") as judge:
            cli._maybe_continue_goal_after_turn()
        assert not judge.called  # 期望: goal 已 done，不再评估
        assert mgr.state is not None and mgr.state.status == "done"  # 期望: 镜像同步为 done（dock 不再显示 active）

    def test_resumed_by_another_writer_reactivates_mirror(self, hermes_home):
        """done→active drift: another surface resumed the goal; the mirror must see it."""
        sid = f"sid-resync-resume-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli.conversation_history = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "did some work, more to do"},
        ]
        from hermes_cli.goals import GoalManager, save_goal
        other = GoalManager(session_id=mgr.session_id, default_max_turns=5)
        assert other.state is not None
        other.state.status = "done"
        save_goal(mgr.session_id, other.state)
        mgr.refresh()  # the CLI saw the judge's done first — mirror is now done
        assert mgr.state is not None and mgr.state.status == "done"
        other2 = GoalManager(session_id=mgr.session_id, default_max_turns=5)
        assert other2.state is not None
        other2.state.status = "active"  # a TUI-side /goal resume
        save_goal(mgr.session_id, other2.state)
        with patch(
            "hermes_cli.goals.manager.judge_goal",
            return_value=("continue", "resumed", False, None, False),
        ) as judge:
            cli._maybe_continue_goal_after_turn()
        assert judge.called  # 期望: 恢复 active 后继续评估
        assert mgr.is_active()  # 期望: 镜像看到恢复后的 active，dock 行重现


class TestPostTurnHookFailureIsVisible:
    """A continuation hook that raises leaves an active goal with no driver. The failure must reach
    the error log and the screen, not a debug line: one swallowed ``TypeError`` kept every gateway
    session's goal loop dead for seventeen days with nothing on screen."""

    @staticmethod
    def _cli_whose_goal_hook_raises():
        from cli import HermesCLI

        cli = HermesCLI.__new__(HermesCLI)
        def _noop(*_args, **_kwargs):
            return None

        for name in (
            "_sync_program_status", "_sync_program_resume", "_pet_react_turn_end", "_turn_summary_emit",
            "_drain_interrupt_queue_to_pending_input", "_maybe_complete_loop_tick_after_turn",
            "_drain_process_notifications",
        ):
            setattr(cli, name, _noop)
        cli._app = MagicMock()
        cli._pending_tool_info = {}
        cli._agent_running = cli._pet_reasoning = False
        cli._spinner_text = cli._last_scrollback_tool = ""
        cli._tool_start_time = 0.0
        cli._interactive_turn = False
        cli._last_turn_interrupted = False
        cli._voice_mode = False

        def broken_hook():
            raise TypeError("GatewayGoalManager.evaluate_after_turn() got an unexpected keyword argument")

        cli._maybe_continue_goal_after_turn = broken_hook
        return cli

    def test_error_log_and_screen_line(self, caplog):
        import logging as _logging
        cli = self._cli_whose_goal_hook_raises()
        with patch("cli._cprint") as cprint, caplog.at_level(_logging.ERROR):
            cli._tui_after_turn()

        errors = [r for r in caplog.records if r.levelno >= _logging.ERROR and "goal continuation" in r.getMessage()]
        assert errors, [r.getMessage() for r in caplog.records]
        assert "unexpected keyword argument" in str(errors[0].exc_info[1])
        shown = " ".join(str(call.args[0]) for call in cprint.call_args_list)
        assert "goal continuation" in shown and "unexpected keyword argument" in shown

    def test_a_healthy_hook_prints_no_failure(self, caplog):
        import logging as _logging
        cli = self._cli_whose_goal_hook_raises()
        calls = []
        cli._maybe_continue_goal_after_turn = lambda: calls.append(1)
        with patch("cli._cprint") as cprint, caplog.at_level(_logging.ERROR):
            cli._tui_after_turn()

        assert calls == [1]
        assert not [r for r in caplog.records if r.levelno >= _logging.ERROR]
        assert not any("goal continuation" in str(call.args[0]) for call in cprint.call_args_list)

def _settle(cli, result):
    """The real end-of-turn step: ``chat()`` reads the agent's result into the flags the hooks use."""
    from types import SimpleNamespace
    cli._chat_resolve_interrupt(SimpleNamespace(result=result), MagicMock(), None, "")


_CUT = {"completed": False, "partial": True}
_SUMMARY = {"completed": False, "partial": False, "failed": False, "interrupted": False,
            "final_response": "did 3 of 5", "turn_exit_reason": "max_iterations_reached(3/3)"}


class TestTurnResultDecidesWhatIsJudged:

    @pytest.mark.parametrize("result,judged", [
        ({**_CUT, "final_response": "half a sen", "error": "Response remained truncated"}, False),
        ({**_CUT, "final_response": "half a sen", "error": None, "interrupted": False}, False),
        ({"completed": False, "failed": True, "final_response": "refused", "error": "refused"}, False),
        (None, False),
        (_SUMMARY, True),
        ({"completed": True, "failed": False, "final_response": "did some work"}, True),
    ], ids=["cut-off", "server-ended", "failed", "no-result", "iteration-summary", "reply"])
    def test_goal_and_loop_judge_only_a_real_reply(self, hermes_home, result, judged):
        """A cut-off turn (no ``failed`` key) was judged as an answer and queued another paid turn."""
        cli, mgr = _make_cli_with_goal(f"sid-outcome-{uuid.uuid4().hex}")
        cli.conversation_history = [{"role": "assistant", "content": "text on screen"}]
        _settle(cli, result)
        with patch("hermes_cli.goals.manager.judge_goal", return_value=("continue", "more", False, None, False)) as judge:
            cli._maybe_continue_goal_after_turn()
        assert judge.called is judged
        assert cli._pending_input.empty() is not judged
        assert mgr.state.status == "active" and mgr.state.turns_used == int(judged)

        loop = MagicMock()
        loop.complete_tick.return_value = {"status": "active", "message": "shown"}
        cli._get_loop_manager = lambda: loop
        cli._maybe_complete_loop_tick_after_turn()
        loop.complete_tick.assert_called_once_with("text on screen" if judged else "")

    def test_user_interrupt_still_pauses(self, hermes_home):
        cli, mgr = _make_cli_with_goal(f"sid-stop-{uuid.uuid4().hex}")
        cli.conversation_history = [{"role": "assistant", "content": "half"}]
        _settle(cli, {**_CUT, "interrupted": True, "final_response": "half"})
        with patch("hermes_cli.goals.manager.judge_goal") as judge:
            cli._maybe_continue_goal_after_turn()
        judge.assert_not_called()
        assert mgr.state.status == "paused" and cli._pending_input.empty()


class TestBlockerVerifyTurnEnds:

    @pytest.mark.parametrize("ending", ["interrupted", "failed", "empty"])
    def test_a_verify_turn_that_does_not_report_is_a_failed_check_and_rearms(self, hermes_home, ending):
        """The CLI skips judging an interrupted, failed or empty turn; for a queued blocker verify turn
        that must still settle the check (one failed check, next one scheduled), not leave it pending."""
        sid = f"sid-verify-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        with patch("hermes_cli.goals.manager.judge_goal", return_value=("needs_external", "sign in", False, None, False)):
            mgr.evaluate_after_turn("Please sign in.")
        mgr.state.next_blocker_check_at = 1.0
        assert mgr.start_blocker_verify()["should_continue"] is True
        # A pending process exit is not the next human reply. It must not preempt this probe.
        from agent.completion_notices.rendering import ProcessNotificationBatch
        cli._pending_input.put(ProcessNotificationBatch((({"type": "completion"}, "finished"),)))
        cli._last_turn_interrupted = ending == "interrupted"
        cli._last_turn_failed = ending == "failed"
        cli.conversation_history = [{"role": "assistant", "content": "" if ending == "empty" else "partial"}]
        with patch("hermes_cli.goals.manager.judge_goal") as judge:
            cli._maybe_continue_goal_after_turn(verify_at=mgr.state.next_blocker_check_at)
        judge.assert_not_called()
        from hermes_cli.goals import GoalManager
        state = GoalManager(session_id=sid).state
        assert not state.blocker_verify_pending and state.blocker_checks == 1
        assert state.next_blocker_check_at > 0 and state.paused_reason.startswith("waiting on you: ")
