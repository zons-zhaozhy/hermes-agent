"""Timeout back-off scope in the plugin dispatcher.

A callback that overruns its budget is skipped for a window so a hung plugin cannot
stack threads. These tests pin who that window applies to: the session whose call timed
out, and only for as long as the timed-out worker is still running.
"""

import threading
import time

from hermes_cli.plugins import _PRE_TOOL_CALL_TIMEOUT_BLOCK_MESSAGE, PluginManager


def _manager_with_hanging_guard(monkeypatch, guard):
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.1)
    mgr = PluginManager()
    mgr._hook_timeout_suppression_seconds = 60.0
    mgr._hooks["pre_tool_call"] = [guard]
    return mgr


def test_timeout_backoff_does_not_freeze_other_sessions(monkeypatch):
    """One session's timed-out callback must not skip the same callback for every other
    session in the process: the back-off belongs to the session that hit the timeout.
    Before the fix a single timeout in one session made every session's tool calls fail
    closed for the whole suppression window."""
    hold = threading.Event()
    starts = []

    def guard(**kwargs):
        starts.append(kwargs.get("session_id"))
        if kwargs.get("session_id") == "session-a":
            hold.wait(timeout=10.0)

    mgr = _manager_with_hanging_guard(monkeypatch, guard)
    blocked = [{"action": "block", "message": _PRE_TOOL_CALL_TIMEOUT_BLOCK_MESSAGE}]

    assert mgr.invoke_hook(
        "pre_tool_call", tool_name="read_file", tool_call_id="a-1", session_id="session-a") == blocked
    assert mgr.invoke_hook(
        "pre_tool_call", tool_name="read_file", tool_call_id="a-2", session_id="session-a") == blocked
    assert starts == ["session-a"]  # the session that timed out keeps its back-off
    assert mgr.invoke_hook(
        "pre_tool_call", tool_name="read_file", tool_call_id="b-1", session_id="session-b") == []
    assert mgr.invoke_hook(
        "pre_tool_call", tool_name="read_file", tool_call_id="c-1", session_id="session-c") == []
    assert starts == ["session-a", "session-b", "session-c"]  # other sessions decide for themselves
    hold.set()


def test_timeout_backoff_ends_when_the_abandoned_worker_finishes(monkeypatch):
    """The back-off must not outlive its cause: once the worker that timed out finishes,
    the callback is responsive again and the next call runs instead of being skipped for
    the rest of the window."""
    hold = threading.Event()
    finished = threading.Event()
    starts = []

    def guard(**_kwargs):
        starts.append(1)
        if len(starts) == 1:
            hold.wait(timeout=10.0)
            finished.set()

    mgr = _manager_with_hanging_guard(monkeypatch, guard)
    blocked = [{"action": "block", "message": _PRE_TOOL_CALL_TIMEOUT_BLOCK_MESSAGE}]

    assert mgr.invoke_hook("pre_tool_call", tool_name="read_file", tool_call_id="call-a") == blocked
    assert mgr.invoke_hook("pre_tool_call", tool_name="read_file", tool_call_id="call-b") == blocked
    assert starts == [1]  # still backed off while the timed-out worker is alive
    hold.set()
    assert finished.wait(5.0)
    # The worker releases its bookkeeping right after the callback returns; poll for that
    # release instead of racing it. Without the fix no call is admitted within the window.
    for attempt in range(500):
        if mgr.invoke_hook(
                "pre_tool_call", tool_name="read_file", tool_call_id=f"call-c-{attempt}") == []:
            break
        time.sleep(0.01)
    assert starts == [1, 1]  # the recovered callback runs again without waiting out the window
