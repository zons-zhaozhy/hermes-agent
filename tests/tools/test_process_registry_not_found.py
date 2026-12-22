"""process_manage: an unknown process ID reports the processes the caller can see.

Request dumps from this deployment (30 days) show 68 ``No process with ID`` results where
the model typed a plausible-looking ``proc_xxxxxxxxxxxx`` instead of copying one from a
``terminal(background=true)`` result; the bare rejection gave it nothing to correct with.

The listing must keep the access invariant of ``tools/process_registry_access.py``: a
process that belongs to another conversation is indistinguishable from a missing one, so
the rejection names only what ``action='list'`` would show this very caller.
"""

import json

import pytest

import approval.context as ac
from tools import process_manage_tool as pm
from terminal_backends import process_registry as pr
from terminal_backends.process_registry import ProcessRegistry


@pytest.fixture()
def reg(monkeypatch):
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    registry = ProcessRegistry()
    monkeypatch.setattr(pr, "process_registry", registry)
    monkeypatch.setattr(pm, "process_registry", registry)
    monkeypatch.setattr(ac, "get_current_session_key", lambda default="": "key-a")
    return registry


def _call(monkeypatch, action, task_id, session_key="key-a", session_id="proc_000000000000", **args):
    monkeypatch.setattr(ac, "get_current_session_key", lambda default="": session_key)
    return json.loads(pm._handle_process({"action": action, "session_id": session_id, **args}, task_id=task_id))


def _running(reg, command="echo one"):
    sess = reg._new_session(command, "task-a", "task-a", "key-a", "/tmp")
    reg._running[sess.id] = sess
    return sess


class TestNotFoundListsOwnProcesses:
    def test_unknown_id_lists_the_callers_processes(self, reg, monkeypatch):
        real = _running(reg)
        out = _call(monkeypatch, "poll", "task-a")
        assert out["status"] == "not_found"
        assert out["error"] == "No process with ID proc_000000000000"
        assert [p["session_id"] for p in out["known_processes"]] == [real.id]
        assert out["known_processes"][0]["status"] == "running"
        assert out["known_processes"][0]["command"] == "echo one"
        assert "action='list'" in out["hint"]
        assert "never from memory" in out["hint"]

    def test_no_visible_process_says_how_to_start_one(self, reg, monkeypatch):
        out = _call(monkeypatch, "wait", "task-a")
        assert "known_processes" not in out
        assert "terminal(background=true)" in out["hint"]

    def test_foreign_process_is_not_listed(self, reg, monkeypatch):
        _running(reg, command="echo secret-out")
        foreign = _call(monkeypatch, "poll", "task-b", session_key="key-b")
        assert "known_processes" not in foreign
        assert "secret-out" not in json.dumps(foreign)

    def test_same_rejection_for_every_session_action(self, reg, monkeypatch):
        _running(reg)
        outs = [_call(monkeypatch, action, "task-a") for action in ("poll", "log", "wait", "kill")]
        assert [o["known_processes"] for o in outs] == [outs[0]["known_processes"]] * 4
