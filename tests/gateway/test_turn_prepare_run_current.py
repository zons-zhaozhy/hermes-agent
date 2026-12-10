"""Regression coverage for the gateway turn's current-generation predicate."""

from __future__ import annotations

from gateway.run import GatewayRunner


def test_untracked_run_stays_current() -> None:
    """A run without a generation still owns its work."""
    runner = object.__new__(GatewayRunner)

    assert runner._run_still_current_fn(None, None)() is True


def test_stale_generation_does_not_own_session() -> None:
    """The predicate delegates generation checks for a tracked session."""
    runner = object.__new__(GatewayRunner)
    calls: list[tuple[str, int]] = []

    def _is_session_run_current(session_key: str, run_generation: int) -> bool:
        calls.append((session_key, run_generation))
        return False

    runner._is_session_run_current = _is_session_run_current
    still_current = runner._run_still_current_fn("agent:main:test", 7)

    assert still_current() is False
    assert calls == [("agent:main:test", 7)]
