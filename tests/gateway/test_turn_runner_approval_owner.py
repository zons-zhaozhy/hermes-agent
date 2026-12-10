from types import SimpleNamespace

import pytest

from gateway import run_turn_runner


def test_turn_prepare_uses_the_shared_diagnostic_mute_rule():
    from gateway import run_turn_prepare

    assert callable(run_turn_prepare.diagnostic_turn_muted)


def test_explicit_approval_owner_is_used_without_another_session_read(monkeypatch):
    owner = object()
    monkeypatch.setattr(
        run_turn_runner,
        "resolve_approval_owner",
        lambda *_args: pytest.fail("constructor performed a second approval-owner lookup"),
    )

    turn = run_turn_runner.TurnRunner(
        SimpleNamespace(),
        SimpleNamespace(),
        approval_owner=owner,
    )

    assert turn._approval_owner is owner
