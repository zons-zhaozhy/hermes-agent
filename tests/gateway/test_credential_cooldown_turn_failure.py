"""A credential pool cooling down after a rate limit must not hold the session.

The bot loop guard holds a session after ``auth_permanent``/``auth``/``billing`` failures: no
retry can fix those until someone fixes the account. A pool whose keys are all cooling is the
opposite — the keys are valid and the wait is bounded — so the turn reports a transient rate
limit and the next message starts a turn again.
"""

import pytest

from gateway.config import Platform
from gateway.run_turn_runner import _resolution_failure_reply


def _cooling_pool_error() -> Exception:
    """The AuthError the resolver raises when every pooled key is cooling.

    Contract:
        Preconditions: none.
        Postconditions: returns an AuthError carrying a bounded wait and ``retryable=True``.
    """
    from hermes_cli.auth import AuthError

    return AuthError("named custom provider 'zai' has credentials, but every one is cooling; "
                     "the earliest recovers in about 120s", provider="zai", code="credential_pool_cooldown",
                     retryable=True, retry_after=120.0)


@pytest.mark.parametrize("platform", [Platform.LOCAL, Platform.TELEGRAM])
def test_cooling_credential_pool_is_a_transient_rate_limit(platform):
    """Bounded wait + valid keys → ``rate_limit`` and retryable, on every platform."""
    text, reason, retryable = _resolution_failure_reply(_cooling_pool_error(), platform)

    assert (reason, retryable) == ("rate_limit", True)
    assert "cooling" in text and "120" in text


@pytest.mark.parametrize("platform", [Platform.LOCAL, Platform.TELEGRAM])
def test_missing_key_stays_a_permanent_auth_failure(platform):
    """No wait information → the terminal verdict is unchanged (the guard keeps holding)."""
    from hermes_cli.auth import AuthError

    exc = AuthError("named custom provider 'zai' has no selectable API key", provider="zai",
                    code="missing_api_key")
    _text, reason, retryable = _resolution_failure_reply(exc, platform)

    assert reason == "auth_permanent"
    assert not retryable


def test_bot_loop_guard_does_not_hold_on_a_transient_rate_limit():
    """The guard's holding set must not contain the transient reason the runner now reports."""
    from agent.error_classifier import FailoverReason
    from gateway.bot_loop_guard import _HOLDING_FAILURE_REASONS

    assert FailoverReason.rate_limit.value not in _HOLDING_FAILURE_REASONS
