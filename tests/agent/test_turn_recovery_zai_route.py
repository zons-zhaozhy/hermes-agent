"""Regression: Z.AI Coding 429 handling must run before eager fallback."""

from types import SimpleNamespace

from agent.error_classifier import classify_api_error
from agent.turn_recovery import route_classified_error
from agent.turn_retry_state import TurnRetryState


class _RateLimitError(Exception):
    status_code = 429
    body = {
        "error": {
            "code": "1302",
            "message": "rate limited",
        }
    }


def test_zai_coding_rate_limit_retries_before_eager_fallback():
    agent = SimpleNamespace(
        provider="custom",
        _fallback_chain=["fallback"],
        _fallback_index=0,
    )
    error = _RateLimitError("Error code: 429 - rate limited")
    classified = classify_api_error(error, provider=agent.provider)

    verdict = route_classified_error(
        agent,
        error,
        classified,
        TurnRetryState(),
        error_msg=str(error),
        error_context={},
        recovered_with_pool=False,
        base_url="https://open.bigmodel.cn/api/coding/paas/v4",
        model="glm-5.4",
        messages=[{"role": "user", "content": "hello"}],
        api_messages=[],
        system_message=None,
        active_system_prompt=None,
        conversation_history=None,
        retry_count=0,
        max_retries=3,
        compression_attempts=0,
        max_compression_attempts=2,
        api_call_count=1,
        effective_task_id=None,
    )

    assert verdict.action == "fallthrough"
    assert verdict.is_rate_limited is True
