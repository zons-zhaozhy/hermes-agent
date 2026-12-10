"""Summary-call failure classification honors the full failure-kind contract.

The v1.0.0 merge appended the fork's stale module-level copies of ``_SummaryFailureKind`` /
``_classify_summary_failure`` / ``ContextCompressor`` after the official definitions, so the stale
plain class (no ``@dataclass``, no ``server_error``) shadowed the real one and every summary-failure
path crashed with ``TypeError: _SummaryFailureKind() takes no arguments`` instead of running the
cooldown/fallback ladder (2026-12-10 agent.log 21:06 turn crash).
"""

from __future__ import annotations

from agent.context_compressor import _SummaryFailureKind, _classify_summary_failure
from agent.error_classifier import ClassifiedError, FailoverReason


def test_summary_failure_kind_constructs_with_the_full_contract():
    kind = _SummaryFailureKind(
        model_not_found=False, timeout=True, json_decode=False, streaming_closed=False,
        empty_content=False, truncated=False, overloaded=False, server_error=True,
    )
    assert kind.timeout is True
    assert kind.server_error is True
    # Most specific flagged class wins (json_decode outranks timeout/server_error).
    assert kind.fallback_reason() == "timed out"


def test_classify_summary_failure_returns_all_classes_for_a_server_error():
    verdict = ClassifiedError(reason=FailoverReason.server_error, status_code=500, error_context={})
    kind = _classify_summary_failure(RuntimeError("boom"), verdict)
    assert kind.server_error is True
    assert kind.timeout is False
    assert kind.fallback_reason() == "returned a server error"
