"""Bedrock Converse latency stamps for the compression fast lane.

The rest of the fast-lane contract (certification, wire shape, latency ordering, protected-thread hooks) is a
zero-mock property in ``tests/agent/compaction/test_compaction_d6b_attempt_storage_properties.py``. This one stays:
the Bedrock Converse wire is not an OpenAI-compatible endpoint the loopback provider can stand in for, and the
non-streaming time-to-first-progress stamp it guards is observable only on that client.
"""

import time
def _resolve(config, *, provider="ollama", model="qwen3:8b", requested_model=None):
    from agent.auxiliary_client import resolve_compression_fast_lane

    with patch(
        "agent.auxiliary_client._get_auxiliary_task_config",
        return_value=config,
    ):
        return resolve_compression_fast_lane(
            provider,
            model,
            requested_model=requested_model,
        )


import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from unittest.mock import patch


def test_bedrock_converse_ttfp_waits_for_the_nonstreaming_response():
    from agent.auxiliary_client import BedrockAuxiliaryClient, call_llm

    config = {
        "provider": "auto",
        "model": "",
        "max_output_tokens": 0,
    }
    client = BedrockAuxiliaryClient("us-east-1", "amazon.nova-lite-v1:0")
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="summary"),
                finish_reason="stop",
            )
        ],
        usage=None,
    )
    timings = {}

    def _delayed_converse(**_kwargs):
        time.sleep(0.02)
        return response

    with (
        patch("agent.auxiliary_client._get_auxiliary_task_config", return_value=config),
        patch(
            "agent.auxiliary_client._get_cached_client",
            return_value=(client, "amazon.nova-lite-v1:0"),
        ),
        patch("agent.bedrock_adapter.call_converse", side_effect=_delayed_converse),
    ):
        assert call_llm(
            task="compression",
            messages=[{"role": "user", "content": "summary request"}],
            latency_info=timings,
        ) is response

    assert timings["provider_dispatch_ms"] >= 0
    assert timings["time_to_first_progress_ms"] >= 15
    assert timings["time_to_first_progress_ms"] >= timings["provider_dispatch_ms"]


def test_fallback_reasoning_requires_independent_route_certification():
    from agent.auxiliary_client import _call_fallback_candidate_sync

    response = object()

    def _request_for(entry):
        config = {
            "fallback_chain": [entry],
            "provider": "ollama",
            "model": "qwen3:8b",
            "reasoning_effort": "none",
            "max_output_tokens": 1400,
        }
        client = MagicMock()
        client.base_url = "http://127.0.0.1:11434/v1"
        client.chat.completions.create.return_value = response
        with (
            patch("agent.auxiliary_client._get_auxiliary_task_config", return_value=config),
            patch("agent.auxiliary_client._validate_llm_response", return_value=response),
        ):
            assert _call_fallback_candidate_sync(
                client,
                "qwen3:14b",
                "fallback_chain[0](ollama)",
                task="compression",
                messages=[{"role": "user", "content": "summary request"}],
                temperature=None,
                max_tokens=None,
                tools=None,
                effective_timeout=300,
                effective_extra_body={"reasoning": {"enabled": False, "effort": "none"}},
                reasoning_config=None,
            ) is response
        return client.chat.completions.create.call_args.kwargs

    uncertified = _request_for({"provider": "ollama", "model": "qwen3:14b"})
    certified = _request_for(
        {
            "provider": "ollama",
            "model": "qwen3:14b",
            "reasoning_effort": "none",
            "max_output_tokens": 900,
        }
    )

    assert "max_tokens" not in uncertified
    assert "max_completion_tokens" not in uncertified
    assert "reasoning" not in uncertified.get("extra_body", {})
    assert "think" not in uncertified.get("extra_body", {})
    assert "max_tokens" not in certified
    # Ollama's native disable shape (top-level reasoning_effort + think=False) replaces the
    # pass-through ``extra_body.reasoning`` the certified route used to forward.
    assert certified["reasoning_effort"] == "none"
    assert certified["extra_body"]["think"] is False
    assert "reasoning" not in certified["extra_body"]


def test_reasoning_effort_aliases_certify_like_none():
    """Every spelling parse_reasoning_effort treats as disabled must certify.

    _get_task_extra_body uses parse_reasoning_effort to disable reasoning for
    "false"/"disabled"/YAML False exactly like "none"; the certification
    predicate must agree or those users silently lose the fast lane.
    """
    base = {"provider": "ollama", "model": "qwen3:8b", "max_output_tokens": 1400}

    for alias in ("none", "false", "disabled", False):
        lane = _resolve({**base, "reasoning_effort": alias})
        assert lane.certified_non_reasoning is True, alias

    # Empty/unset (provider default) and real efforts must NOT certify.
    for not_disabled in ("", None, "low", "high", True):
        lane = _resolve({**base, "reasoning_effort": not_disabled})
        assert lane.certified_non_reasoning is False, not_disabled


def test_timing_hooks_propagate_to_protected_call_worker_thread():
    """The protected daemon path must carry the timing hooks across threads.

    _run_protected_sync_provider_call runs the provider callback on a daemon
    worker. The dispatch/provider-response hooks are threading.local, so
    without explicit propagation provider_dispatch_ms and
    time_to_first_progress_ms silently vanish whenever compression takes the
    protected path (the common case: aux_interrupt_protection + hard-cancel
    source both active).
    """
    from agent.auxiliary_client import (
        _aux_thread_local_hook,
        _aux_dispatch,
        _aux_provider_response,
        _notify_aux_dispatch,
        _notify_aux_provider_response,
        _run_protected_sync_provider_call,
        aux_interrupt_protection,
    )

    seen = []

    def _callback(_kwargs):
        # Runs on the daemon worker thread — both notifies must reach the
        # hooks installed on the owner thread.
        _notify_aux_dispatch()
        _notify_aux_provider_response()
        return "ok"

    with (
        _aux_thread_local_hook(_aux_dispatch, lambda: seen.append("dispatch")),
        _aux_thread_local_hook(_aux_provider_response, lambda: seen.append("response")),
        aux_interrupt_protection(cancel_check=lambda: False),
    ):
        result = _run_protected_sync_provider_call(_callback, {})

    assert result == "ok"
    assert "dispatch" in seen
    assert "response" in seen


def test_explicit_caller_max_tokens_keeps_provider_quirk_handling():
    """An explicit caller cap must NOT be force-injected as a wire param.

    _build_call_kwargs deliberately omits max_tokens for most
    OpenAI-compatible providers (ZAI vision 400s on it; GPT-5/Copilot need
    max_completion_tokens). Only a cap the certified lane itself produced may
    bypass that handling. Before this guard, a caller-passed max_tokens on
    the compression task flowed through _compression_fast_lane_controls as a
    passthrough and was misread as a lane cap — forcing the param onto
    providers where the omission was intentional (pre-fast-lane behavior).
    """
    from agent.auxiliary_client import call_llm

    config = {"provider": "auto", "model": "", "max_output_tokens": 0}
    client = MagicMock()
    client.base_url = "http://127.0.0.1:11434/v1"
    response = object()
    client.chat.completions.create.return_value = response

    with (
        patch("agent.auxiliary_client._get_auxiliary_task_config", return_value=config),
        patch("agent.auxiliary_client._get_cached_client", return_value=(client, "qwen3:8b")),
        patch("agent.auxiliary_client._validate_llm_response", return_value=response),
    ):
        assert call_llm(
            task="compression",
            messages=[{"role": "user", "content": "summary request"}],
            max_tokens=1500,
        ) is response

    request = client.chat.completions.create.call_args.kwargs
    assert "max_tokens" not in request
    assert "max_completion_tokens" not in request


def test_task_level_switch_keeps_the_summary_non_reasoning_on_fallback_routes():
    """``auxiliary.compression.reasoning_off_all_routes: true``: the summary never thinks, whichever
    route it lands on.

    Without the switch a fallback destination that declares no ``reasoning_effort`` of its own gets
    no reasoning control (independent certification, test above). A thinking model there spends the
    whole output budget on reasoning and every summary truncates; a session that fell back to the
    main model never compresses again. The provider profile still owns the wire shape per endpoint:
    Ollama and the GLM coding-plan endpoint take a real "off".
    """
    from agent.auxiliary_client import _call_fallback_candidate_sync, call_llm
    from agent.auxiliary_task_config import AuthoritativeAuxiliaryTask

    switch = {"on": False}

    def _config(task, _seen=frozenset()):
        config = {"provider": "ollama", "model": "qwen3:8b", "reasoning_effort": "none", "reasoning_off_all_routes": switch["on"]}
        if getattr(task, "route_authoritative", False):
            return {k: v for k, v in config.items() if k != "reasoning_effort"}
        return config

    def _client(base_url="http://127.0.0.1:11434/v1"):
        client = MagicMock()
        client.base_url = base_url
        response = object()
        client.chat.completions.create.return_value = response
        return client, response

    def _main_model_retry(flag, model, base_url, provider):
        switch["on"] = flag
        client, response = _client(base_url)
        with (
            patch("agent.auxiliary_client._get_auxiliary_task_config", _config),
            patch("agent.auxiliary_client._get_cached_client", return_value=(client, model)),
            patch("agent.auxiliary_client._validate_llm_response", return_value=response),
        ):
            call_llm(
                task=AuthoritativeAuxiliaryTask("compression"), provider=provider,
                model=model, base_url=base_url, messages=[{"role": "user", "content": "summary request"}],
            )
        return client.chat.completions.create.call_args.kwargs

    def _chain_entry(flag):
        switch["on"] = flag
        client, response = _client()
        with (
            patch("agent.auxiliary_client._get_auxiliary_task_config", _config),
            patch("agent.auxiliary_client._validate_llm_response", return_value=response),
        ):
            assert _call_fallback_candidate_sync(
                client, "qwen3:14b", "fallback_chain[0](ollama)", task="compression",
                messages=[{"role": "user", "content": "summary request"}], temperature=None, max_tokens=None,
                tools=None, effective_timeout=300, effective_extra_body={"reasoning": {"enabled": False}},
                reasoning_config=None,
            ) is response
        return client.chat.completions.create.call_args.kwargs

    # Main-model retry: the task block it reads is authoritative (route keys, incl. reasoning_effort, stripped).
    off = _main_model_retry(True, "qwen3:14b", "http://127.0.0.1:11434/v1", "ollama")
    assert off["reasoning_effort"] == "none"
    assert off["extra_body"]["think"] is False
    # A GLM 5.x model takes a real "off" on the coding-plan endpoint (the standard endpoint would
    # get its cheapest tier instead).
    glm = _main_model_retry(True, "glm-5.4", "https://open.bigmodel.cn/api/coding/paas/v4", "zai")
    assert "reasoning_effort" not in glm
    assert glm["extra_body"]["thinking"] == {"type": "disabled"}
    chain = _chain_entry(True)
    assert chain["reasoning_effort"] == "none"
    assert chain["extra_body"]["think"] is False

    # Switch off: independent certification holds, the fallback route gets no reasoning control.
    for inherited in (
        _main_model_retry(False, "qwen3:14b", "http://127.0.0.1:11434/v1", "ollama"),
        _chain_entry(False),
    ):
        assert "reasoning_effort" not in inherited
        assert "think" not in inherited.get("extra_body", {})
