"""Regression tests for ReadThinkGate production wiring (2026-08-16 fix).

Locks four gaps left by the partial wiring restoration (03ddfe147d):

A1. execute_tool_calls_sequential must run check_batch — single-tool calls
    (the most common write-tool shape) dispatch through this path.
A2. execute_tool_calls_segmented must preserve assistant content on the
    segment view — a bare SimpleNamespace(tool_calls=...) dropped it, so
    _scan_four_axis(None) returned before scanning and the marker was
    never written → four-axis-guard plugin blocked every write tool.
B.  check_batch must receive tool_args so terminal file-write detection
    (_terminal_writes_file) and write-target coverage work.
C.  Marker + exemption paths must resolve via get_hermes_home()
    (profile-aware), not module-level Path.home() constants (PR #3575).

Expectations derive from the 851bdcf641 design invariants:
  - gate crash never blocks execution (failsafe)
  - one check_batch per assistant_message
  - four-axis evidence accumulates within a turn
"""

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from plugins.read_think_gate_host import ReadThinkGate, ReadThinkGateConfig
from run_agent import AIAgent


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _load_four_axis_guard():
    """The plugin dir has a hyphen — load by file path like the plugin loader."""
    import importlib.util

    plugin_path = Path(__file__).resolve().parents[2] / "plugins" / "guards" / "four_axis.py"
    assert plugin_path.exists(), f"four-axis guard module missing: {plugin_path}"
    spec = importlib.util.spec_from_file_location("four_axis_guard_under_test", plugin_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mock_tool_call(name: str, args: dict, call_id: str = "c1"):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _make_tool_defs(*names: str) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"{name} tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for name in names
    ]


def _make_agent(*tool_names: str, gate_enabled: bool = True) -> AIAgent:
    """Real AIAgent with the gate config pinned; relay/dispatch mocked later."""
    with (
        # Patch where production reads (post a5bd246865): agent_init resolves tools
        # via module attribute (``import model_tools``) and builds the client through
        # agent.process_bootstrap's OpenAI binding — run_agent.* shims are gone upstream.
        patch("model_tools.get_tool_definitions", return_value=_make_tool_defs(*tool_names)),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch(
            "hermes_cli.config.load_config",
            return_value={"read_think_gate": {"enabled": gate_enabled}},
        ),
        patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"read_think_gate": {"enabled": gate_enabled}},
        ),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            max_iterations=10,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    # Attributes assembled by the current agent_init that sequential dispatch reads.
    if not hasattr(agent, "_context_engine_tool_names"):
        agent._context_engine_tool_names = set()
    agent.compression_enabled = False
    agent.save_trajectories = False
    return agent


class _GateSpy(ReadThinkGate):
    """Records check_batch invocations; verdict delegated to the real gate."""

    def __init__(self, config=None):
        super().__init__(config or ReadThinkGateConfig(enabled=True))
        self.calls: list[tuple] = []

    def check_batch(self, assistant_content, tool_names, tool_args=None):
        self.calls.append((assistant_content, list(tool_names), tool_args))
        return super().check_batch(assistant_content, tool_names, tool_args)


def _spy_on_agent(agent: AIAgent) -> _GateSpy:
    """Mount a spy gate behind the REAL hook chain: the executor's
    ``pre_tool_batch`` emit (``hermes_cli.lifecycle.invoke_hook``) is patched to
    delegate to the plugin's own ``pre_tool_batch``, which consults the plugin's
    session registry. This exercises the externalized wiring end-to-end
    (executor → hook payload → plugin gate → block verdict) exactly as
    production does, minus the loader's registry bookkeeping."""
    spec = importlib.util.spec_from_file_location(
        "read_think_gate_plugin_under_test",
        Path(__file__).resolve().parents[2] / "plugins" / "read_think_gate" / "__init__.py",
    )
    assert spec is not None and spec.loader is not None
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = plugin  # 期望: 相对 import (.gate) 需要模块已注册
    spec.loader.exec_module(plugin)

    spy = _GateSpy(ReadThinkGateConfig(enabled=True))
    session_key = agent.session_id or ""
    plugin._GATES[session_key] = spy

    import hermes_cli.lifecycle as _lifecycle

    _real_invoke = _lifecycle.invoke_hook

    def _invoke_pre_tool_batch(hook_name: str, **payload):
        if hook_name == "pre_tool_batch":
            # Route through the plugin entry so the payload contract holds.
            payload.setdefault("session_id", session_key)
            return [plugin.pre_tool_batch(**payload)]
        return _real_invoke(hook_name, **payload)

    _patch = patch("hermes_cli.lifecycle.invoke_hook", side_effect=_invoke_pre_tool_batch)
    _patch.start()
    _register_finalizer(_patch.stop)
    return spy


def _register_finalizer(fn) -> None:
    import atexit

    atexit.register(fn)


# ---------------------------------------------------------------------------
# C. profile-aware marker path (unit level)
# ---------------------------------------------------------------------------
class TestMarkerPathProfileAware:
    def test_marker_path_resolves_via_get_hermes_home(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from plugins.read_think_gate_host import _four_axis_marker_path

        p = _four_axis_marker_path("sess-A")
        # 期望: 会话桶 slug 追加在 PID 之后——同进程多会话隔离
        assert p == tmp_path / "cache" / f"four_axis_gate_{os.getpid()}_sess-A.json"

    def test_plugin_marker_path_matches_gate_path(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from plugins.read_think_gate_host import _four_axis_marker_path

        four_axis_guard = _load_four_axis_guard()

        assert four_axis_guard._marker_file("sess-A") == _four_axis_marker_path("sess-A")

    def test_marker_buckets_isolate_sessions(self, tmp_path, monkeypatch):
        # 行为契约：会话 B 的 turn-start 不得清掉会话 A 已验证的 marker——
        # 网关单进程服务多会话，此前共享单文件时任一会话新 turn 即作废他
        # 会话的四轴证据（hongtai 会话被副防线反复拦截 6 次的根因）。
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from plugins.read_think_gate_host import (
            ReadThinkGate,
            _four_axis_marker_path,
        )

        gate_a = ReadThinkGate(session_id="sess-A")
        gate_a.mark_four_axis_complete()
        marker_a = _four_axis_marker_path("sess-A")
        assert marker_a.exists()  # 期望: A 凑齐四轴后 marker 落在本会话桶

        gate_b = ReadThinkGate(session_id="sess-B")
        gate_b.reset_for_turn(user_message="other session turn")
        assert marker_a.exists()  # 期望: B 的 turn-start 不影响 A 的 marker

        gate_a.reset_for_turn(user_message="next turn")
        assert not marker_a.exists()  # 期望: A 自己的新 turn 清掉 A 的 marker

    def test_agent_owned_exemptions_follow_hermes_home(self, tmp_path, monkeypatch):
        # Path.home 钉到沙盒假家目录：负例路径的 resolve() 不得触碰真实
        # ~/.hermes（autouse HomeIOGuard 契约），断言语义不变——前缀必须跟随
        # HERMES_HOME，不得回退 Path.home()/.hermes 硬编码（PR #3575 同类）。
        fake_default_home = tmp_path / "fake_default_home"
        monkeypatch.setattr(Path, "home", lambda: fake_default_home)
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        four_axis_guard = _load_four_axis_guard()

        assert four_axis_guard._is_agent_owned_path(str(tmp_path / "cron" / "output" / "r.md"))
        assert not four_axis_guard._is_agent_owned_path(
            str(fake_default_home / ".hermes" / "cron" / "output" / "r.md")
        )


# ---------------------------------------------------------------------------
# A2. segmented dispatcher preserves content (executor level)
# ---------------------------------------------------------------------------
class TestSegmentedContentPreservation:
    def test_segment_view_carries_assistant_content(self, tmp_path):
        from agent.tool_executor import execute_tool_calls_segmented

        agent = _make_agent("web_search", "read_file")
        spy = _spy_on_agent(agent)
        first = _mock_tool_call("web_search", {"query": "a"}, "c1")
        second = _mock_tool_call("read_file", {"path": "/tmp/x"}, "c2")
        assistant_content = (
            "影响面: caller 已确认。原意图: git log 851bdcf641。"
            "根因: segmented 丢 content。风险: marker 永不写入。"
        )
        assistant_message = SimpleNamespace(content=assistant_content, tool_calls=[first, second])
        messages = []

        with (
            patch("agent.tool_executor.get_active_env", return_value=None),
            patch("model_tools.handle_function_call", return_value="{}"),
        ):
            execute_tool_calls_segmented(
                agent, assistant_message, messages, "task-1",
                segments=[("parallel", [first]), ("sequential", [second])],
            )

        assert len(spy.calls) >= 2, "each segment executor must invoke check_batch"
        scanned = [c[0] for c in spy.calls]
        assert all(c == assistant_content for c in scanned), (
            f"segment view dropped assistant content: {scanned!r}"
        )

    def test_segment_view_passes_tool_args(self, tmp_path):
        from agent.tool_executor import execute_tool_calls_segmented

        agent = _make_agent("web_search", "read_file")
        spy = _spy_on_agent(agent)
        first = _mock_tool_call("web_search", {"query": "a"}, "c1")
        second = _mock_tool_call("read_file", {"path": "/tmp/x"}, "c2")
        assistant_message = SimpleNamespace(content="scan me", tool_calls=[first, second])
        messages = []

        with (
            patch("agent.tool_executor.get_active_env", return_value=None),
            patch("model_tools.handle_function_call", return_value="{}"),
        ):
            execute_tool_calls_segmented(
                agent, assistant_message, messages, "task-1",
                segments=[("parallel", [first]), ("sequential", [second])],
            )

        assert spy.calls, "check_batch never invoked"
        for _content, names, args in spy.calls:
            assert args is not None, "check_batch called without tool_args (Gap B)"
            assert len(args) == len(names)


# ---------------------------------------------------------------------------
# A1. sequential path gate wiring
# ---------------------------------------------------------------------------
class TestSequentialGateWiring:
    def test_single_write_call_runs_check_batch(self, tmp_path):
        """len(tool_calls)==1 dispatches to the sequential path — the gate
        must observe it (Gap A1: the most common write shape bypassed the
        gate entirely)."""
        from agent.tool_executor import execute_tool_calls_sequential

        agent = _make_agent("write_file")
        spy = _spy_on_agent(agent)
        tc = _mock_tool_call("write_file", {"path": "/tmp/a.py", "content": "x"})
        assistant_message = SimpleNamespace(content="editing after investigation", tool_calls=[tc])
        messages = []

        with (
            patch("agent.tool_executor.get_active_env", return_value=None),
            patch("model_tools.handle_function_call", return_value="{}"),
        ):
            execute_tool_calls_sequential(agent, assistant_message, messages, "task-1")

        assert len(spy.calls) == 1, (
            "sequential path must call check_batch exactly once per assistant_message"
        )
        _content, names, args = spy.calls[0]
        assert names == ["write_file"]
        assert args == [{"path": "/tmp/a.py", "content": "x"}]

    def test_gate_block_reaches_sequential_result(self, tmp_path):
        """A gate block on the sequential path must surface as the tool
        result (scope_block channel), not dispatch the tool."""
        from agent.tool_executor import execute_tool_calls_sequential

        agent = _make_agent("write_file")
        # Real gate, enabled, zero investigation → must block write_file to a
        # workspace file (a throwaway path under /tmp is exempt from the investigation gate).
        # Mounted through the plugin registry + live hook chain (externalized wiring).
        _spy_on_agent(agent)
        tc = _mock_tool_call("write_file", {"path": "/repo/work/a.py", "content": "x"})
        assistant_message = SimpleNamespace(content="", tool_calls=[tc])
        messages = []

        dispatched: list = []
        with (
            patch("agent.tool_executor.get_active_env", return_value=None),
            patch(
                "model_tools.handle_function_call",
                side_effect=lambda *a, **k: dispatched.append(a) or "{}",
            ),
        ):
            execute_tool_calls_sequential(agent, assistant_message, messages, "task-1")

        assert not dispatched, "gate-blocked write must not dispatch"
        assert messages, "blocked call must still append a tool result message"
        result_text = (
            messages[-1].get("content", "") if isinstance(messages[-1], dict) else str(messages[-1])
        )
        assert "ReadThink" in result_text, (
            f"block verdict must surface in the tool result: {result_text[:200]!r}"
        )


# ---------------------------------------------------------------------------
# A2 end-to-end: four-axis-complete content writes the marker
# ---------------------------------------------------------------------------
class TestFourAxisMarkerE2E:
    """四轴 marker 现在通过 LLM judge 验证后写入（非关键词匹配）。"""

    def test_mark_four_axis_complete_writes_marker(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from plugins.read_think_gate_host import _four_axis_marker_path

        gate = ReadThinkGate(ReadThinkGateConfig(enabled=True))
        gate.mark_four_axis_complete()
        marker = _four_axis_marker_path()
        assert marker.exists(), "mark_four_axis_complete must write the marker"
        data = json.loads(marker.read_text())
        assert data["verified"] is True
        assert data["source"] == "llm_judge"
        assert len(data["axes"]) == 4

    def test_reset_for_turn_clears_marker(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from plugins.read_think_gate_host import _four_axis_marker_path

        gate = ReadThinkGate(ReadThinkGateConfig(enabled=True))
        gate.mark_four_axis_complete()
        assert _four_axis_marker_path().exists(), "marker must exist after mark"
        gate.reset_for_turn("next turn", None)
        assert not _four_axis_marker_path().exists(), "reset_for_turn must clear the marker"


# ---------------------------------------------------------------------------
# Fail-closed invariant (2026-09-24): a crashing gate must surface as a
# NAMED block in the tool result — never a silent allow
# ---------------------------------------------------------------------------
class TestGateFailsafe:
    def test_crashing_gate_does_not_corrupt_execution(self, tmp_path):
        from agent.tool_executor import execute_tool_calls_sequential

        agent = _make_agent("write_file")

        class _Crasher(ReadThinkGate):
            def check_batch(self, *a, **k):
                raise RuntimeError("gate exploded")

        # Crash injection rides the real dispatch chain: the plugin hook body
        # propagates the crash; the DISPATCHER converts it into a fail-closed,
        # named block directive (policy hook), which reaches the tool result.
        spec = importlib.util.spec_from_file_location(
            "read_think_gate_plugin_crasher",
            Path(__file__).resolve().parents[2] / "plugins" / "read_think_gate" / "__init__.py",
        )
        assert spec is not None and spec.loader is not None
        crasher_plugin = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = crasher_plugin
        spec.loader.exec_module(crasher_plugin)
        crasher_plugin._GATES[agent.session_id or ""] = _Crasher(ReadThinkGateConfig(enabled=True))

        tc = _mock_tool_call("write_file", {"path": "/tmp/a.py", "content": "x"})
        assistant_message = SimpleNamespace(content="x", tool_calls=[tc])
        messages = []

        dispatched: list = []
        with (
            patch("agent.tool_executor.get_active_env", return_value=None),
            patch(
                "model_tools.handle_function_call",
                side_effect=lambda *a, **k: dispatched.append(a) or "{}",
            ),
        ):
            # Real hook chain: plugin callback raises -> dispatcher's
            # fail-closed branch turns it into {"action": "block", ...}.
            from hermes_cli import plugins as _plugins_mod

            real_invoke = _plugins_mod.invoke_hook

            def _crash_invoke(hook_name: str, **payload):
                if hook_name == "pre_tool_batch":
                    payload.setdefault("session_id", agent.session_id or "")
                    return real_invoke(hook_name, **payload)
                return []

            with patch("hermes_cli.lifecycle.invoke_hook", side_effect=_crash_invoke):
                # Register the crashing callback on the REAL manager so the
                # dispatcher's fail-closed branch executes.
                mgr = _plugins_mod.get_plugin_manager()
                mgr._hooks.setdefault("pre_tool_batch", []).append(crasher_plugin.pre_tool_batch)
                try:
                    execute_tool_calls_sequential(agent, assistant_message, messages, "task-1")
                finally:
                    hooks = mgr._hooks.get("pre_tool_batch", [])
                    if crasher_plugin.pre_tool_batch in hooks:
                        hooks.remove(crasher_plugin.pre_tool_batch)

        assert not dispatched, "a crashing gate must fail CLOSED: no silent dispatch"
        assert messages, "fail-closed block must still append a tool result message"
        result_text = (
            messages[-1].get("content", "") if isinstance(messages[-1], dict) else str(messages[-1])
        )
        assert "gate exploded" in result_text, (
            f"the block must NAME the crashing callback and error: {result_text[:200]!r}"
        )


# ---------------------------------------------------------------------------
# Mid-turn steer: the turn-opening intent snapshot must follow the user's words
# ---------------------------------------------------------------------------
class TestSteerRejudgesIntent:
    @staticmethod
    def _plugin():
        spec = importlib.util.spec_from_file_location(
            "read_think_gate_plugin_steer_test",
            Path(__file__).resolve().parents[2] / "plugins" / "read_think_gate" / "__init__.py",
        )
        assert spec is not None and spec.loader is not None
        plugin = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = plugin
        spec.loader.exec_module(plugin)
        return plugin

    def _read_only_turn_with_terminal_gated(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        plugin = self._plugin()
        gate = ReadThinkGate(ReadThinkGateConfig(enabled=True), session_id="sess-steer")
        plugin._GATES["sess-steer"] = gate
        # Hard-evidence read-only (explicit「只」terms): deterministic without the LLM classifier.
        gate.reset_for_turn("只分析不改：架构设计做到极致了吗？具备通用性了吗？", None)
        assert gate._intent == "read_only"
        block = gate.check_batch("", ["terminal"], tool_args=[{"command": "ls > out.txt"}])
        assert block is not None, "a file-writing terminal call in a read-only turn must be refused"
        assert "terminal" in gate._gated_tools
        return plugin, gate

    def test_modify_steer_reopens_a_turn_that_opened_read_only(self, monkeypatch, tmp_path):
        plugin, gate = self._read_only_turn_with_terminal_gated(monkeypatch, tmp_path)
        plugin.on_user_steer(message="把拦截器修好", session_id="sess-steer")
        assert gate._intent == "modify"
        assert "terminal" not in gate._gated_tools

    def test_steer_text_becomes_the_current_user_message(self, monkeypatch, tmp_path):
        """A later refusal must name what the user said now, not the turn-opening words."""
        plugin, gate = self._read_only_turn_with_terminal_gated(monkeypatch, tmp_path)
        plugin.on_user_steer(message="先别动，把结论发我", session_id="sess-steer")
        assert gate._user_message == "先别动，把结论发我"
        assert gate._intent != "modify"

    def test_steer_for_unknown_session_is_a_noop(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        plugin = self._plugin()
        plugin.on_user_steer(message="把拦截器修好", session_id="sess-nobody")
