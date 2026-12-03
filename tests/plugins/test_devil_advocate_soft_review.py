"""devil-advocate-audit soft_armed 回归测试（用户 2026-12-03 点名）。

用户主诉：goal 模式出方案后会派反方审查子代理，常规 CLI 对话却不审。根因=1103 用户令把
可回滚重大决策降为「只提醒不冻结」后，提醒没有任何闭环——模型忽略即过（近 7 天 2399 个
活跃会话里仅 10 个派过审查）。

契约：可回滚重大决策仍不冻结（尊重 1103 令），但其后第一次写操作（patch/write_file）拦
一次，要求派审查子代理或先做结构性自审；只拦一次；只读工具照常放行；审查委派派发即解除。
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

_PLUGIN_DIR = Path(__file__).resolve().parents[2] / "plugins" / "devil-advocate-audit"


def _load_plugin():
    """按 PluginManager 命名约定加载插件 __init__.py（与 test_devil_advocate_audit 同法）。"""
    if "hermes_plugins" not in sys.modules:
        ns = types.ModuleType("hermes_plugins")
        ns.__path__ = []
        sys.modules["hermes_plugins"] = ns
    spec = importlib.util.spec_from_file_location(
        "hermes_plugins.devil_advocate_audit",
        _PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(_PLUGIN_DIR)],
    )
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "hermes_plugins.devil_advocate_audit"
    mod.__path__ = [str(_PLUGIN_DIR)]
    sys.modules["hermes_plugins.devil_advocate_audit"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def plugin(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    mod = _load_plugin()
    monkeypatch.setattr(mod, "_is_major_decision", lambda text: True)
    monkeypatch.setattr(mod, "_is_irreversible", lambda text: False)
    monkeypatch.setattr(mod, "_user_waived", lambda text: False)
    monkeypatch.setattr(mod, "_delegate_is_review", lambda goals: True)
    monkeypatch.setattr(mod, "_judge_user_side", lambda message: {"decision": True})
    return mod


def _arm_soft(plugin, sid="cli-soft-1"):
    plugin.on_pre_llm_call(
        session_id=sid, task_id="t", user_message="重新架构门禁体系，全面重构护栏插件", platform="cli",
    )


def test_reversible_decision_first_write_blocked_once(plugin):
    _arm_soft(plugin)
    r1 = plugin.on_pre_tool_call(tool_name="patch", args={"path": "/tmp/x.py"}, session_id="cli-soft-1")
    assert r1 and r1.get("action") == "block"
    assert "自审" in r1["message"] and "反方审查" in r1["message"]
    r2 = plugin.on_pre_tool_call(tool_name="write_file", args={"path": "/tmp/y.py"}, session_id="cli-soft-1")
    assert r2 is None  # 只拦一次


def test_readonly_tools_never_soft_blocked(plugin):
    _arm_soft(plugin)
    assert plugin.on_pre_tool_call(tool_name="read_file", args={}, session_id="cli-soft-1") is None
    assert plugin.on_pre_tool_call(tool_name="terminal", args={"command": "ls"}, session_id="cli-soft-1") is None


def test_review_dispatch_disarms_soft(plugin):
    _arm_soft(plugin)
    plugin.on_pre_tool_call(
        tool_name="delegate_task",
        args={"tasks": [{"goal": "反方审查这个方案"}]},
        session_id="cli-soft-1",
    )
    assert plugin.on_pre_tool_call(tool_name="patch", args={}, session_id="cli-soft-1") is None


def test_non_decision_session_never_soft_armed(plugin, monkeypatch):
    monkeypatch.setattr(plugin, "_is_major_decision", lambda text: False)
    monkeypatch.setattr(plugin, "_judge_user_side", lambda message: {"decision": False})
    plugin.on_pre_llm_call(session_id="cli-soft-2", task_id="t", user_message="帮我看下这个报错", platform="cli")
    assert plugin.on_pre_tool_call(tool_name="patch", args={}, session_id="cli-soft-2") is None
