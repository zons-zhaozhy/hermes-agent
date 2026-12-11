"""tool_blacklist 契约测试——有效黑名单必拦，已修复的视觉路径放行。

Contract:
    Preconditions: plugins/guards/tool_blacklist.py 存在
    Postconditions: 两条有效黑名单规则返回 {"action": "block"}；
    vision_analyze 走已关闭 thinking 的辅助视觉路径，不再被拦截。
"""
import importlib.util
from pathlib import Path
from types import ModuleType


def _load_guard() -> ModuleType:
    repo = Path(__file__).resolve().parents[2]
    path = repo / "plugins" / "guards" / "tool_blacklist.py"
    spec = importlib.util.spec_from_file_location("tool_blacklist_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_negative_vision_analyze_passes():
    guard = _load_guard()
    out = guard._on_pre_tool_call(tool_name="vision_analyze", args={})
    assert out == {}  # 期望: {}=视觉辅助路径已修复，允许调用


def test_negative_memory_batch_operations_blocked():
    guard = _load_guard()
    out = guard._on_pre_tool_call(
        tool_name="memory",
        args={"operations": [{"action": "add"}, {"action": "add"}]},
    )
    assert out.get("action") == "block"  # 期望: block=B3 批量 operations 必拦


def test_negative_codegraph_outside_hermes_repo_blocked(monkeypatch):
    guard = _load_guard()
    monkeypatch.setattr(guard.os, "getcwd", lambda: "/tmp/other-project")
    out = guard._on_pre_tool_call(tool_name="mcp__codegraph__context", args={})
    assert out.get("action") == "block"  # 期望: block=B2 非 hermes 仓必拦


def test_negative_clean_tool_passes():
    guard = _load_guard()
    out = guard._on_pre_tool_call(tool_name="terminal", args={"command": "ls"})
    assert out == {}  # 期望: {}=非黑名单工具放行
