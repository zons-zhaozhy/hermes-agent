"""凭据不可用的诊断串：只说明此刻密钥作用域的状态，永不抛出，永不含密钥值。

网关同时服务多个配置档时，取密钥必须先绑定配置档；判定取不到密钥只有两种情况——
没绑定，或绑定的密钥表里没有这个变量。诊断串把「没绑定」这一种单独标出来。
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

from agent import secret_scope

_REPO = Path(__file__).resolve().parents[2]


def _load_judge() -> types.ModuleType:
    if "hermes_plugins" not in sys.modules:
        namespace = types.ModuleType("hermes_plugins")
        namespace.__path__ = []
        sys.modules["hermes_plugins"] = namespace
    spec = importlib.util.spec_from_file_location(
        "hermes_plugins._llm_judge", _REPO / "plugins" / "_llm_judge.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "hermes_plugins"
    sys.modules["hermes_plugins._llm_judge"] = module  # @dataclass resolves its module by name
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def multiplex_restored():
    """多配置档开关是进程级的：每个用例结束后恢复原值。"""
    before = secret_scope.is_multiplex_active()
    yield
    secret_scope.set_multiplex_active(before)


def test_single_profile_host_reports_the_ambient_read(multiplex_restored):
    secret_scope.set_multiplex_active(False)
    state = _load_judge()._secret_scope_state()
    assert state == "multiplex=False scope=ambient"  # 期望: 单配置档主机直接读进程环境


def test_unbound_read_on_a_multiplex_host_is_named_as_such(multiplex_restored):
    secret_scope.set_multiplex_active(True)
    state = _load_judge()._secret_scope_state()
    assert state == "multiplex=True scope=unbound"  # 期望: 没绑定配置档是失败原因时直说


def test_bound_scope_reports_bound_without_any_value(multiplex_restored):
    secret_scope.set_multiplex_active(True)
    with secret_scope.set_secret_scope({"GLM_API_KEY": "value-must-not-leak"}):
        state = _load_judge()._secret_scope_state()
    assert state.startswith("multiplex=True scope=bound")  # 期望: 已绑定时标 bound
    assert "value-must-not-leak" not in state and "GLM_API_KEY" not in state  # 期望: 不出现变量名与取值
