"""llm_judge 凭据不可用不计熔断（2026-12-03 实录）回归测试。

实录：zai 触发五小时用量上限 429 → 凭据池把唯一的 GLM_API_KEY 标 exhausted → 辅助调用抛
``AuxiliaryClientUnavailable: Provider 'zai' ... no API key was found``。该异常被当成普通判定
失败累计，连续 3 次后指数退避到 1 小时上限；12-03 21:12 起 reply_side_guards 熔断
failure #22→#24，期间 finish_guard 拍板判定 / no_pushback / 停轮合法性闸门等全部语义判定
静默 fail-open（日志：no-pushback 判定不可用 … fail-open 放行，00:12-00:16 密集）。

契约：凭据不可用 ≠ 判定端点故障——池里有凭据回来了就该立刻能判。
  - 凭据不可用 → 返回判不出（None），不计入连续失败、不打开/延长熔断；
  - 真正的端点故障（超时/连不通）与解析失败 → 照旧熔断（既有契约不变）。
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

from agent.auxiliary_unavailable import AuxiliaryClientUnavailable

_REPO = Path(__file__).resolve().parents[2]


def _load_judge() -> types.ModuleType:
    if "hermes_plugins" not in sys.modules:
        namespace = types.ModuleType("hermes_plugins")
        namespace.__path__ = []
        sys.modules["hermes_plugins"] = namespace
    spec = importlib.util.spec_from_file_location(
        "hermes_plugins._llm_judge", _REPO / "plugins" / "_llm_judge.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "hermes_plugins"
    sys.modules["hermes_plugins._llm_judge"] = module
    spec.loader.exec_module(module)
    return module


_NO_KEY = (
    "Provider 'zai' is set in config.yaml but no API key was found. "
    "Set the GLM_API_KEY environment variable, or switch to a different provider with `hermes model`."
)


def test_credential_unavailable_does_not_trip_the_circuit(monkeypatch):
    """凭据池空了：判不出，但不熔断——池恢复后下一次判定立刻能跑。"""
    module = _load_judge()
    calls: list[str] = []

    def unavailable(**kwargs):
        calls.append(str(kwargs["task"]))
        raise AuxiliaryClientUnavailable(_NO_KEY)

    monkeypatch.setattr("agent.auxiliary_client.call_llm", unavailable)
    for _ in range(5):  # 超过 _PARSE_FAILURES_BEFORE_CIRCUIT(3)
        verdict = module.llm_judge_bool(
            task="reply_side_guards", system="return JSON", text="finished",
        )
        assert verdict is None
    # 每次都真的去拿了凭据（没有被熔断短路）；熔断表里没有这个 task。
    assert len(calls) == 5
    assert module._judge_circuit_open("reply_side_guards") is False


def test_real_transport_failure_still_trips_the_circuit(monkeypatch):
    """端点超时照旧熔断（既有契约不被本修复削弱）。"""
    module = _load_judge()

    def timeout(**kwargs):
        raise TimeoutError("judge timed out")

    monkeypatch.setattr("agent.auxiliary_client.call_llm", timeout)
    module.llm_judge_bool(task="reply_side_guards", system="return JSON", text="finished")
    assert module._judge_circuit_open("reply_side_guards") is True


def test_credential_recovery_lets_next_judge_run(monkeypatch):
    """凭据恢复（池轮换回来）后，之前「不可用」的判定不留任何熔断残留。"""
    module = _load_judge()
    state = {"up": False}

    def flaky(**kwargs):
        if not state["up"]:
            raise AuxiliaryClientUnavailable(_NO_KEY)
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='{"decision": true}'))],
        )

    monkeypatch.setattr("agent.auxiliary_client.call_llm", flaky)
    for _ in range(4):
        assert module.llm_judge_bool(
            task="reply_side_guards", system="return JSON", text="finished",
        ) is None
    state["up"] = True
    assert module.llm_judge_bool(
        task="reply_side_guards", system="return JSON", text="finished again",
    ) is True
