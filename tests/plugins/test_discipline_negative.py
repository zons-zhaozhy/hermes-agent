"""discipline 负例契约测试——瞎猜纪律检测必须真拦违规命令（违规必红）。

Contract:
    Preconditions: plugins/discipline/no_guessing.py 存在
    Postconditions: 跨架构构建/裸日志/超限 sleep 均被检测判定
"""
import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_guard() -> ModuleType:
    repo = Path(__file__).resolve().parents[2]
    path = repo / "plugins" / "discipline" / "no_guessing.py"
    spec = importlib.util.spec_from_file_location("discipline_no_guessing_under_test", path)
    assert spec is not None and spec.loader is not None  # 期望: 插件文件可定位
    mod = importlib.util.module_from_spec(spec)
    sys.modules["discipline_no_guessing_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_negative_cross_arch_build_detected():
    guard = _load_guard()
    assert guard._check_cross_arch_build("docker build -t myapp .") is True  # 期望: True=无 --platform 隐式架构构建必拦


def test_negative_explicit_platform_passes():
    guard = _load_guard()
    assert guard._check_cross_arch_build("docker build --platform linux/amd64 -t x .") is False  # 期望: False=显式声明平台放行


def test_negative_raw_log_reading_detected():
    guard = _load_guard()
    out = guard._check_raw_logs("docker logs app")
    assert out is not None  # 期望: 非空=裸读全量日志被拦（须先 grep 提取）


def test_negative_sleep_over_limit_detected():
    guard = _load_guard()
    out = guard._check_sleep_wait("sleep 60", sleep_limit=10)
    assert out is not None  # 期望: 非空=超限 sleep 必拦


def test_negative_sleep_within_limit_passes():
    guard = _load_guard()
    assert guard._check_sleep_wait("sleep 5", sleep_limit=10) is None  # 期望: None=限内 sleep 放行


def _retry_fixture(monkeypatch):
    guard = _load_guard()
    state: dict = {}
    monkeypatch.setattr(guard, "_state", lambda _sid: state)
    monkeypatch.setattr(
        guard, "_block_with_escalation", lambda rule, cmd, msg, sid: {"action": "block", "message": msg}
    )
    return guard, state


def test_blind_identical_retry_is_still_blocked(monkeypatch):
    guard, _state = _retry_fixture(monkeypatch)
    cmd = "python3 probe.py"
    guard._on_post_tool_call(tool_name="terminal", args={"command": cmd}, result={"exit_code": 1, "output": "x"}, session_id="s")
    out = guard._on_pre_tool_call(tool_name="terminal", args={"command": cmd}, session_id="s")
    assert out.get("action") == "block"  # 期望: 失败后未做任何处理就原样重发仍拦


def test_identical_retry_allowed_after_a_successful_fix_step(monkeypatch):
    """失败原因已处理（修复步骤成功）后重跑原命令必须放行。

    独立期望来源：规则要防的是「不看报错原样重发」；期间已有成功调用即证明做过处理。
    """
    guard, _state = _retry_fixture(monkeypatch)
    cmd = "python3 probe.py"
    guard._on_post_tool_call(tool_name="terminal", args={"command": cmd}, result={"exit_code": 1, "output": "No such file"}, session_id="s")
    guard._on_post_tool_call(tool_name="write_file", args={"path": "/x/probe.py"}, result="ok", status="ok", session_id="s")
    out = guard._on_pre_tool_call(tool_name="terminal", args={"command": cmd}, session_id="s")
    assert out == {}  # 期望: 补上文件后重跑放行


def test_identical_retry_allowed_after_another_command_succeeds(monkeypatch):
    guard, _state = _retry_fixture(monkeypatch)
    cmd = "python3 probe.py"
    guard._on_post_tool_call(tool_name="terminal", args={"command": cmd}, result={"exit_code": 1, "output": "x"}, session_id="s")
    guard._on_post_tool_call(tool_name="terminal", args={"command": "uv sync"}, result={"exit_code": 0, "output": ""}, session_id="s")
    out = guard._on_pre_tool_call(tool_name="terminal", args={"command": cmd}, session_id="s")
    assert out == {}  # 期望: 修复命令成功后重跑原命令放行


def test_retried_failure_without_new_action_is_blocked_again(monkeypatch):
    guard, _state = _retry_fixture(monkeypatch)
    cmd = "python3 probe.py"
    for _ in range(2):
        guard._on_post_tool_call(tool_name="terminal", args={"command": cmd}, result={"exit_code": 1, "output": "x"}, session_id="s")
        guard._on_post_tool_call(tool_name="write_file", args={"path": "/x/a"}, result="ok", status="ok", session_id="s")
    out = guard._on_pre_tool_call(tool_name="terminal", args={"command": cmd}, session_id="s")
    assert out.get("action") == "block"  # 期望: 同命令已失败 2 次，第三次仍拦（规则 2 不变）
