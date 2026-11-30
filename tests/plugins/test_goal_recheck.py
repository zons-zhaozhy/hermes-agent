"""goal_recheck 契约测试——连续纠偏无效复核目标的正负例。

规则来源（独立期望）：坚持执行护栏只推「继续做」，缺「回头质疑目标」方向；
同一 user 任务窗口内 >=3 个含拦截/报错痕迹的工具回合、且窗口内没有「判据」
字样的复盘时，非阻断注入一次重述目标的要求。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_guard():
    repo = Path(__file__).resolve().parents[2]
    path = repo / "plugins" / "discipline" / "goal_recheck.py"
    spec = importlib.util.spec_from_file_location("goal_recheck_under_test", path)
    assert spec is not None and spec.loader is not None  # 期望: 模块文件可定位
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _user(text: str = "把缺陷修了") -> dict:
    return {"role": "user", "content": text}


def _tool_call() -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "terminal", "arguments": "{}"}}
    ]}


def _tool_blocked() -> dict:
    return {"role": "tool", "content": "[patch-first] terminal 中检测到 sed 写入，已拦截。"}


def _tool_ok() -> dict:
    return {"role": "tool", "content": "done"}


def test_three_failed_turns_trigger_injection():
    guard = _load_guard()
    history = [_user()]
    for _ in range(3):
        history += [_tool_call(), _tool_blocked()]
    out = guard._on_pre_llm_call(session_id="gr-test-1", conversation_history=history)
    assert out is not None and "目标复核" in out["context"]  # 期望: 3 个失败回合触发注入


def test_two_failed_turns_do_not_trigger():
    guard = _load_guard()
    history = [_user()]
    for _ in range(2):
        history += [_tool_call(), _tool_blocked()]
    assert guard._on_pre_llm_call(session_id="gr-test-2", conversation_history=history) is None


def test_healthy_progress_does_not_trigger():
    guard = _load_guard()
    history = [_user(), _tool_call(), _tool_ok(), _tool_call(), _tool_ok(), _tool_call(), _tool_ok()]
    assert guard._on_pre_llm_call(session_id="gr-test-3", conversation_history=history) is None


def test_prior_goal_restatement_resets_trigger():
    guard = _load_guard()
    history = [_user()]
    for _ in range(3):
        history += [_tool_call(), _tool_blocked()]
    history.append({"role": "assistant", "content": "判据：测试由红转绿算成，账本数字下降算错。"})
    assert guard._on_pre_llm_call(session_id="gr-test-4", conversation_history=history) is None


def test_failures_before_last_user_message_ignored():
    guard = _load_guard()
    history = [_tool_call(), _tool_blocked(), _tool_call(), _tool_blocked(), _tool_call(),
               _tool_blocked(), _user("新任务：看一下文档")]
    assert guard._on_pre_llm_call(session_id="gr-test-5", conversation_history=history) is None


def test_injection_capped_per_session():
    guard = _load_guard()
    history = [_user()]
    for _ in range(3):
        history += [_tool_call(), _tool_blocked()]
    sid = "gr-test-6"
    assert guard._on_pre_llm_call(session_id=sid, conversation_history=history) is not None
    assert guard._on_pre_llm_call(session_id=sid, conversation_history=history) is not None
    assert guard._on_pre_llm_call(session_id=sid, conversation_history=history) is None  # 期望: 封顶后不再注入


def test_malformed_history_does_not_raise():
    guard = _load_guard()
    assert guard._on_pre_llm_call(session_id="gr-test-7", conversation_history=[None, 42, {}]) is None
    assert guard._on_pre_llm_call(session_id="gr-test-8", conversation_history=None) is None


def test_validation_failures_count_as_failure_markers():
    guard = _load_guard()
    history = [_user()]
    for _ in range(3):
        history += [_tool_call(), {"role": "tool", "content":
                    "tool_call to 'todo_list' failed argument validation at arguments.todos[0]. The tool was NOT invoked."}]
    out = guard._on_pre_llm_call(session_id="gr-test-9", conversation_history=history)
    assert out is not None  # 期望: 参数校验被拒同样计入失败回合
