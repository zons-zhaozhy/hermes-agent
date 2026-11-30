"""result_consumption_guard + blocked_debt_rescue 契约测试（正负例）。

规则来源（独立期望，两条实测病例）：
- 后台进程结果未消费就宣布完成 → 注入一次「先取回结果再收尾」提醒；
- 有拦截痕迹 + assistant 口头挂账 + 窗口内无 todo 快照 → 注入一次捞账提醒。
两者都是非阻断 context 注入，每会话有封顶。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def _load(name: str):
    path = _REPO / "plugins" / "discipline" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", path)
    assert spec is not None and spec.loader is not None  # 期望: 模块可定位
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _proc_tool_result(pid: str = "proc_51a1433a3313") -> dict:
    payload = f'{{"status": "running", "session_id": "{pid}", "notify": true}}'
    return {"role": "tool", "content": payload}


def _assistant(text: str) -> dict:
    return {"role": "assistant", "content": text}


# ── 后台结果未消费 ─────────────────────────────────────────────────────

def test_unconsumed_proc_with_completion_claim_injects():
    guard = _load("result_consumption_guard")
    history = [
        {"role": "user", "content": "验证端到端链路"},
        _proc_tool_result("proc_abc123"),
        _assistant("验证完成，已交付。"),
    ]
    out = guard._on_pre_llm_call(session_id="rc-1", conversation_history=history)
    assert out is not None and "proc_abc123" in out["context"]  # 期望: 未消费进程被点名


def test_consumed_proc_does_not_inject():
    guard = _load("result_consumption_guard")
    history = [
        {"role": "user", "content": "验证端到端链路"},
        _proc_tool_result("proc_abc123"),
        _assistant("已用 process_manage 轮询 proc_abc123，退出码 0，验证完成。"),
    ]
    assert guard._on_pre_llm_call(session_id="rc-2", conversation_history=history) is None


def test_no_completion_claim_does_not_inject():
    guard = _load("result_consumption_guard")
    history = [
        {"role": "user", "content": "验证端到端链路"},
        _proc_tool_result("proc_abc123"),
        _assistant("还在跑，先看一下日志。"),
    ]
    assert guard._on_pre_llm_call(session_id="rc-3", conversation_history=history) is None


def test_proc_injection_capped():
    guard = _load("result_consumption_guard")
    sid = "rc-4"
    history = [
        {"role": "user", "content": "验证"},
        _proc_tool_result("proc_aaa"), _assistant("完成。"),
        _proc_tool_result("proc_bbb"), _assistant("完成。"),
        _proc_tool_result("proc_ccc"), _assistant("完成。"),
        _proc_tool_result("proc_ddd"), _assistant("完成。"),
    ]
    assert guard._on_pre_llm_call(session_id=sid, conversation_history=history[:3]) is not None
    assert guard._on_pre_llm_call(session_id=sid, conversation_history=history[:5]) is not None
    assert guard._on_pre_llm_call(session_id=sid, conversation_history=history[:7]) is not None
    assert guard._on_pre_llm_call(session_id=sid, conversation_history=history) is None  # 期望: cap 3 后不再注入


def test_proc_guard_malformed_history_safe():
    guard = _load("result_consumption_guard")
    assert guard._on_pre_llm_call(session_id="rc-5", conversation_history=[None, {}, 1]) is None
    assert guard._on_pre_llm_call(session_id="rc-6", conversation_history=None) is None


# ── 被拦账目捞回 ───────────────────────────────────────────────────────

def _blocked_history(sid: str = "bd-x") -> list:
    return [
        {"role": "user", "content": "把台账补上"},
        {"role": "assistant", "content": "terminal 里直接补文件"},
        {"role": "tool", "content": "[source-write-guard] terminal 检测到源码写入，已拦截。"},
        _assistant("这笔账先挂账，待下一轮有写授权时再写。"),
    ]


def test_blocked_debt_announced_without_todo_injects():
    guard = _load("blocked_debt_rescue")
    out = guard._on_pre_llm_call(session_id="bd-1", conversation_history=_blocked_history())
    assert out is not None and "todo_list" in out["context"]  # 期望: 口头挂账被捞回


def test_blocked_with_todo_written_does_not_inject():
    guard = _load("blocked_debt_rescue")
    history = _blocked_history() + [
        {"role": "tool", "content": '{"todos": [{"id": "t1", "content": "补台账", "status": "pending"}]}'},
    ]
    assert guard._on_pre_llm_call(session_id="bd-2", conversation_history=history) is None


def test_no_block_no_inject():
    guard = _load("blocked_debt_rescue")
    history = [
        {"role": "user", "content": "把台账补上"},
        _assistant("这笔账先挂账，下一轮写。"),
    ]
    assert guard._on_pre_llm_call(session_id="bd-3", conversation_history=history) is None


def test_blocked_debt_capped():
    guard = _load("blocked_debt_rescue")
    sid = "bd-4"
    assert guard._on_pre_llm_call(session_id=sid, conversation_history=_blocked_history()) is not None
    assert guard._on_pre_llm_call(session_id=sid, conversation_history=_blocked_history()) is not None
    assert guard._on_pre_llm_call(session_id=sid, conversation_history=_blocked_history()) is None  # 期望: cap 2


def test_blocked_debt_malformed_history_safe():
    guard = _load("blocked_debt_rescue")
    assert guard._on_pre_llm_call(session_id="bd-5", conversation_history=[None, {}]) is None
    assert guard._on_pre_llm_call(session_id="bd-6", conversation_history=None) is None
