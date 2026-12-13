"""error_ack_guard：工具调用失败后既没补救、最终回复也没交代的回合，不许收尾。

规则来源（独立期望，近 7 天调用账本实测）：2500 次失败调用里 986 次事后没有任何补救，
分布在 493 个回合，其中 289 个回合的最终回复对失败只字未提。

一次失败算「已补救」，当且仅当同回合里之后有一次成功的调用，且它是改对后重发（同名工具、
参数相近）或换通道重查（参数里带着失败调用的同一个目标）。其余失败是「未了结」：
模型停轮时，最终回复必须逐条交代（语义判定），否则打回续跑一次。
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from plugins._shared_state import clear_session
from plugins.discipline import error_ack_guard as guard

SID = "test-error-ack-guard"

FAILED_GREP = '{"output": "grep: /repo/nope/x.py: No such file or directory", "exit_code": 2, "error": null}'
OK = '{"output": "fine", "exit_code": 0, "error": null}'
SILENT_FINAL = "两处都已落定，配置已回读确认。"


def _reset() -> None:
    clear_session(SID)


def _call(
    tool: str, args: dict[str, Any], result: Any, status: str = "ok", *, turn: str = "turn-1", seq: int = 0,
) -> None:
    guard.on_post_tool_call(
        session_id=SID, task_id="", tool_name=tool, args=args, result=result, status=status,
        error_type="tool_error" if status == "error" else "", error_message="", tool_call_id=f"c{seq}",
        turn_id=turn, api_request_id="", duration_ms=1, middleware_trace=[],
    )


def _fail_grep(path: str = "/repo/nope/x.py", seq: int = 0, turn: str = "turn-1") -> None:
    _call("terminal", {"command": f"grep -rn RiskFlag {path}"}, FAILED_GREP, "error", turn=turn, seq=seq)


def _stop(final: str, attempt: int = 0, *, judged: bool = False, platform: str = "cli") -> dict[str, Any]:
    with patch.object(guard, "_judge_accounted", return_value=judged):
        return guard._on_pre_verify(
            session_id=SID, platform=platform, model="m", coding=True, attempt=attempt,
            final_response=final, changed_paths=[], cwd="/repo",
        )


# ── 该拦的 ──────────────────────────────────────────────────────────────

def test_silent_finish_is_sent_back_with_the_failure_listed() -> None:
    _reset()
    _fail_grep()
    out = _stop(SILENT_FINAL)
    assert out.get("action") == "continue"  # 期望: 失败无补救、回复不提 → 打回续跑
    assert "No such file or directory" in out["message"] and "terminal" in out["message"]  # 期望: 点名失败本身


def test_unrelated_success_does_not_close_a_failure() -> None:
    _reset()
    _fail_grep()
    _call("terminal", {"command": "git status --short"}, OK, seq=1)
    assert _stop(SILENT_FINAL).get("action") == "continue"  # 期望: 之后跑成别的命令不算补救


def test_timeout_counts_as_a_failure_needing_a_word() -> None:
    _reset()
    _call("terminal", {"command": "mvn test"}, '{"output": "[Command timed out after 60s]", "exit_code": 124, "error": null}', "error")
    assert _stop(SILENT_FINAL).get("action") == "continue"  # 期望: 超时也没做成，同样要交代


def test_judge_unavailable_falls_back_to_acknowledging_words() -> None:
    _reset()
    _fail_grep()
    with patch.object(guard, "llm_judge_bool", return_value=None):
        silent = guard._on_pre_verify(
            session_id=SID, platform="cli", model="m", coding=True, attempt=0,
            final_response=SILENT_FINAL, changed_paths=[], cwd="/repo",
        )
        assert silent.get("action") == "continue"  # 期望: 判定器不可用且回复无认领词 → 仍打回
    _reset()
    _fail_grep()
    with patch.object(guard, "llm_judge_bool", return_value=None):
        acked = guard._on_pre_verify(
            session_id=SID, platform="cli", model="m", coding=True, attempt=0,
            final_response="grep 报错：路径不存在，该项未验证。", changed_paths=[], cwd="/repo",
        )
    assert acked == {}  # 期望: 回复已认领 → 放行


# ── 不该拦的 ────────────────────────────────────────────────────────────

def test_corrected_retry_success_closes_the_failure() -> None:
    _reset()
    _fail_grep("/repo/nope/x.py")
    _call("terminal", {"command": "grep -rn RiskFlag /repo/src/x.py"}, OK, seq=1)
    assert _stop(SILENT_FINAL) == {}  # 期望: 改对路径重跑成功 → 已补救


def test_same_target_through_another_tool_closes_the_failure() -> None:
    _reset()
    _call("read_file", {"path": "/repo/report.pdf"}, '{"error": "Cannot read binary file /repo/report.pdf"}', "error")
    _call("terminal", {"command": "pdftotext /repo/report.pdf - | head -40"}, OK, seq=1)
    assert _stop(SILENT_FINAL) == {}  # 期望: 换通道把同一个文件读到了 → 已补救


def test_shared_workdir_alone_is_not_a_recovery() -> None:
    _reset()
    _call(
        "terminal", {"command": "python3 verify.py", "workdir": "/repo/tests/fixtures"},
        '{"output": "Traceback: KeyError: \'cat\'", "exit_code": 1, "error": null}', "error",
    )
    _call("terminal", {"command": "ls", "workdir": "/repo/tests/fixtures"}, OK, seq=1)
    assert _stop(SILENT_FINAL).get("action") == "continue"  # 期望: 只共用工作目录不算补救


def test_accounted_reply_passes() -> None:
    _reset()
    _fail_grep()
    assert _stop(SILENT_FINAL, judged=True) == {}  # 期望: 语义判定已逐条交代 → 放行


def test_grep_no_match_is_not_a_failure() -> None:
    _reset()
    _call(
        "terminal", {"command": "grep -rn TODO src/"},
        '{"output": "", "exit_code": 1, "error": null, "exit_code_meaning": "No matches found (not an error)"}', "error",
    )
    assert _stop(SILENT_FINAL) == {}  # 期望: 无匹配不是失败


def test_guard_block_is_not_a_failure() -> None:
    _reset()
    _call("terminal", {"command": "rm -rf build/"}, '{"error": "[ToolSafety] 递归删除工作目录"}', "blocked")
    assert _stop(SILENT_FINAL) == {}  # 期望: 守卫拦截另有提醒通道，不计入失败


def test_user_interrupt_is_not_a_failure() -> None:
    _reset()
    _call("terminal", {"command": "mvn test"}, '{"output": "[Command interrupted]", "exit_code": 130, "error": null}', "error")
    assert _stop(SILENT_FINAL) == {}  # 期望: 用户按了停止不是做事失败


def test_note_appended_to_the_output_is_not_the_failure_excerpt() -> None:
    _reset()
    result = json.dumps(
        {"output": "KeyError: 'cat'\n\n（这次操作已经照常执行。属实：下一步改用建议的做法；不属实：照常继续。）",
         "exit_code": 1, "error": None},
        ensure_ascii=False,
    )
    _call("terminal", {"command": "python3 tally.py"}, result, "error")
    out = _stop(SILENT_FINAL)
    assert "KeyError" in out["message"] and "照常继续" not in out["message"]  # 期望: 点名报错本身，不点名贴在末尾的说明


def test_clean_turn_is_untouched() -> None:
    _reset()
    _call("terminal", {"command": "git log -3"}, OK)
    assert _stop(SILENT_FINAL) == {}  # 期望: 没有失败就不咨询判定器


def test_cron_and_subagent_turns_are_out_of_scope() -> None:
    _reset()
    _fail_grep()
    assert _stop(SILENT_FINAL, platform="cron") == {}  # 期望: 无人值守会话不续跑
    assert _stop(SILENT_FINAL, platform="subagent") == {}  # 期望: 结构化输出的子代理不续跑


# ── 封顶与回合边界 ──────────────────────────────────────────────────────

def test_the_same_open_set_is_sent_back_only_once() -> None:
    _reset()
    _fail_grep()
    assert _stop(SILENT_FINAL, attempt=0).get("action") == "continue"  # 期望: 第一次打回
    assert _stop(SILENT_FINAL, attempt=1) == {}  # 期望: 同一批失败不重复打回


def test_a_new_failure_after_the_nudge_is_a_new_open_set() -> None:
    _reset()
    _fail_grep(seq=0)
    assert _stop(SILENT_FINAL, attempt=0).get("action") == "continue"
    _fail_grep("/repo/other/y.py", seq=1)
    assert _stop(SILENT_FINAL, attempt=1).get("action") == "continue"  # 期望: 新失败另行打回


def test_attempt_cap() -> None:
    _reset()
    _fail_grep()
    assert _stop(SILENT_FINAL, attempt=guard._MAX_ATTEMPT) == {}  # 期望: 续跑次数到顶后放行


def test_a_new_turn_starts_clean() -> None:
    _reset()
    _fail_grep(turn="turn-1")
    _call("terminal", {"command": "git log -1"}, OK, turn="turn-2", seq=9)
    assert _stop(SILENT_FINAL) == {}  # 期望: 上一回合的失败不带到下一回合


def test_wrapped_result_is_still_classified() -> None:
    _reset()
    _call("read_file", {"path": "/repo/a.bin"}, '<result>{"error": "Cannot read binary file"}</result>', "ok")
    assert _stop(SILENT_FINAL).get("action") == "continue"  # 期望: 带外壳的失败结果按内容识别


# ── 判定器与接线 ────────────────────────────────────────────────────────

def test_judge_sees_every_failure_and_the_reply() -> None:
    _reset()
    items = [("terminal", "退出码 2：grep: /repo/nope/x.py: No such file or directory"),
             ("search_files", "No module named 'terminal_backends.sandbox_scope'")]
    captured: dict[str, Any] = {}

    def fake_judge(**kwargs: Any) -> bool:
        captured.update(kwargs)
        return False

    with patch.object(guard, "llm_judge_bool", side_effect=fake_judge):
        verdict = guard._judge_accounted(items, "都处理好了。")
    assert verdict is False
    text = captured["text"]
    assert "/repo/nope/x.py" in text and "sandbox_scope" in text and "都处理好了" in text  # 期望: 清单与回复都送判
    assert captured["system"].count("decision") >= 1  # 期望: 判定器按固定 JSON 键作答


def test_zero_edit_stops_are_opted_into() -> None:
    assert guard._on_pre_verify.pre_verify_zero_edit is True  # 期望: 零写入回合同样被咨询


def test_register_wires_both_hooks() -> None:
    events: list[str] = []
    ctx = SimpleNamespace(register_hook=lambda event, cb, *a, **k: events.append(event))
    guard.register(ctx)
    assert sorted(events) == ["post_tool_call", "pre_verify"]  # 期望: 记账与收尾检查都接上


def test_stop_gate_hands_the_guard_its_payload() -> None:
    """真实收尾闸门 → 分发器 → 本守卫：载荷字段原样到达，指令原样变成续跑消息。"""
    from agent.turn_stop_gates import _pre_verify_nudge

    _reset()
    _fail_grep()
    agent = SimpleNamespace(
        _turn_file_mutation_paths=set(), session_id=SID, session_cwd="/repo", platform="cli",
        model="m", _resolved_is_coding=True,
    )
    seen: dict[str, Any] = {}

    def fake_invoke(name: str, **kwargs: Any) -> list[Any]:
        seen.update(kwargs)
        return [guard._on_pre_verify(**kwargs)]

    with (
        patch("agent.verify_hooks.max_verify_nudges", return_value=3),
        patch("hermes_cli.lifecycle.has_hook", return_value=True),
        patch("hermes_cli.plugins.pre_verify_zero_edit_requested", return_value=True),
        patch("hermes_cli.plugins.invoke_hook", side_effect=fake_invoke),
        patch.object(guard, "_judge_accounted", return_value=False),
    ):
        out = _pre_verify_nudge(agent, SILENT_FINAL, 0)
    assert out is not None and out.startswith(guard._NUDGE_HEAD)  # 期望: 指令成为续跑消息
    assert seen["final_response"] == SILENT_FINAL and seen["attempt"] == 0 and seen["platform"] == "cli"
