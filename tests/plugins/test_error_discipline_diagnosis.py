# testlv-ok: 被测对象是拦截判定函数，命令字符串里的网址与状态码只是入参，不是接口断言
"""error_discipline blocks trial-and-error, not diagnosis.

After two consecutive errors the guard asks for a diagnosis. A diagnosis is a *different*
command that reads state (schema, logs, history) — blocking it deadlocks the agent on the
very step the guard demands. What it must still block is a near-repeat of a command that
just failed.
"""

from __future__ import annotations

from typing import Any

from plugins._shared_state import clear_session
from plugins.discipline import error_discipline

SID = "test-error-discipline-diagnosis"

FAILED_QUERY = 'psql "$DATABASE_URL" -Atc "select count(*) from users"'
EXIT_2 = '{"output": "ERROR: relation \\"users\\" does not exist", "exit_code": 2}'


def _reset() -> None:
    clear_session(SID)


def _run(command: str, result: Any) -> None:
    error_discipline.on_post_tool_call(
        session_id=SID, tool_name="terminal", args={"command": command}, result=result, status=""
    )


def _two_failures() -> None:
    _run(FAILED_QUERY, EXIT_2)
    _run(FAILED_QUERY, EXIT_2)


def test_a_different_command_that_reads_state_is_not_blocked() -> None:
    _reset()
    _two_failures()

    for diagnosis in (
        'psql "$DATABASE_URL" -c "\\\\d users"',
        "docker exec db psql -U app -d app -c '\\dt'",
        "git log -5 --oneline -- apps/api/users.py",
        "curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health",
        "ssh deploy@10.0.0.4 'tail -n 80 /var/log/app/error.log'",
    ):
        verdict = error_discipline.on_pre_tool_call(session_id=SID, tool_name="terminal", args={"command": diagnosis})
        assert verdict is None, diagnosis


def test_a_near_repeat_of_the_failed_command_is_still_blocked() -> None:
    _reset()
    _two_failures()

    verdict = error_discipline.on_pre_tool_call(
        session_id=SID,
        tool_name="terminal",
        args={"command": 'psql "$DATABASE_URL" -Atc "select count(*) from Users"'},
    )

    assert verdict is not None and "未诊断" in verdict["message"]


def test_diagnosis_queries_that_share_the_connection_prefix_are_not_blocked() -> None:
    _reset()
    _two_failures()

    for diagnosis in ('psql "$DATABASE_URL" -c "\\\\d users"', 'psql "$DATABASE_URL" -Atc "select version()"'):
        verdict = error_discipline.on_pre_tool_call(session_id=SID, tool_name="terminal", args={"command": diagnosis})
        assert verdict is None, diagnosis


def test_small_variations_of_the_failed_query_are_still_blocked() -> None:
    _reset()
    _two_failures()

    for variation in (
        'psql "$DATABASE_URL" -Atc "select count(*) from orders"',
        'psql "$DATABASE_URL" -Atc "select count(*) from users limit 1"',
        'psql "$DATABASE_URL" -Atc "select id from users"',
    ):
        verdict = error_discipline.on_pre_tool_call(session_id=SID, tool_name="terminal", args={"command": variation})
        assert verdict is not None, variation


def test_the_same_failed_command_is_still_blocked() -> None:
    _reset()
    _two_failures()

    verdict = error_discipline.on_pre_tool_call(
        session_id=SID, tool_name="terminal", args={"command": FAILED_QUERY}
    )

    assert verdict is not None and "未诊断" in verdict["message"]


def test_block_message_says_to_switch_to_a_different_command() -> None:
    _reset()
    _two_failures()

    verdict = error_discipline.on_pre_tool_call(
        session_id=SID, tool_name="terminal", args={"command": FAILED_QUERY}
    )

    assert verdict is not None and "换一条不同的命令" in verdict["message"]


def test_readonly_delegates_to_shared_semantics() -> None:
    """只读判定委托公共语义层：SSH 包裹的远端只读命令仍算只读，带重定向的 cat 不算。"""
    assert error_discipline._is_readonly_terminal("ssh deploy@10.0.0.4 'tail -n 80 /var/log/app/error.log'") is True
    assert error_discipline._is_readonly_terminal("docker logs app 2>&1 | tail -50") is True
    assert error_discipline._is_readonly_terminal("cat app.log > out.txt") is False


def test_null_exit_code_is_unknown_not_a_format_error(caplog) -> None:
    """`{"exit_code": null, "error": "process killed"}` 是合法的「退出码未知」,不得报格式错误。"""
    import logging

    body = '{"output": "", "exit_code": null, "error": "process killed"}'
    with caplog.at_level(logging.WARNING, logger="plugins.discipline.error_discipline"):
        assert error_discipline._extract_exit_code(body) is None  # 期望: 未知即 None
    assert "malformed JSON" not in caplog.text  # 期望: 空值不是格式错误
    assert error_discipline._extract_exit_code('{"exit_code": 2}') == 2  # 期望: 正常整数不受影响
    assert error_discipline._extract_exit_code('{"exit_code": "3"}') == 3  # 期望: 字符串数字仍被接受
    with caplog.at_level(logging.WARNING, logger="plugins.discipline.error_discipline"):
        assert error_discipline._extract_exit_code('{"exit_code": true}') is None  # 期望: 布尔不是退出码
    assert "malformed JSON" not in caplog.text
