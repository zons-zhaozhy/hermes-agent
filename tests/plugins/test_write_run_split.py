# red-ok: 新模块与新测试同批落地；先红已单独实测——模块不存在时本文件收集即报 ModuleNotFoundError（退出码 2 非退出码 1，故不走自动红过）
"""guards.write_run_split 行为契约测试。

背景（会话记录库实测，近 14 天）：写入工具已报语法/缩进错误却仍以
success=true 落盘的写入 259 次；同一批里「写文件 + 跑测试」并行发出，写的结果
没人看，测试必挂一轮。本套件断言：带着语法错误的文件不再被拿去运行；干净写入、
与写入无关的运行、后台长跑、定时会话都不受影响。
"""

import json

import pytest

from plugins.guards import write_run_split


@pytest.fixture(autouse=True)
def fresh_session():
    """每个用例独立会话，状态不串。"""
    sid = "s-write-run-split"
    write_run_split.get_session_state(sid, namespace=write_run_split._STATE_PREFIX).clear()
    yield sid
    write_run_split.get_session_state(sid, namespace=write_run_split._STATE_PREFIX).clear()


def _write(path, lint_status="ok", lint_output=""):
    return {
        "tool_name": "patch",
        "args": {"path": path, "old_string": "a", "new_string": "b"},
        "session_id": "s-write-run-split",
        "result": json.dumps({"success": True, "lint": {"status": lint_status, "output": lint_output}}),
    }


def _run(command, **extra):
    return write_run_split.on_pre_tool_call(
        tool_name="terminal", args={"command": command, **extra}, session_id="s-write-run-split",
    )


def _batch(*calls):
    return write_run_split.on_pre_tool_batch(
        tool_calls=[{"name": n, "args": a} for n, a in calls], session_id="s-write-run-split",
    )


PY = "/work/aml/tools/run_db_sql.py"


def test_clean_write_then_run_is_not_blocked():
    write_run_split.on_post_tool_call(**_write(PY))
    assert _run(f"python {PY}") is None


def test_syntax_broken_file_cannot_be_run_until_fixed():
    write_run_split.on_post_tool_call(**_write(PY, "error", "SyntaxError: invalid character '：' (U+FF1A) (line 119)"))
    verdict = _run(f"python {PY}")
    assert verdict is not None and verdict["action"] == "block"
    assert "SyntaxError" in verdict["message"] and "line 119" in verdict["message"]


def test_clean_rewrite_lifts_the_block():
    write_run_split.on_post_tool_call(**_write(PY, "error", "IndentationError: unexpected indent (line 83)"))
    assert _run(f"python {PY}") is not None
    write_run_split.on_post_tool_call(**_write(PY))
    assert _run(f"python {PY}") is None


def test_failed_write_keeps_the_earlier_verdict():
    """写入没成功（原文没匹配上）时，旧文件原样在盘上，判定不变。"""
    write_run_split.on_post_tool_call(**_write(PY, "error", "SyntaxError: '(' was never closed (line 235)"))
    failed = _write(PY)
    failed["result"] = json.dumps({"success": False, "error": "No match"})
    write_run_split.on_post_tool_call(**failed)
    assert _run(f"python {PY}") is not None


def test_relative_and_bare_name_match_the_broken_file():
    write_run_split.on_post_tool_call(**_write(PY, "error", "SyntaxError: bad (line 1)"))
    assert _run("python run_db_sql.py", cwd="/work/aml/tools") is not None
    assert _run("python tools/run_db_sql.py", cwd="/work/aml") is not None


def test_other_file_run_is_not_blocked():
    write_run_split.on_post_tool_call(**_write(PY, "error", "SyntaxError: bad (line 1)"))
    assert _run("python /work/aml/tools/other.py") is None


def test_directory_run_in_same_batch_as_broken_write_is_blocked():
    """命令里不出现文件名（跑整个 tests 目录）：只要同一批里有带语法错误的写入，就拦。"""
    _batch(("patch", {"path": PY}), ("terminal", {"command": "pytest tests/ -q"}))
    write_run_split.on_post_tool_call(**_write(PY, "error", "SyntaxError: bad (line 3)"))
    assert _run("pytest tests/ -q") is not None


def test_directory_run_in_a_later_batch_is_not_blocked():
    _batch(("patch", {"path": PY}), ("terminal", {"command": "pytest tests/ -q"}))
    write_run_split.on_post_tool_call(**_write(PY, "error", "SyntaxError: bad (line 3)"))
    _batch(("terminal", {"command": "pytest tests/ -q"}))
    assert _run("pytest tests/ -q") is None


def test_whole_file_write_with_syntax_error_blocks_batch_run_before_execution():
    """整文件写入：整批执行前就解析新内容，不等写入结果。"""
    _batch(("write_file", {"path": PY, "content": "def f(:\n    pass\n"}),
           ("terminal", {"command": "pytest tests/ -q"}))
    verdict = _run("pytest tests/ -q")
    assert verdict is not None and verdict["action"] == "block"
    assert "SyntaxError" in verdict["message"] and "line 1" in verdict["message"]


def test_whole_file_clean_write_does_not_block_batch_run():
    _batch(("write_file", {"path": PY, "content": "def f():\n    return 1\n"}),
           ("terminal", {"command": "pytest tests/ -q"}))
    assert _run("pytest tests/ -q") is None


def test_background_and_cron_are_exempt():
    write_run_split.on_post_tool_call(**_write(PY, "error", "SyntaxError: bad (line 1)"))
    assert _run(f"python {PY}", background=True) is None
    assert write_run_split.on_pre_tool_call(
        tool_name="terminal", args={"command": f"python {PY}"}, session_id="cron-night",
    ) is None


@pytest.mark.parametrize("command", [
    "cd /work/aml && unset PYTHONPATH && ../python/.venv/bin/python -m pytest tests/ -q",
    "export JAVA_HOME=$(/usr/libexec/java_home -v 21); mvn -o test -pl aml-kyc",
    "/Users/x/.venv/bin/python /private/var/t/probe.py",
    "node tools/check.js",
    "npm run build",
    "python3.11 -m py_compile a.py",
])
def test_run_shapes_are_recognized(command):
    assert write_run_split.is_run_command(command)


@pytest.mark.parametrize("command", [
    "git commit -m 'pytest 全过'",
    "ls tests; grep -rn pytest tests | head",
    "python --version",
    "python -m pytest --collect-only -q",
    "pytest -h",
    "npm install",
    "echo 'mvn test'",
    "cat run_db_sql.py",
])
def test_non_run_shapes_are_ignored(command):
    assert not write_run_split.is_run_command(command)
