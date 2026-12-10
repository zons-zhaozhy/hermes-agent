"""两道有否决权的门禁对「代码执行」工具的覆盖（先红后绿）。

规则来源（独立期望）：「查库前先看表结构」与「工具失败后先处理报错」针对的是动作，
不是某个工具。2026-12-11 实证：两条查库代码经代码执行工具发出，列名凭印象写错
而失败，两道门禁都只认终端命令，既没在事前拦、也没在失败后登记提醒。
期望值从这条规则推导，不从实现反推。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from plugins.discipline import db_safety
from plugins.discipline import no_guessing

_SID = iter(f"s-code-{n}" for n in range(200))


@pytest.fixture(autouse=True)
def _own_ledger(tmp_path, monkeypatch):
    """拦截会往前科档记一笔；用例只能记在自己的临时目录，不污染真实的前科档。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

_GUESS_COLUMNS = (
    "import sqlite3\n"
    "db = sqlite3.connect('file:state.db?mode=ro', uri=True)\n"
    "db.execute('SELECT status FROM sessions WHERE id=1').fetchall()\n"
)

_LOOKED_FIRST = (
    "import sqlite3\n"
    "db = sqlite3.connect('file:state.db?mode=ro', uri=True)\n"
    "cols = [r[1] for r in db.execute('PRAGMA table_info(sessions)')]\n"
    "print(cols)\n"
    "db.execute('SELECT last_activity_at FROM sessions WHERE id=1').fetchall()\n"
)

_LOOKUP_ONLY = (
    "import sqlite3\n"
    "db = sqlite3.connect('file:state.db?mode=ro', uri=True)\n"
    "print([r[1] for r in db.execute('PRAGMA table_info(sessions)')])\n"
)


def _pre(code: str, sid: str):
    return db_safety.on_pre_tool_call(tool_name="execute_code", args={"code": code}, session_id=sid)


def _post(code: str, sid: str, status: str = "ok"):
    db_safety.on_post_tool_call(
        tool_name="execute_code", args={"code": code}, session_id=sid,
        result={"output": "", "exit_code": 0 if status == "ok" else 1}, status=status,
    )


# ── 查库前先看表结构：代码执行工具 ─────────────────────────────────────

def test_code_querying_a_table_without_looking_is_blocked():
    sid = next(_SID)
    blocked = _pre(_GUESS_COLUMNS, sid)
    assert blocked is not None and blocked.get("action") == "block", (  # 期望: 拦
        f"表={db_safety._code_tables(_GUESS_COLUMNS)} "
        f"已确认={db_safety._get_confirmed_tables(sid)} "
        f"检查={db_safety._check_code(_GUESS_COLUMNS, sid)}"
    )
    assert "sessions" in blocked["message"]


def test_code_that_looks_first_passes():
    sid = next(_SID)
    assert _pre(_LOOKED_FIRST, sid) is None  # 期望: 放——同一段代码先看了列


def test_table_looked_up_earlier_in_the_session_stays_confirmed():
    sid = next(_SID)
    _post(_LOOKUP_ONLY, sid)
    assert _pre(_GUESS_COLUMNS, sid) is None  # 期望: 放——本会话已看过这张表的列


def test_failed_lookup_confirms_nothing():
    sid = next(_SID)
    _post(_LOOKUP_ONLY, sid, status="error")
    assert _pre(_GUESS_COLUMNS, sid) is not None  # 期望: 拦——看表结构那一步自己失败了


def test_import_statement_is_not_sql():
    sid = next(_SID)
    code = "from agent.sessions import load\nprint(load('status'))\n"
    assert _pre(code, sid) is None  # 期望: 放——导入语句里的 from 不是 SQL


def test_comment_line_mentioning_a_table_is_not_sql():
    sid = next(_SID)
    code = _LOOKED_FIRST + "# select from audit_log after this\n"
    assert _pre(code, sid) is None  # 期望: 放——注释里提到别的表不算查它


def test_waiver_with_a_reason_passes():
    sid = next(_SID)
    code = _GUESS_COLUMNS + "# dbschema-ok: 表结构在本段上一条查询结果里已逐列看过\n"
    assert _pre(code, sid) is None  # 期望: 放——带理由的豁免


def test_sqlite_catalog_tables_need_no_lookup():
    sid = next(_SID)
    code = (
        "import sqlite3\n"
        "db = sqlite3.connect('file:state.db?mode=ro', uri=True)\n"
        "db.execute('SELECT name FROM sqlite_master').fetchall()\n"
        "db.execute('SELECT 1 FROM DUAL').fetchall()\n"
    )
    assert _pre(code, sid) is None  # 期望: 放——系统目录表与无目标的探测不用先看


def test_terminal_path_unchanged():
    sid = next(_SID)
    out = db_safety.on_pre_tool_call(
        tool_name="terminal", args={"command": "sqlite3 state.db 'SELECT status FROM sessions'"},
        session_id=sid,
    )
    assert out is not None and out.get("action") == "block"  # 期望: 拦——终端那一路照旧


# ── 失败后先处理报错：代码执行工具 ─────────────────────────────────────

def _ng_pre(code: str, sid: str):
    return no_guessing._on_pre_tool_call(tool_name="execute_code", args={"code": code}, session_id=sid)


def _ng_post(code: str, sid: str, status: str, error=None):
    no_guessing._on_post_tool_call(
        tool_name="execute_code", args={"code": code}, session_id=sid,
        result={"output": "", "exit_code": 1 if status == "error" else 0, "error": error},
        status=status,
    )


def _ng_llm(sid: str):
    return no_guessing._on_pre_llm_call(session_id=sid)


def test_failed_code_sets_the_reminder(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    sid = next(_SID)
    _ng_post("db.execute('SELECT nope FROM t')", sid, "error", "OperationalError: no such column: nope")
    out = _ng_llm(sid)
    assert out and "刚才的工具调用失败" in out["context"]  # 期望: 下一次模型调用前收到提醒


def test_successful_code_sets_no_reminder():
    sid = next(_SID)
    _ng_post("print(1)", sid, "ok")
    assert _ng_llm(sid) == {}  # 期望: 无提醒


def test_identical_code_resent_after_failure_is_blocked(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    sid = next(_SID)
    code = "db.execute('SELECT status FROM sessions WHERE id=1')\n"
    _ng_post(code, sid, "error", "OperationalError: no such column: status")
    out = _ng_pre(code, sid)
    assert out and out.get("action") == "block"  # 期望: 拦——逐字相同的代码不许原样重发


def test_changed_code_after_failure_passes(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    sid = next(_SID)
    _ng_post("db.execute('SELECT status FROM sessions WHERE id=1')\n", sid, "error", "x")
    out = _ng_pre("print([r[1] for r in db.execute('PRAGMA table_info(sessions)')])\n", sid)
    assert out == {}  # 期望: 放——改过的代码不受「原样重发」约束
