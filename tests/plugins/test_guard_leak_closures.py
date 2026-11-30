"""Leak closures for the three guards that keep the right to veto.

Each case is a command that used to pass a veto guard without meeting its contract, paired with
the legitimate command that must keep passing. Effect, authority and undoability decide:
a write the guard cannot vouch for is blocked; a reproducible or in-scope action is not.
"""

from __future__ import annotations

import os

from plugins.discipline import db_safety
from plugins.discipline import tool_safety
from plugins.guards import db_target_audit as dta

_TWO_ENDPOINTS = ["localhost:5416", "localhost:15416"]


def _audit(command: str, monkeypatch):
    monkeypatch.setattr(dta, "_active_pg_endpoints", lambda: list(_TWO_ENDPOINTS))
    return dta.on_pre_tool_call(tool_name="terminal", args={"command": command})


# ── db_target_audit: the waiver must be the flagged segment's own trailing comment ──────

def test_waiver_inside_the_sql_string_does_not_waive(monkeypatch):
    assert _audit('psql -h localhost -p 5416 -c "DELETE FROM t /* # dbtarget-ok: x */"', monkeypatch) is not None  # 期望: 拦


def test_waiver_on_another_segment_does_not_waive(monkeypatch):
    assert _audit('echo "# dbtarget-ok: 已对账" ; psql -h localhost -p 5416 -c "DELETE FROM t"', monkeypatch) is not None  # 期望: 拦


def test_waiver_without_a_reason_does_not_waive(monkeypatch):
    assert _audit("psql -h localhost -p 5416 -c 'DELETE FROM t'  # dbtarget-ok", monkeypatch) is not None  # 期望: 拦


def test_waiver_with_reason_on_the_flagged_segment_waives(monkeypatch):
    assert _audit("psql -h localhost -p 5416 -c 'DELETE FROM t'  # dbtarget-ok: 已与消费进程对账", monkeypatch) is None  # 期望: 放


def test_write_verb_is_matched_as_a_whole_word_in_the_sql_only():
    read = dta._segment_tokens("psql -h localhost -p 5416 -c 'SELECT * FROM updates'")
    assert dta._is_db_write_segment(read) is False  # 期望: 放——表名含 update 字样不是写
    write = dta._segment_tokens("psql -h localhost -p 5416 -c \"DELETE FROM t WHERE note='never update this'\"")
    assert dta._is_db_write_segment(write) is True  # 期望: 拦——首词是写动词


def test_mysql_write_with_explicit_host_is_a_write_segment():
    seg = dta._segment_tokens("mysql -h 10.0.0.1 -P 3306 -e 'DELETE FROM t'")
    assert dta._is_db_write_segment(seg) is True  # 期望: 拦——mysql 写也在射程


# ── db_safety: only a successful, write-free schema command confirms the schema ──────────

_DB_SID = iter(f"s-db-{n}" for n in range(100))


def _db(command: str, sid: str):
    return db_safety.on_pre_tool_call(tool_name="terminal", args={"command": command}, session_id=sid)


def _db_post(command: str, sid: str, status: str = "ok"):
    db_safety.on_post_tool_call(tool_name="terminal", args={"command": command}, session_id=sid,
                                result="out", status=status)


def test_prose_mentioning_a_schema_command_does_not_confirm():
    sid = next(_DB_SID)
    _db_post("grep -n '\\\\dt' README.md", sid)
    assert _db("psql -c 'DELETE FROM t WHERE id=1'", sid) is not None  # 期望: 拦——文本里提到确认不算确认


def test_failed_schema_command_does_not_confirm():
    sid = next(_DB_SID)
    _db_post("psql -c '\\dt'", sid, status="error")
    assert _db("psql -c 'DELETE FROM t WHERE id=1'", sid) is not None  # 期望: 拦——确认命令没跑成功


def test_confirmation_and_write_in_one_command_does_not_confirm():
    sid = next(_DB_SID)
    _db_post("psql -c '\\dt'; psql -c 'DELETE FROM t'", sid)
    assert _db("psql -c 'DELETE FROM t WHERE id=1'", sid) is not None  # 期望: 拦——写入先于确认结果返回


def test_write_after_a_non_db_prefix_is_still_checked():
    assert _db("cd /srv/app && psql -c 'DELETE FROM t WHERE id=1'", next(_DB_SID)) is not None  # 期望: 拦——换个开头不绕过


def test_successful_schema_command_confirms_and_the_write_passes():
    sid = next(_DB_SID)
    _db_post("psql -c '\\dt'", sid)
    assert _db("psql -c 'UPDATE t SET x=1'", sid) is None  # 期望: 放——真确认过


def test_the_write_free_confirmation_command_itself_may_run():
    assert _db("psql -c '\\dt'", next(_DB_SID)) is None  # 期望: 放——确认命令本身不拦


# ── tool_safety: recursive delete of an existing, non-reproducible directory outside scope ──

def _scope(monkeypatch, tmp_path) -> None:
    """ cwd=<tmp>/project, TMPDIR=<tmp>/tmpdir — both inside the pytest tmp, ``elsewhere`` is outside both."""
    project = tmp_path / "project"
    tmpdir = tmp_path / "tmpdir"
    project.mkdir(exist_ok=True)
    tmpdir.mkdir(exist_ok=True)
    monkeypatch.chdir(project)
    monkeypatch.setenv("TMPDIR", str(tmpdir))
    # tempfile caches the temp dir at first use: point it at the isolated one explicitly
    monkeypatch.setattr(tool_safety.tempfile, "gettempdir", lambda: str(tmpdir))
    # the harness tmp lives under /private/var/tmp (a throwaway prefix): pretend it is not,
    # so ``elsewhere`` stands for a real directory nothing recreates
    monkeypatch.setattr(tool_safety, "SCRATCH_PATH_PREFIXES", ())
    monkeypatch.setattr(tool_safety, "path_is_scratch", lambda _path: False)


def _rm(command: str, sid: str = "s-rm"):
    return tool_safety.on_pre_tool_call(tool_name="terminal", args={"command": command}, session_id=sid)


def test_recursive_delete_of_an_existing_dir_outside_scope_is_blocked(monkeypatch, tmp_path):
    _scope(monkeypatch, tmp_path)
    victim = tmp_path / "elsewhere" / "customer_data"
    victim.mkdir(parents=True)
    assert _rm(f"rm -rf {victim}") is not None  # 期望: 拦——删了找不回


def test_recursive_delete_with_r_alone_is_blocked_too(monkeypatch, tmp_path):
    _scope(monkeypatch, tmp_path)
    victim = tmp_path / "elsewhere" / "customer_data"
    victim.mkdir(parents=True)
    assert _rm(f"rm -r {victim}") is not None  # 期望: 拦——没有 f 也是递归删


def test_reproducible_dirs_may_be_deleted_anywhere(monkeypatch, tmp_path):
    _scope(monkeypatch, tmp_path)
    for name in ("node_modules", "target", "__pycache__"):
        victim = tmp_path / "elsewhere" / "proj" / name
        victim.mkdir(parents=True)
        assert _rm(f"rm -rf {victim}", sid=f"s-rm-{name}") is None, name  # 期望: 放——能重新生成


def test_delete_inside_the_working_directory_is_allowed(monkeypatch, tmp_path):
    _scope(monkeypatch, tmp_path)
    victim = tmp_path / "project" / "scratch_notes"
    victim.mkdir()
    assert _rm(f"rm -rf {victim}") is None  # 期望: 放——工作目录内


def test_delete_inside_the_temp_directory_is_allowed(monkeypatch, tmp_path):
    _scope(monkeypatch, tmp_path)
    victim = tmp_path / "tmpdir" / "probe_dir"
    victim.mkdir()
    assert _rm(f"rm -rf {victim}") is None  # 期望: 放——临时目录内


def test_rm_outside_command_position_is_untouched(monkeypatch, tmp_path):
    _scope(monkeypatch, tmp_path)
    victim = tmp_path / "elsewhere" / "customer_data"
    victim.mkdir(parents=True)
    assert _rm(f"git rm -r {victim}") is None  # 期望: 放——git rm 只动受版本管理的文件
    assert _rm(f"echo rm -rf {victim}") is None  # 期望: 放——只是打印文字
    assert _rm(f"cd {tmp_path / 'elsewhere'} && rm -rf {victim}") is not None  # 期望: 拦——连接符后是命令位


def test_delete_of_a_path_that_does_not_exist_is_allowed(monkeypatch, tmp_path):
    _scope(monkeypatch, tmp_path)
    assert _rm(f"rm -rf {tmp_path / 'elsewhere' / 'nope'}") is None  # 期望: 放——没有东西可丢


def test_non_recursive_delete_of_a_file_is_untouched(monkeypatch, tmp_path):
    _scope(monkeypatch, tmp_path)
    victim = tmp_path / "elsewhere" / "note.txt"
    victim.parent.mkdir(parents=True)
    victim.write_text("x", encoding="utf-8")
    assert _rm(f"rm {victim}") is None  # 期望: 放——单个文件不在本条射程
    assert os.path.exists(victim)  # 期望: 判定函数不删文件


def test_segment_with_a_stated_authorisation_passes(monkeypatch, tmp_path):
    _scope(monkeypatch, tmp_path)
    victim = tmp_path / "elsewhere" / "customer_data"
    victim.mkdir(parents=True)
    assert _rm(f"rm -rf {victim}  # rmscope-ok: 本次任务的清理对象") is None  # 期望: 放——写明理由的授权
    assert _rm(f"rm -rf {victim}  # rmscope-ok") is not None  # 期望: 拦——没有理由不算授权
    assert _rm(f"echo '# rmscope-ok: x' ; rm -rf {victim}") is not None  # 期望: 拦——别处的注释不算授权
