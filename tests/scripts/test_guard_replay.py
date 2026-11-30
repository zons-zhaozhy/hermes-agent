"""Behaviour tests for scripts/guard_replay.py: what counts as a block and how it is re-judged."""

import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("guard_replay", Path(__file__).resolve().parents[2] / "scripts" / "guard_replay.py")
assert SPEC is not None and SPEC.loader is not None
gr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gr)

SCHEMA = """
CREATE TABLE messages (
  id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, tool_call_id TEXT,
  tool_calls TEXT, tool_name TEXT, timestamp REAL
)
"""


def _assistant_row(call_id: str, name: str, args: dict) -> tuple:
    return ("assistant", None, json.dumps([{"id": call_id, "function": {"name": name, "arguments": json.dumps(args)}}]), None, "assistant")


def _tool_row(call_id: str, content: str) -> tuple:
    return ("tool", call_id, None, content, call_id)


def _fill(db: Path, rows: list[tuple]) -> None:
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)
    for role, tool_call_id, tool_calls, content, tool_name in rows:
        con.execute("INSERT INTO messages(session_id,role,content,tool_call_id,tool_calls,tool_name,timestamp) VALUES(?,?,?,?,?,?,1)",
                    ("s1", role, content, tool_call_id, tool_calls, tool_name))
    con.commit()
    con.close()


def test_tool_output_prefix_and_compressor_placeholder_are_not_blocks() -> None:
    """`[terminal] ran ...` is the tool's own prefix and `[Duplicate tool output ...]` is the compressor."""
    assert gr.parse_block_tag("[terminal] ran `ls`", "terminal") is None
    assert gr.parse_block_tag("[Duplicate tool output — same content]", "patch") is None
    assert gr.parse_block_tag("[ErrorDiscipline] 连续失败后未诊断", "terminal") == "ErrorDiscipline"
    structured = json.dumps({"error": "[PreWriteGuard] 调查未完成"})
    assert gr.parse_block_tag(structured, "write_file") == "PreWriteGuard"


def test_output_demoted_notice_is_not_a_guard_block() -> None:
    """「工具输出过大已转存」是运行时的系统提示,不是守卫拦截。"""
    notice = "[terminal output demoted at compaction — full output saved to a file] "
    assert gr.parse_block_tag(notice, "terminal") is None  # 期望: 系统提示不算拦截
    assert gr.parse_block_tag("[read_file output demoted at compaction — saved]", "read_file") is None  # 期望: 同上
    wrapped = "[process_manage output demoted at compaction — full output saved]"
    assert gr.parse_block_tag(wrapped, "tool_call") is None  # 期望: 经包装调用的工具名对不上也不算拦截
    assert gr.parse_block_tag("[ErrorDiscipline] 未诊断", "terminal") == "ErrorDiscipline"  # 期望: 真拦截不受影响


def test_block_loader_pairs_each_block_with_its_original_arguments(tmp_path: Path) -> None:
    """Blocks carry the call's args; non-block results are skipped."""
    db = tmp_path / "state.db"
    _fill(db, [
        _assistant_row("c1", "write_file", {"path": "/tmp/probe.py", "content": "x"}),
        _tool_row("c1", "[PreWriteGuard] 调查未完成"),
        _assistant_row("c2", "terminal", {"command": "ls"}),
        _tool_row("c2", "[terminal] ran `ls`"),
    ])
    con = sqlite3.connect(db)
    blocks = gr.load_blocks(con, since=0)
    assert [b["guard"] for b in blocks] == ["PreWriteGuard"]
    assert blocks[0]["path"] == "/tmp/probe.py"
    con.close()


def test_scratch_replay_counts_throwaway_targets_separately(tmp_path: Path) -> None:
    """A block on a throwaway path is reported as released by location; a workspace path is not."""
    db = tmp_path / "state.db"
    _fill(db, [
        _assistant_row("c1", "write_file", {"path": "/tmp/probe.py", "content": "x"}),
        _tool_row("c1", "[ReadThink Gate — 调查门禁] 未读"),
        _assistant_row("c2", "write_file", {"path": "/repo/work/app.py", "content": "x"}),
        _tool_row("c2", "[ReadThink Gate — 调查门禁] 未读"),
        _assistant_row("c3", "terminal", {"command": "make"}),
        _tool_row("c3", "[test_discipline] 禁止裸 make"),
    ])
    con = sqlite3.connect(db)
    result = gr.replay_scratch_writes(gr.load_blocks(con, since=0))
    assert result["total"] == 2  # 期望: 只数带路径的文件写
    assert result["now_scratch"] == 1  # 期望: /tmp 目标今天算一次性位置
    assert result["by_guard"] == {"ReadThink Gate — 调查门禁": 1}
    con.close()


def test_error_discipline_replay_releases_a_diagnosis_and_keeps_a_retry() -> None:
    """Two identical failures then a different read command: the retry stays blocked, the diagnosis is released."""
    failed = {"command": 'psql "$DATABASE_URL" -Atc "select count(*) from users"'}
    failed_result = json.dumps({"output": "ERROR: relation does not exist", "exit_code": 2})
    rows: list[tuple] = []
    for index in (1, 2):
        rows += [_assistant_row(f"f{index}", "terminal", failed), _tool_row(f"f{index}", failed_result)]
    rows += [_assistant_row("r1", "terminal", failed), _tool_row("r1", "[ErrorDiscipline] 未诊断")]
    rows += [_assistant_row("d1", "terminal", {"command": "docker logs app 2>&1 | tail -50"}),
             _tool_row("d1", "[ErrorDiscipline] 未诊断")]
    blocks = [
        {"session_id": "s1", "msg_id": 6, "call_id": "r1", "guard": "ErrorDiscipline", "tool_name": "terminal",
         "args_json": json.dumps(failed), "path": ""},
        {"session_id": "s1", "msg_id": 8, "call_id": "d1", "guard": "ErrorDiscipline", "tool_name": "terminal",
         "args_json": json.dumps({"command": "docker logs app 2>&1 | tail -50"}), "path": ""},
    ]

    class _FakeCon:
        def execute(self, sql: str, params: tuple) -> list[tuple]:
            return [(r[0], r[1], r[2], r[3]) for r in rows]

    result = gr.replay_error_discipline(_FakeCon(), blocks)  # type: ignore[arg-type]
    assert result["kept"] == [failed["command"]]  # 期望: 与失败命令相同的重发仍拦
    assert result["released"] == ["docker logs app 2>&1 | tail -50"]  # 期望: 诊断命令不再拦


@pytest.mark.parametrize("bad", ["[", "{not json", "{\"error\": 0}"])
def test_unparseable_results_are_skipped(bad: str) -> None:
    assert gr.parse_block_tag(bad, "terminal") is None
