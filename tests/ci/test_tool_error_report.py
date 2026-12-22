"""scripts/ci/tool_error_report.py: cluster real tool failures and diff against a snapshot."""
# red-ok: 测试与被测脚本同提交，改动前的代码上脚本不存在，只能收集报错而非断言失败

import importlib.util
import json
import sqlite3
import time
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "tool_error_report", Path(__file__).resolve().parents[2] / "scripts" / "ci" / "tool_error_report.py")
ter = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ter)


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(ter, "get_hermes_home", lambda: tmp_path)
    db = tmp_path / "state.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE messages (role TEXT, timestamp REAL, tool_name TEXT, tool_call_id TEXT, "
                 "content TEXT, tool_calls TEXT)")
    return conn, db


def _tool(conn, name, call_id, content, ts=None):
    conn.execute("INSERT INTO messages VALUES ('tool', ?, ?, ?, ?, NULL)",
                 (ts or time.time() - 10, name, call_id, json.dumps(content)))
    conn.commit()


def _assistant(conn, call_id, name, arguments, ts=None):
    conn.execute("INSERT INTO messages VALUES ('assistant', ?, NULL, NULL, NULL, ?)",
                 (ts or time.time() - 10, json.dumps([{"id": call_id, "function": {"name": name, "arguments": arguments}}])))
    conn.commit()


class TestFailureClassification:
    def test_error_and_nonzero_exit_count_as_failures(self, store):
        conn, _ = store
        _tool(conn, "read_file", "a", {"error": "File not found: /x/y.py"})
        _tool(conn, "terminal", "b", {"exit_code": 1, "output": "boom", "status": "error"})
        _tool(conn, "terminal", "c", {"exit_code": 0, "output": "fine"})
        _tool(conn, "write_file", "d", {"success": True})
        _tool(conn, "patch", "e", "not json at all")
        summary, clusters, _ = ter.cluster(ter.load_rows(30))
        assert summary["read_file"] == {"calls": 1, "failed": 1}
        assert summary["terminal"] == {"calls": 2, "failed": 1}
        assert summary["write_file"] == {"calls": 1, "failed": 0}
        assert "patch" not in summary
        assert sum(clusters.values()) == 2

    def test_paths_and_numbers_collapse_into_one_cluster(self, store):
        conn, _ = store
        _tool(conn, "read_file", "a", {"error": "File not found: /proj/src/a.py"})
        _tool(conn, "read_file", "b", {"error": "File not found: /other/dir/b.py"})
        _, clusters, samples = ter.cluster(ter.load_rows(30))
        assert clusters == {"read_file :: File not found: <P>": 2}
        assert samples["read_file :: File not found: <P>"][0] == "File not found: /proj/src/a.py"


class TestShowAndCompare:
    def test_show_pairs_the_arguments_with_the_failure(self, store, capsys):
        conn, _ = store
        _assistant(conn, "c1", "process_manage", '{"action": "wait", "session_id": "proc_x"}')
        _tool(conn, "process_manage", "c1", {"error": "No process with ID proc_x"})
        ter.show(ter.load_rows(30), 30, "No process with ID", 5)
        out = capsys.readouterr().out
        assert '"session_id": "proc_x"' in out and "No process with ID proc_x" in out
        assert "共展示 1 例" in out

    def test_compare_prints_the_delta_per_cluster(self, store, capsys, tmp_path):
        conn, _ = store
        _tool(conn, "read_file", "a", {"error": "File not found: /x/a.py"})
        _, clusters, _ = ter.cluster(ter.load_rows(30))
        before = tmp_path / "before.json"
        before.write_text(json.dumps({"clusters": {"read_file :: File not found: <P>": 5,
                                                   "patch :: gone": 3}}), encoding="utf-8")
        ter.compare(clusters, str(before))
        out = capsys.readouterr().out
        assert "     0      3     -3  patch :: gone" in out
        assert "     1      5     -4  read_file :: File not found: <P>" in out
        assert out.index("patch :: gone") < out.index("read_file :: File not found")
        assert "必须为负" in out

    def test_json_snapshot_round_trips(self, store, tmp_path):
        conn, _ = store
        _tool(conn, "read_file", "a", {"error": "File not found: /x/a.py"})
        target = tmp_path / "snap.json"
        assert ter.main(["--json", str(target)]) == 0
        data = json.loads(target.read_text(encoding="utf-8"))
        assert data["clusters"] == {"read_file :: File not found: <P>": 1}
        assert data["tools"]["read_file"]["failed"] == 1
