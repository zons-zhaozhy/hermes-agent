"""pre_write must share the investigation gate's notion of a throwaway target.

The gate exempts writes whose targets all sit in throwaway locations (scratch, the OS temp
dir) from the investigation requirement. pre_write is the second line of defence on the
same write: if it keeps a stricter notion of its own, the exemption never takes effect in
a real session and the agent is blocked by a message that names no gap to fill.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from plugins._shared_state import clear_session, get_session_state
from plugins.guards import pre_write

SID = "test-pre-write-scratch-targets"


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PW_READ_PROBE_CACHE", str(tmp_path / "probe-cache"))
    clear_session(SID)


def _publish_read_think_state(**values: object) -> None:
    state = get_session_state(SID, "read_think_gate")
    state.clear()
    state.update(values)


def _scratch_file(name: str) -> Path:
    path = Path(os.environ["HERMES_HOME"]) / "cache" / "scratch" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("print('probe')\n", encoding="utf-8")
    return path


def _incomplete_investigation(intent: str = "modify") -> None:
    _publish_read_think_state(
        active=True,
        intent=intent,
        modification_authorized=intent == "modify",
        investigation_complete=False,
    )


def test_throwaway_write_needs_no_completed_investigation() -> None:
    _incomplete_investigation()

    result = pre_write.on_pre_tool_call(
        session_id=SID,
        tool_name="write_file",
        args={"path": str(_scratch_file("probe_ledger.py")), "content": "print(1)\n"},
    )

    assert result is None


def test_workspace_write_still_needs_the_completed_investigation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pre_write, "_target_is_scratch", lambda _path: False)
    _incomplete_investigation()

    result = pre_write.on_pre_tool_call(
        session_id=SID,
        tool_name="write_file",
        args={"path": str(tmp_path / "work.py"), "content": "x = 1\n"},
    )

    assert result is not None and "调查门禁" in result["message"]


def test_read_only_request_still_refuses_a_throwaway_write() -> None:
    _incomplete_investigation(intent="read_only")

    result = pre_write.on_pre_tool_call(
        session_id=SID,
        tool_name="write_file",
        args={"path": str(_scratch_file("probe_ro.py")), "content": "print(1)\n"},
    )

    assert result is not None and "用户意图" in result["message"]


def test_unread_existing_throwaway_file_may_be_rewritten() -> None:
    target = _scratch_file("probe_existing.py")
    _publish_read_think_state(
        active=True,
        intent="modify",
        modification_authorized=True,
        investigation_complete=True,
    )

    result = pre_write.on_pre_tool_call(
        session_id=SID,
        tool_name="write_file",
        args={"path": str(target), "content": "print('v2')\n"},
    )

    assert result is None


def test_unread_existing_workspace_file_is_still_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pre_write, "_target_is_scratch", lambda _path: False)
    target = tmp_path / "work.py"
    target.write_text("x = 1\n", encoding="utf-8")
    _publish_read_think_state(
        active=True,
        intent="modify",
        modification_authorized=True,
        investigation_complete=True,
    )

    result = pre_write.on_pre_tool_call(
        session_id=SID,
        tool_name="write_file",
        args={"path": str(target), "content": "x = 2\n"},
    )

    assert result is not None and "还没读过的已有文件" in result["message"]
