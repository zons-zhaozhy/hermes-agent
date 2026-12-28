"""Behavior contract for the wording of the advisory note (plugins._advisory): the note says what
it is and that it is not a user message."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from plugins import _advisory

_BLOCK = {"action": "block", "message": "patch-first: 请用 patch 工具"}


@pytest.fixture(autouse=True)
def _fresh_tables():
    """Each test starts with no parked note and an empty per-session repetition log."""
    _advisory._PENDING.clear()
    _advisory._SEEN.clear()
    yield


def _flag_and_deliver(wrapped, call_id: str):
    """One advisory flag with arguments unique to ``call_id``, then the note its result carries."""
    args = {"path": f"p-{call_id}"}
    wrapped(tool_name="write_file", args=args, session_id="s1")
    return _advisory.append_notes(
        tool_name="write_file", args=args, result="ok", tool_call_id=call_id, session_id="s1")


def test_note_tells_the_model_it_is_not_a_user_message_and_needs_no_reply() -> None:
    """The wrapper says what the note is (the checker's working hint), that it is not a user
    message and that it needs no reply. Measured on the live model over three runs (36 turns
    per wording) in a session whose history never mentioned the note: with the old opening the
    assistant brought the note up with the user in 21 turns, with this one in 10. It does not
    stop a session that already repeats a sentence about the note (21 vs 15 of 36): that is the
    stop the model copying its own earlier turns. The sentence must survive a re-delivery after
    context compaction as well. Re-measure with ``evals/advisory_note_narration_probe.py``."""
    wrapped = _advisory.wrap(lambda **_: _BLOCK, guard_name="patch_first")
    full = _flag_and_deliver(wrapped, "c1")
    assert full is not None and "不是用户发来的消息" in full  # 期望: 整段写明不是用户消息
    assert "不需要回应" in full  # 期望: 整段写明不需要回应
    assert "操作已经照常执行" in full or "这次操作已经照常执行" in full  # 期望: 仍然讲明操作已执行
    assert _flag_and_deliver(wrapped, "c2") is None  # 期望: 重复不再贴，连刻度也不留
    _advisory.forget_session("s1")
    again = _flag_and_deliver(wrapped, "c3")
    assert again is not None and "不是用户发来的消息" in again  # 期望: 压缩后再出现时两句话仍在
