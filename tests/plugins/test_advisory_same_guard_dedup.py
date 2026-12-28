"""同一条门禁提醒的正文每轮都带着不同的文件路径/细节，按整段文字去重会把它当成新消息。

实测 7 天日志：pre_write 一条提醒重复 189 次、four_axis 164 次、read_think_gate 778 条只有 14 种
内容——每次都在整段贴，占工具结果字符的 4.7%。这里锁定：同一会话里同一道门禁（按标题前缀判定）
只整段送达一次，之后不再贴（上下文压缩后可再出现一次）。

# red-ok: 本测试在修复前实跑确认先断言失败(每轮都整段送达)，不是 ImportError。
"""

from __future__ import annotations

import pytest

from plugins import _advisory


@pytest.fixture(autouse=True)
def _clear_seen() -> None:
    _advisory._SEEN.clear()


def _wrapped(message: str, guard_name: str = "pre_write"):
    return _advisory.wrap(lambda **_: {"action": "block", "message": message}, guard_name=guard_name)


def _deliver(wrapped, call_id: str, session_id: str = "s1"):
    wrapped(tool_name="patch", args={"path": "x"}, tool_call_id=call_id, session_id=session_id)
    return _advisory.append_notes(tool_name="patch", args={"path": "x"}, result="ok",
                                  tool_call_id=call_id, session_id=session_id)


def test_same_headline_with_different_detail_is_one_reminder() -> None:
    """两段文字只差在目标文件路径：对读者是同一件事，不该整段再贴一遍。"""
    a = _wrapped("[PreWriteGuard] 这一轮还没读过的已有文件：['/a/one.md']")
    b = _wrapped("[PreWriteGuard] 这一轮还没读过的已有文件：['/a/two.md']")
    assert _deliver(a, "c1") is not None
    assert _deliver(b, "c2") is None  # 期望: 同一道门禁同会话只说一次


def test_distinct_guard_headlines_still_deliver_independently() -> None:
    """不同门禁互不影响：各自的第一次都要整段送达。"""
    first = _wrapped("[ReadThink Gate — 调查门禁] 调查还不够", guard_name="read_think_gate")
    second = _wrapped("[四轴闸门 · 副防线] 这次没有执行", guard_name="four_axis")
    assert _deliver(first, "c1") is not None
    assert _deliver(second, "c2") is not None


# weaken-ok: 需求变更——用户 2026-12-28 裁定同一条提醒每个会话只出现一次，刻度行本身取消；原测试守的是「第 5 次留一行刻度」，改为守「之后一次都不出现」，由 test_identical_reminder_is_read_in_full_once_and_never_again 顶上。
def test_repetition_leaves_no_tick() -> None:
    """重复多少次都不再留刻度：刻度行不带来新信息，长会话里几十行刻度只占上下文。"""
    wrapped = _wrapped("[PreWriteGuard] 这一轮还没读过的已有文件：['/a/one.md']")
    for n in range(1, 40):
        out = _deliver(wrapped, f"c{n}")
        assert (out is not None) == (n == 1)  # 期望: 只有第一次送达
