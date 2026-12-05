"""finish_guard 末屏结果（last screen）回归测试。

事故形态（2026-12-05 用户原话）：「hermes 处理完之后我们设置了门禁，门禁的做法
和要求又增加了一些输出，导致之前处理完成之后的结果和进度情况被顶上去，无法在
最后一屏内看到之前处理任务的最终情况」。

实测（state.db，近两天 1111 条回合最终回复）：末屏（40 行）里能看到结论/结果的
只有 59 条；末屏里出现的是边界清单 287 次、归约记录 216 次、验证证据 142 次。
门禁要求的材料排在结论之后，长回复的结论被顶出一屏。

修法：回复超过一屏（_LAST_SCREEN_LINES 行）而末屏里没有「最终结果」块时，
pre_verify 强制在回复最末尾补该块（不重写前文）。块不设行数上限：把结果和
遗留问题讲清楚是目标，篇幅不是（2026-12-05 用户纠正「不能限制不超过 5 行」）。

本文件锁六件事：L1 长回复末屏无结果拦、L2 末屏有结果放行、L3 短回复不管、
L4 结论只在开头不算数、L5 标记的常见写法都认、L6 指令不设行数上限。
"""
from __future__ import annotations

from plugins import finish_guard as fg

_PROBE = "local-test-last-screen-probe"

_EVIDENCE = "\n".join(
    f"| 用例 {i} | 通过 | 0.0{i}s | 断言 {i} 项成立，输出与期望一致 |" for i in range(1, 41)
)


def _reply(tail: str, head: str = "**结论**：任务已完成并推送。\n\n**证据（实测）**\n") -> str:
    return head + _EVIDENCE + "\n\n" + tail


# 门禁要求的材料收尾：边界清单 + 归约记录，没有结果块
_TAIL_WITHOUT_RESULT = (
    "**边界**\n\n- 网关侧改动需重启网关后生效。\n- 另有 4 个测试文件原本就红，未逐条查。\n\n"
    "归约记录： 没翻手册，因为只是推送代码。"
)
_TAIL_WITH_RESULT = _TAIL_WITHOUT_RESULT + (
    "\n\n最终结果：停轮根因已修并推送（提交 800da29dff）；未验证项：网关重启后的续跑。"
)


def test_long_reply_without_result_on_last_screen_is_nudged():
    """L1：超过一屏且末屏无「最终结果」块 → 强制在末尾补块，不重写前文。"""
    out = fg._on_pre_verify(attempt=0, session_id=_PROBE, final_response=_reply(_TAIL_WITHOUT_RESULT), changed_paths=[])
    assert out.get("action") == "continue"  # 期望: 末屏无结果被拦
    assert "最终结果" in out.get("message", "")  # 期望: 指令点名要补的块
    assert "不用重写" in out.get("message", "")  # 期望: 只在末尾追加


def test_result_block_on_last_screen_passes():
    """L2：末屏有「最终结果」块的长回复放行。"""
    out = fg._on_pre_verify(attempt=0, session_id=_PROBE, final_response=_reply(_TAIL_WITH_RESULT), changed_paths=[])
    assert out == {}  # 期望: 末屏可见结果，不拦


def test_short_reply_is_not_policed():
    """L3：一屏以内的回复不要求结果块——结论本身就在末屏。"""
    out = fg._on_pre_verify(attempt=0, session_id=_PROBE, final_response=_TAIL_WITHOUT_RESULT, changed_paths=[])
    assert out == {}  # 期望: 短回复不管


def test_result_only_at_the_top_does_not_count():
    """L4：结论写在开头、后面跟一屏门禁材料，等于末屏没有结果。"""
    out = fg._on_pre_verify(
        attempt=0, session_id=_PROBE,
        final_response="最终结果：任务已完成。\n\n" + _reply(_TAIL_WITHOUT_RESULT, head=""), changed_paths=[],
    )
    assert out.get("action") == "continue"  # 期望: 开头的结果块不抵账


def test_marker_variants_are_recognised():
    """L5：标题、加粗、列表三种写法的结果块都算数。"""
    for marker in ("最终结果：已推送。", "**最终结果**：已推送。", "### 最终结果", "- 最终结果：已推送。"):
        out = fg._on_pre_verify(
            attempt=0, session_id=_PROBE, final_response=_reply(_TAIL_WITHOUT_RESULT + "\n\n" + marker), changed_paths=[],
        )
        assert out == {}, marker  # 期望: 三种写法都放行


def test_nudge_demands_clarity_not_brevity():
    """L6：指令要求把结果和遗留问题讲清楚，不得出现行数上限。"""
    out = fg._on_pre_verify(attempt=0, session_id=_PROBE, final_response=_reply(_TAIL_WITHOUT_RESULT), changed_paths=[])
    message = out.get("message", "")
    assert "说清楚" in message and "不限行数" in message  # 期望: 以讲清楚为准
    assert "5 行" not in message and "≤" not in message  # 期望: 没有行数上限
