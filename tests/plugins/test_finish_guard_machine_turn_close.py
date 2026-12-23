"""finish_guard：机器触发回合的零写入停轮。

事故形态（2026-12-01 至 12-03 实测 state.db，12 次用户催「继续/停滞」前的最后回复）：
后台进程完成通知、心跳、上下文压缩交接这类机器消息进入会话后，助手回一句现状就收轮
（「继续等心跳，跑完贴逐场景 verdict」「这轮不动手，等你一句话，或者我下一轮直接开查」）。
写入分支的宣言式/推迟式判定对这两句都判 True，但零写入分支在到达它之前就返回了——
判定存在、句子命中、却从未被咨询。

修法：零写入分支里，仅当本轮由机器触发（没有人在场提问，不存在改写用户答案的误伤）
时，照常咨询宣言式/推迟式两个既有判定。人在说话的零写入回合行为不变。
"""
from __future__ import annotations

from plugins import _message_intent as mi
from plugins import finish_guard as fg

_NOTICE = "[IMPORTANT: Background process proc_c9 completed normally (exit code 0).]"
_HEARTBEAT = "[Background process proc_c8 heartbeat #1 — still running after 5m3s]"
_HUMAN = "确定现在都同步好了吗？"
_SID = iter(f"s-machine-close-{n}" for n in range(100))

# 实测原话（2026-12-02 01:26 / 2026-12-03 09:32 的真实收尾）
_DECLARE_HEARTBEAT = "跑批正常推进：5 分钟已跑到第 5 个场景，62 个预计 1 小时出头跑完。继续等心跳，跑完贴逐场景 verdict。"
_DECLARE_NEXT_BATCH = "当前状态没变：HEAD 已推送、工作区干净。下一批可做的：异步事件监听类 455 条待排查。这轮不动手，等你一句话，或者我下一轮直接开查。"
_STATUS = "任务在跑，已挂有上限的自动重试（每分钟一次，最多 30 次），通了会把结果取回来。"
_DONE = "任务全部完成，四个模块已推送。"


def _sid() -> str:
    return next(_SID)


def test_machine_turn_zero_edit_declared_continue_is_caught():
    for trigger, close in ((_HEARTBEAT, _DECLARE_HEARTBEAT), (_NOTICE, _DECLARE_NEXT_BATCH)):
        sid = _sid()
        mi.record_turn_intent(sid, "继续把转写做完")
        mi.record_turn_intent(sid, trigger)
        out = fg._on_pre_verify(
            attempt=0, session_id=sid, final_response=close, changed_paths=[]
        )
        assert out.get("action") == "continue", close  # 期望: 机器回合宣布继续却停轮被拦
        assert "事情没做完" in out.get("message", "")  # 期望: 消息点名中途停轮


def test_human_turn_zero_edit_answer_is_not_rewritten():
    sid = _sid()
    mi.record_turn_intent(sid, _HUMAN)
    out = fg._on_pre_verify(
        attempt=0, session_id=sid, final_response=_DECLARE_NEXT_BATCH, changed_paths=[]
    )
    assert out == {}  # 期望: 人在提问，回答不被续跑


def test_machine_turn_status_and_done_closes_pass():
    for trigger, close in ((_HEARTBEAT, _STATUS), (_NOTICE, _DONE)):
        sid = _sid()
        mi.record_turn_intent(sid, "继续")
        mi.record_turn_intent(sid, trigger)
        out = fg._on_pre_verify(
            attempt=0, session_id=sid, final_response=close, changed_paths=[]
        )
        assert out == {}, close  # 期望: 如实汇报与完成态不拦


def test_unrecorded_session_counts_as_human():
    out = fg._on_pre_verify(
        attempt=0, session_id=_sid(), final_response=_DECLARE_NEXT_BATCH, changed_paths=[]
    )
    assert out == {}  # 期望: 无来源记录按人在说话处理


def test_nudge_budget_still_applies_on_machine_turns():
    sid = _sid()
    mi.record_turn_intent(sid, "继续")
    mi.record_turn_intent(sid, _NOTICE)
    out = fg._on_pre_verify(
        attempt=fg._MAX_PRE_VERIFY_NUDGES,
        session_id=sid,
        final_response=_DECLARE_NEXT_BATCH,
        changed_paths=[],
    )
    assert out == {}  # 期望: 超过续跑上限照旧放行，防死循环
