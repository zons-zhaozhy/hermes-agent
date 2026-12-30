"""finish_guard/消息意图：人在任务中途插话后，答完一句必须回到手上任务。

事故形态（2026-12-01..03 实测，12 次用户催促中 4 次）：用户中途插话提问
（「确定同步了吗」「都搞好了吗」「下载的表样还是空白excel」），助手只回答
这一句就收轮。根因有二，均已实测：
1. plugins/_message_intent.py 只存「最近一条人话」——插话把更早的派活记录
   覆盖掉，门禁无从知道手上还有任务；
2. 完成门零写入执法依赖会话待办账（todo_debt），而当时账上未清项为零
   （两个漏拦会话分别有 16/68 次 todo_list 调用史，未清项仍为零——任务
   在跑但没以未清待办形式登记）。

修法：意图记录把「派活」与「插话」分开——带工程动作意图的人话刷新
standing_work_order，纯问话不动它；完成门在零写入、人触发的回合里发现
standing_work_order 存在且回复后停轮，即强制续跑并附任务原文。聊天会话
从未有过派活记录，零影响；attempt 上限照旧。
"""
from __future__ import annotations

import importlib

from plugins import _message_intent as mi
from plugins import finish_guard as fg

_SID = iter(f"s-interject-{n}" for n in range(100))
_ORDER = "继续把转写覆盖率从两成做到全量，跑完对账"
_ORDER_2 = "修复导出空白的问题，全链路验证"
_QUESTION = "确定现在都同步好了吗？"
_ANSWER_ONLY = "确定，四个模块都同步好了，哈希一致。"
_THANKS = "好的，谢谢。"


def _sid() -> str:
    return next(_SID)


def test_question_does_not_overwrite_standing_work_order():
    sid = _sid()
    mi.record_turn_intent(sid, _ORDER)
    mi.record_turn_intent(sid, _QUESTION)
    assert mi.standing_work_order(sid) == _ORDER  # 期望: 问话不动派活记录
    assert mi.standing_user_words(sid) == _QUESTION  # 期望: 最近人话仍是问话（builder_gate 语义不变）


def test_new_work_order_replaces_old_one():
    sid = _sid()
    mi.record_turn_intent(sid, _ORDER)
    mi.record_turn_intent(sid, _ORDER_2)
    assert mi.standing_work_order(sid) == _ORDER_2  # 期望: 新派活覆盖旧派活


def test_machine_payload_keeps_order_untouched():
    sid = _sid()
    mi.record_turn_intent(sid, _ORDER)
    mi.record_turn_intent(sid, "[Background process proc_x completed normally (exit code 0).]")
    assert mi.standing_work_order(sid) == _ORDER  # 期望: 机器消息不碰派活记录


def test_unrecorded_session_has_no_order():
    assert mi.standing_work_order(_sid()) == ""  # 期望: 无记录返回空串


def test_interjection_answer_then_stop_is_caught():
    sid = _sid()
    mi.record_turn_intent(sid, _ORDER)
    mi.record_turn_intent(sid, _QUESTION)
    out = fg._on_pre_verify(attempt=0, session_id=sid, final_response=_ANSWER_ONLY, changed_paths=[])
    assert out.get("action") == "continue"  # 期望: 答完插话就停轮被拦
    assert _ORDER[:10] in out.get("message", "")  # 期望: 续跑指令附任务原文


def test_chat_only_session_is_not_policed():
    sid = _sid()
    mi.record_turn_intent(sid, "今天天气怎么样？")
    out = fg._on_pre_verify(attempt=0, session_id=sid, final_response=_ANSWER_ONLY, changed_paths=[])
    assert out == {}  # 期望: 纯聊天会话零影响


def test_thanks_after_completed_order_still_nudges_but_capped():
    sid = _sid()
    mi.record_turn_intent(sid, _ORDER)
    mi.record_turn_intent(sid, _THANKS)
    out = fg._on_pre_verify(attempt=fg._MAX_PRE_VERIFY_NUDGES, session_id=sid,
                            final_response=_THANKS, changed_paths=[])
    assert out == {}  # 期望: attempt 到顶照旧放行，防死循环


def test_pending_todo_path_takes_precedence_message_unchanged():
    # 待办账有未清项时仍走原 todo 分支（消息文案不变），standing_work_order 不参与
    sid = _sid()
    mi.record_turn_intent(sid, _ORDER)
    import plugins.finish_guard.todo_debt as td
    original = td.own_pending_items
    td.own_pending_items = lambda _sid: [{"id": "t1", "status": "pending"}]
    try:
        out = fg._on_pre_verify(attempt=0, session_id=sid, final_response=_ANSWER_ONLY, changed_paths=[])
    finally:
        td.own_pending_items = original
    assert out.get("action") == "continue" and "todo 尚有" in out.get("message", "")  # 期望: 原 todo 分支文案


def test_same_work_order_nudges_only_once():
    # 事故形态（2026-12-05 实测，同一条提醒原样出现 5 次）：派活记录只写不清，用户贴进来的
    # 终端记录因含动作词被当成派活；此后每个零写入的人回合都被再拦一次，门禁写的
    # 「引用完成证据后可停轮」只是文字、程序不认证据。
    sid = _sid()
    mi.record_turn_intent(sid, _ORDER)
    mi.record_turn_intent(sid, _QUESTION)
    first = fg._on_pre_verify(attempt=0, session_id=sid, final_response=_ANSWER_ONLY, changed_paths=[])
    assert first.get("action") == "continue"  # 期望: 第一次照常提醒
    again = fg._on_pre_verify(attempt=1, session_id=sid, final_response="已重新核验：提交 4ea21517 在远端，任务完成。", changed_paths=[])
    assert again == {}  # 期望: 同一条任务不重复提醒


def test_nudge_tells_the_exact_release_words():
    # 续跑指令承诺「引用完成证据后可以停轮」，程序认的只是 commit 哈希或「无代码改动」类字样；
    # 指令里不写明可停轮的字样，纯调查类派活永远凑不出 commit，必然三次打回到顶
    sid = _sid()
    mi.record_turn_intent(sid, _ORDER)
    mi.record_turn_intent(sid, _QUESTION)
    out = fg._on_pre_verify(attempt=0, session_id=sid, final_response=_ANSWER_ONLY, changed_paths=[])
    assert out.get("action") == "continue"
    assert "无代码改动" in out.get("message", "")  # 期望: 指令写明程序认的可停轮字样


def test_evidence_releases_and_retires_the_order():
    # 回复带了完成证据 → 放行，并把这条派活销账：之后同会话的提问不再被当成「手上任务未完」
    sid = _sid()
    mi.record_turn_intent(sid, _ORDER)
    mi.record_turn_intent(sid, _QUESTION)
    fg._on_pre_verify(attempt=0, session_id=sid, final_response=_ANSWER_ONLY, changed_paths=[])
    released = fg._on_pre_verify(
        attempt=1, session_id=sid,
        final_response="任务已完成，本轮无代码改动；实测四个接口 200。", changed_paths=[],
    )
    assert released == {}  # 期望: 带完成证据放行
    assert mi.standing_work_order(sid) == ""  # 期望: 派活销账
    later = fg._on_pre_verify(attempt=0, session_id=sid, final_response=_ANSWER_ONLY, changed_paths=[])
    assert later == {}  # 期望: 派活完成后的下一个提问不再被打回重写


def test_question_with_engineering_words_is_not_a_work_order():
    # 真机复现（2026-12-31 会话 83e63758）：「视图和基表怎么区分？只答三句」因含「数据库」
    # 被记成派活，门禁打回 3 次、模型为凑「真实结果」起了 docker 容器。只有带动作动词的
    # 话才是派活；带工程名词的问句是提问。
    sid = _sid()
    mi.record_turn_intent(sid, "PostgreSQL 数据库里视图和基表在 information_schema 里怎么区分？只答三句。")
    assert mi.standing_work_order(sid) == ""  # 期望: 问句不登记为派活
    out = fg._on_pre_verify(attempt=0, session_id=sid, final_response=_ANSWER_ONLY, changed_paths=[])
    assert out == {}  # 期望: 回答提问不被打回重写


def test_action_verbs_still_register_the_order():
    sid = _sid()
    mi.record_turn_intent(sid, "修复导出空白的问题，全链路验证")
    assert mi.standing_work_order(sid).startswith("修复导出空白")  # 期望: 真派活照旧登记


def test_new_work_order_rearms_the_nudge():
    sid = _sid()
    mi.record_turn_intent(sid, _ORDER)
    mi.record_turn_intent(sid, _QUESTION)
    fg._on_pre_verify(attempt=0, session_id=sid, final_response=_ANSWER_ONLY, changed_paths=[])
    mi.record_turn_intent(sid, _ORDER_2)
    mi.record_turn_intent(sid, _QUESTION)
    out = fg._on_pre_verify(attempt=1, session_id=sid, final_response=_ANSWER_ONLY, changed_paths=[])
    assert out.get("action") == "continue" and _ORDER_2[:10] in out.get("message", "")  # 期望: 新派活重新提醒
