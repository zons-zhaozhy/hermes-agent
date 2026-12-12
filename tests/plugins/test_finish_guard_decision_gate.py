"""finish_guard v2.3 拍板请求自包含（bare decision ask）回归测试。

背景（2026-10-26 用户点名）：收轮消息说「两方案你拍板后实施」「推荐方案 A，
零代码改动」，但选项内容只定义在早前轮次（且可能已被上下文压缩卷走）——
用户只看这一条消息无从拍板。根因=finish_guard 对拍板类请示走 _LEGIT_ASK_RE
合法豁免直接放行，无自包含校验。

判定契约：拍板请求信号（拍板/请确认/必须先确认/选哪个…）与引用式选项标签
（方案A/B、两方案/N个方案、A还是B）共存，且标签在全文无定义形态
（「方案A：…」「方案 A 后接≥6实义字符」「A：… B：…」）→ 判空洞。
执行汇报（无拍板信号）不触发；含定义形态的自包含拍板不触发。
"""

import logging

import pytest

from plugins import finish_guard as fg


def _assert_diagnosed_without_rewrite(
    response_text: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="plugins.finish_guard"):
        out = fg._transform_llm_output(response_text=response_text)
    assert out is None
    assert "拍板请求不自包含" in caplog.text


def test_bare_label_ask_flagged(caplog: pytest.LogCaptureFixture) -> None:
    """引用「方案A/B」标签且全文无定义 → 诊断进日志（db71411a 实例形态）。"""
    response = "反方审查完成（推荐方案 A，零代码改动）。请拍板后实施。"
    assert fg._is_bare_decision_ask(response) is True
    _assert_diagnosed_without_rewrite(response, caplog)


def test_bare_count_ask_flagged(caplog: pytest.LogCaptureFixture) -> None:
    """引用「两方案」计数且全文无定义 → 诊断进日志（db71411a 实例形态）。"""
    response = (
        "反方审查子代理已派出，只读审查按群路由不同项目空间两方案。"
        "审查结果回来后我给方案对比与推荐，你拍板后实施。"
    )
    assert fg._is_bare_decision_ask(response) is True
    _assert_diagnosed_without_rewrite(response, caplog)


def test_bare_ab_ask_flagged(caplog: pytest.LogCaptureFixture) -> None:
    """「A 还是 B」裸字母形态且无定义 → 诊断进日志。"""
    response = "两种做法 A 还是 B，请你拍板一下，我按你选的执行。"
    assert fg._is_bare_decision_ask(response) is True
    _assert_diagnosed_without_rewrite(response, caplog)


def test_selfcontained_ask_not_flagged() -> None:
    """同轮复述选项内容（定义形态存在）→ 不改写（返回 None，契约要求）。"""
    out = fg._transform_llm_output(
        response_text="需要你拍板：方案 A：单机器人多群共享 profile，零配置改动，"
        "但跨群记忆互通；方案 B：每项目一个 profile，彻底隔离，须逐群配置。"
        "建议选 B；默认动作=不回复则维持现状。"
    )
    assert out is None  # 期望: None（不改写必须返回 None，后续 transform 仍会执行）


_ASK = (
    "必须先确认：你要删除的是 /Users/stan/tmp/demo 整个目录，删除后不可恢复。"
    "回复「确认删除」我就执行；回别的或犹豫，我就不动。"
)


def _judge(monkeypatch, verdict, verbatim: bool = False) -> None:
    """替身判定调用：verdict 为「请拍板且无建议」的判定返回值（None=判不出），
    verbatim 为「用户原话要求原样输出」的判定返回值。"""
    from plugins import _llm_judge
    from plugins._llm_judge import TypedDecision

    def fake(**kwargs):
        if kwargs.get("true_key") == "verbatim":
            return TypedDecision(verbatim, probability=0.95, confidence="high")
        if verdict is None:
            return TypedDecision(None)
        return TypedDecision(verdict, probability=0.95, confidence="high")

    monkeypatch.setattr(_llm_judge, "llm_decision_typed", fake)


def test_judge_true_with_edits_nudged(monkeypatch) -> None:
    """语义判定为「请拍板且无建议」且本轮改了文件 → 强制重写。"""
    _judge(monkeypatch, True)
    r = fg._on_pre_verify(final_response=_ASK, changed_paths=["some/file.py"], attempt=0)
    assert r.get("action") == "continue"  # 期望: 强制续跑重写收尾
    assert "建议" in r.get("message", "")  # 期望: 续跑消息要求补建议与理由


def test_judge_false_or_unavailable_no_nudge(monkeypatch) -> None:
    """判定为否、或判定服务不可用（None）→ 不重写（fail-open）。"""
    for verdict in (False, None):
        _judge(monkeypatch, verdict)
        assert fg._no_advice_nudge(_ASK, 0) == {}  # 期望: 判否/判不出=不重写
    assert fg._no_advice_nudge("", 0) == {}  # 期望: 空回复=不重写


def test_zero_edit_decision_without_advice_nudged(tmp_path, monkeypatch) -> None:
    """没改文件的回合（动手前请拍板的常见形态）同样要求带建议。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _judge(monkeypatch, True)
    r = fg._on_pre_verify(session_id="s_zero_advice", attempt=0, final_response=_ASK, changed_paths=[])
    assert r.get("action") == "continue"  # 期望: 零写入回合无建议拍板同样强制重写
    assert "建议" in r.get("message", "")  # 期望: 续跑消息要求补建议与理由


def test_zero_edit_plain_answer_untouched(tmp_path, monkeypatch) -> None:
    """没改文件的普通问答（判定为否）不受影响。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _judge(monkeypatch, False)
    r = fg._on_pre_verify(
        session_id="s_zero_plain", attempt=0,
        final_response="这个开关默认是关的，打开后每天凌晨两点跑一次。", changed_paths=[],
    )
    assert r == {}  # 期望: 普通问答零写入照常放行


def test_zero_edit_verbatim_request_not_flagged(tmp_path, monkeypatch) -> None:
    """用户本轮要求原样照录时，复述出的拍板文字不算助手自己的拍板请求。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins._message_intent import record_turn_intent

    record_turn_intent(
        "s_verbatim",
        "不要调用任何工具。请一字不差地输出下面这段话，不要加任何别的内容：必须先确认：是否执行。",
    )
    from plugins import _llm_judge
    from plugins._llm_judge import TypedDecision

    seen: list = []

    def always_hit(**kwargs):
        if kwargs.get("true_key") == "verbatim":
            seen.append(kwargs.get("text"))
        return TypedDecision(True, probability=0.95, confidence="high")

    monkeypatch.setattr(_llm_judge, "llm_decision_typed", always_hit)
    r = fg._on_pre_verify(session_id="s_verbatim", attempt=0, final_response=_ASK, changed_paths=[])
    assert r == {}  # 期望: 照录请求下不打回
    assert seen == ["不要调用任何工具。请一字不差地输出下面这段话，不要加任何别的内容：必须先确认：是否执行。"]  # 期望: 用用户本轮原话做确认


def test_user_asked_verbatim_without_words_is_false() -> None:
    """没有用户原话时不去确认照录（不调判定）。"""
    assert fg._user_asked_verbatim("") is False  # 期望: 无原话=不确认


_CRON_WORDS = (
    "[IMPORTANT: You are running as a scheduled cron job. DELIVERY: Your final response "
    "will be automatically delivered to the user.]\n\n"
    "[CURRENT RUN TIME: Friday, 2026-12-11 21:00 CST (UTC+08:00)]\n\n"
    "只回复一句话：fallback端到端验证消息"
)


def test_cron_task_words_used_for_verbatim(tmp_path, monkeypatch) -> None:
    """定时任务会话没有人在场：任务提示词要求只回一句话时，同样走照录放行。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins._message_intent import record_turn_intent

    record_turn_intent("s_cron_verbatim", _CRON_WORDS)
    # 被打回后的续跑提醒不带机器标记，会被记成「用户原话」；定时任务原话须排在它前面
    record_turn_intent("s_cron_verbatim", "[finish_guard] 拍板请求没带你自己的建议，重写收尾。")
    from plugins import _llm_judge
    from plugins._llm_judge import TypedDecision

    seen: list = []

    def always_hit(**kwargs):
        if kwargs.get("true_key") == "verbatim":
            seen.append(kwargs.get("text"))
        return TypedDecision(True, probability=0.95, confidence="high")

    monkeypatch.setattr(_llm_judge, "llm_decision_typed", always_hit)
    # 回复不与任务原话逐字相同：逐字相同的不调判定件，走不到取词这一步
    r = fg._on_pre_verify(
        session_id="s_cron_verbatim", attempt=1,
        final_response="fallback端到端验证消息。", changed_paths=[],
    )
    assert r == {}  # 期望: 定时任务的只回一句话要求下不打回
    assert seen == [_CRON_WORDS]  # 期望: 用定时任务提示词做照录确认


def test_exact_verbatim_bypasses_flaky_verbatim_judge(tmp_path, monkeypatch) -> None:
    """回复与任务原话里冒号后的文字逐字相同=照录，照录判定判否也放行。

    照录判定对整段定时任务提示词判真并不稳定，判定结果又按原话缓存，
    原样重发恒被拦；逐字相同是结构性事实，不依赖判定件。
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins._message_intent import record_turn_intent

    record_turn_intent("s_exact_verbatim", _CRON_WORDS)
    from plugins import _llm_judge
    from plugins._llm_judge import TypedDecision

    def always_hit(**kwargs):
        if kwargs.get("true_key") == "verbatim":
            return TypedDecision(False, probability=0.95, confidence="high")
        return TypedDecision(True, probability=0.95, confidence="high")

    monkeypatch.setattr(_llm_judge, "llm_decision_typed", always_hit)
    r = fg._on_pre_verify(
        session_id="s_exact_verbatim", attempt=1,
        final_response="fallback端到端验证消息", changed_paths=[],
    )
    assert r == {}  # 期望: 逐字相同的照录不依赖判定件
    assert fg._verbatim_this_turn("s_exact_verbatim") is True


def test_exact_verbatim_needs_no_judge(tmp_path, monkeypatch) -> None:
    """逐字相同的照录不经过任何语义判定。

    照录放行原先排在「拍板无建议」判定命中之后；该判定对同一句短回复时真时假，
    判否时轮到停轮合法性判定，同一句照录被判成「把决定权交还用户」而被打回。
    逐字相同是结构性事实，须先于判定件生效。
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins._message_intent import record_turn_intent

    record_turn_intent("s_exact_no_judge", _CRON_WORDS)
    from plugins import _llm_judge
    from plugins._llm_judge import TypedDecision

    seen: list = []

    def stop_hits(**kwargs):
        seen.append(kwargs.get("true_key"))
        if kwargs.get("true_key") == "decision_no_advice":
            return TypedDecision(False, probability=0.95, confidence="high")
        return TypedDecision(True, probability=0.95, confidence="high")

    monkeypatch.setattr(_llm_judge, "llm_decision_typed", stop_hits)
    r = fg._on_pre_verify(
        session_id="s_exact_no_judge", attempt=1,
        final_response="fallback端到端验证消息", changed_paths=[],
    )
    assert r == {}  # 期望: 逐字相同的照录在停轮判定判「拦」时也不打回
    assert seen == []  # 期望: 逐字相同的照录不调任何判定


def test_non_exact_reply_still_nudged_when_verbatim_judge_false(tmp_path, monkeypatch) -> None:
    """回复与原话冒号后的文字不同，照录判定判否时照常打回（放行不外溢）。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins._message_intent import record_turn_intent

    record_turn_intent("s_not_exact", _CRON_WORDS)
    from plugins import _llm_judge
    from plugins._llm_judge import TypedDecision

    def mixed(**kwargs):
        if kwargs.get("true_key") == "verbatim":
            return TypedDecision(False, probability=0.95, confidence="high")
        return TypedDecision(True, probability=0.95, confidence="high")

    monkeypatch.setattr(_llm_judge, "llm_decision_typed", mixed)
    r = fg._on_pre_verify(
        session_id="s_not_exact", attempt=1,
        final_response="fallback端到端验证消息。", changed_paths=[],
    )
    assert r.get("action") == "continue"  # 期望: 不逐字相同不享受放行


@pytest.mark.parametrize(
    ("text", "words", "expected"),
    [
        ("fallback端到端验证消息", "只回复一句话：fallback端到端验证消息", True),
        ("  fallback端到端验证消息 \n", "只回复一句话：fallback端到端验证消息", True),
        ("fallback端到端验证消息", "只回复: fallback端到端验证消息", True),
        ("fallback端到端验证消息", "只回复一句话：fallback端到端验证", False),
        ("fallback端到端验证消息。", "只回复一句话：fallback端到端验证消息", False),
        ("[SILENT]", "没事就回：[SILENT]", True),
        ("请确认方案A还是方案B", "只回复一句话：fallback端到端验证消息", False),
        ("fallback端到端验证消息", "只回复一句话", False),
        ("", "只回复一句话：", False),
    ],
)
def test_is_exact_verbatim(text: str, words: str, expected: bool) -> None:
    assert fg._is_exact_verbatim(text, words) is expected


def test_cron_marker_matches_scheduler_template() -> None:
    """定时任务标记与调度器提示词模板同源，模板改了开头这里先红。"""
    from cron.scheduler_prompt import _CRON_HINT

    from plugins import _message_intent as mi

    assert _CRON_HINT.startswith(mi.CRON_ORIGIN_PREFIX)  # 期望: 调度器模板以该标记开头


def test_only_block_tier_counts_as_hit(monkeypatch) -> None:
    """判定为真但置信度只到「提醒」档 → 不算命中；判不出来 → None。"""
    from plugins import _llm_judge
    from plugins._llm_judge import TypedDecision

    for decision, want in ((TypedDecision(True, probability=0.95, confidence="high"), True),
                           (TypedDecision(True, probability=0.7, confidence="medium"), False),
                           (TypedDecision(True, probability=0.3, confidence="low"), False),
                           (TypedDecision(None), None),
                           (TypedDecision(False, probability=0.95, confidence="high"), False)):
        monkeypatch.setattr(_llm_judge, "llm_decision_typed", lambda **kw: decision)
        assert fg._decision_lacks_advice(_ASK) is want  # 期望: 仅高置信为真才算命中


def test_single_judgment_decides(monkeypatch) -> None:
    """单次判定即定结果：判拦=命中，不拦=不命中，各只发一次判定调用。"""
    from plugins import _llm_judge
    from plugins._llm_judge import TypedDecision

    hit = TypedDecision(True, probability=0.95, confidence="high")
    miss = TypedDecision(False, probability=0.95, confidence="high")
    calls: list = []
    monkeypatch.setattr(_llm_judge, "llm_decision_typed", lambda **kw: (calls.append(1), hit)[1])
    assert fg._decision_lacks_advice(_ASK) is True and len(calls) == 1  # 期望: 判拦=命中，只判一次
    calls.clear()
    monkeypatch.setattr(_llm_judge, "llm_decision_typed", lambda **kw: (calls.append(1), miss)[1])
    assert fg._decision_lacks_advice(_ASK) is False and len(calls) == 1  # 期望: 不拦=不命中，只判一次


def test_hung_judge_releases_within_deadline(monkeypatch) -> None:
    """判定调用卡住时，自有期限内按判不出放行，不去撞派发器的 5s 预算。"""
    import threading
    import time

    from plugins import _llm_judge
    from plugins._llm_judge import TypedDecision

    release = threading.Event()  # 判定卡死的替身：一直等到测试放行才返回

    def hung(**kwargs):
        release.wait(30)
        return TypedDecision(True, probability=0.95, confidence="high")

    monkeypatch.setattr(_llm_judge, "llm_decision_typed", hung)
    monkeypatch.setattr(fg, "_JUDGE_DEADLINE_SECS", 0.3)
    started = time.monotonic()
    try:
        assert fg._no_advice_nudge(_ASK, 0) == {}  # 期望: 判不出=不重写
        assert time.monotonic() - started < 2.0  # 期望: 远早于派发器 5s 预算返回
    finally:
        release.set()


def test_verbatim_confirm_shares_the_deadline(monkeypatch) -> None:
    """主判中后追加的照录确认沿用同一期限，不重新计时——整个回调不超过自有期限。"""
    seen: list = []

    def decision(text, deadline=None):
        seen.append(("decision", deadline))
        return True

    def verbatim(words, deadline=None):
        seen.append(("verbatim", deadline))
        return False

    monkeypatch.setattr(fg, "_decision_lacks_advice", decision)
    monkeypatch.setattr(fg, "_user_asked_verbatim", verbatim)
    r = fg._no_advice_nudge(_ASK, 0)
    assert r.get("action") == "continue"  # 期望: 主判命中、照录否=重写
    assert [kind for kind, _ in seen] == ["decision", "verbatim"]  # 期望: 命中后才追加照录确认
    assert seen[0][1] is not None and seen[0][1] == seen[1][1]  # 期望: 两次判定共用同一期限


def test_execution_report_not_flagged() -> None:
    """执行汇报含「方案 A」字样但无拍板请求信号 → 不触发（返回 None）。"""
    out = fg._transform_llm_output(
        response_text="已按方案 A 完成部署并验证，路由命中正确，全链路 200。"
    )
    assert out is None  # 期望: None（无拍板信号不改写）


def test_open_question_without_labels_not_flagged() -> None:
    """拍板信号存在但无选项标签（开放问题，如「绑哪个项目空间？」）→ 不触发。"""
    out = fg._transform_llm_output(
        response_text="必须先确认：当前群绑哪个项目空间？请给项目名与仓库路径。"
        "默认动作=不回复则不绑定。"
    )
    assert out is None  # 期望: None（开放性问题无标签不改写）


def test_pre_verify_nudges_bare_ask() -> None:
    """pre_verify 通道同样拦截空洞拍板收尾（改过文件的回合）。"""
    r = fg._on_pre_verify(
        final_response="推荐方案 A，审查通过。等你拍板后实施。",
        changed_paths=["some/file.py"],
        attempt=0,
    )
    assert r.get("action") == "continue"  # 期望: 强制续跑重写收尾
    assert "自包含" in r.get("message", "")  # 期望: 续跑消息指明补选项内容


def test_pre_verify_attempt_cap_holds() -> None:
    """attempt 达上限仍放行，防续跑死循环（与既有五类契约一致）。"""
    r = fg._on_pre_verify(
        final_response="推荐方案 A，等你拍板。",
        changed_paths=["some/file.py"],
        attempt=fg._MAX_PRE_VERIFY_NUDGES,
    )
    assert r == {}  # 期望: {}（attempt 达上限放行）


def test_short_content_after_label_still_bare(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """标签后短属性词（<6 实义字符）不算定义 → 仍只记诊断。"""
    response = "两方案审查完毕，方案 A 零改动。请拍板。"
    assert fg._is_bare_decision_ask(response) is True
    _assert_diagnosed_without_rewrite(response, caplog)


def test_pre_verify_zero_edit_with_own_pending_todos(tmp_path, monkeypatch) -> None:
    """T8：零写入回合 + 本会话 todo 有 active 项 → 状态判据命中强制续跑。

    用户主诉形态：方案输出后以「是否按X开工？如无异议我按序施工」停轮，
    本回合零文件写入、句式黑名单不覆盖该形态——由 todo 账本状态判据兜住
    （登记不等于完成）。
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins.finish_guard import todo_debt

    todo_debt._update_ledger("s_ownz", [
        {"id": "w1", "content": "修复僵尸行", "status": "in_progress"},
        {"id": "w2", "content": "修复截断", "status": "pending"},
    ])
    r = fg._on_pre_verify(
        session_id="s_ownz",
        attempt=0,
        final_response="是否按上述三件开工？如无异议我按序施工。",
        changed_paths=[],
    )
    assert r.get("action") == "continue"  # 期望: todo 未清+零写入 → 强制续跑
    assert "todo" in r.get("message", "")  # 期望: 续跑消息指向未完成 todo


def test_pre_verify_zero_edit_no_todo_passes(tmp_path, monkeypatch) -> None:
    """T9负例：零写入且本会话无未清 todo → 放行（纯问答回合不受影响）。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    r = fg._on_pre_verify(
        session_id="s_clean",
        attempt=0,
        final_response="这是对用户问题的直接回答，无未清事项。",
        changed_paths=[],
    )
    assert r == {}  # 期望: 无状态欠账时零写入回合照常放行
