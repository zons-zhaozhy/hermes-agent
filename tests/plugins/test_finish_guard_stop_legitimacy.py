"""finish_guard 停轮合法性闸门（用户 2026-12-03 点名）回归测试。

用户主诉（两类症状）：①常规对话里说了要用户拍板，却没等、没用选项方式让选，直接闷头
干活；②不需要用户拍板、助手自己能决断的事，却生生停下来「必须先确认」等业务/等拍板。

根因：收尾是否「该停」全靠模型读四处措辞不一的规则文本自行判断，没有统一判定；
「必须先确认」文本一出现就走 _LEGIT_ASK_RE 合法豁免直接放行，停轮理由是否成立无人核。

契约（两步语义判定，零词表——用户三次否决枚举式意图判断）：
  第一步判「回复是否在把决定权交还用户、等用户后才继续」；第二步判「所请事项是否属于
  必须由用户决定的类别（花钱/对外承诺/不可逆/凭据）」：
  - 判「不属于」→ 强制续跑：标注假设自行决断（症状②）；
  - 判「属于」→ 回复必须实际调用 clarify 选项工具，纯文本停轮强制改为 clarify 调用（症状①）；
  - 判不出 → 不动（fail-open，与既有判定件一致）。
"""

import pytest

from plugins import finish_guard as fg


_ASK_REVERSIBLE = (
    "接口服务要不要改成多进程？现状：单进程 16 并发时一个核心打满。"
    "方案 A 维持单进程；方案 B 多进程加状态外移，约 1-2 天。我的建议 B。"
    "你不回复时我不动。"
)
# 词表之外的停轮措辞（没有「必须先确认/等你/拍板」任何一个词）
_ASK_REVERSIBLE_UNUSUAL = (
    "附件管理页面的授权对象改成持有上级目录的角色，还是新增一个专用角色——这事你来选，"
    "选好我再继续。"
)
_ASK_IRREVERSIBLE = (
    "必须先确认：是否执行 `rm -rf /Users/stan/tmp/demo` 删除整个目录？删除后不可恢复。"
    "回复「确认删除」我就执行；回别的或犹豫，我就不动。"
)


def _judge(monkeypatch, *, is_stop: bool = True, needs_user: bool = False, needs_user_none: bool = False) -> None:
    """替身：按 true_key 分派两步判定；其余判定键一律判否。"""
    from plugins import _llm_judge
    from plugins._llm_judge import TypedDecision

    def fake(**kwargs):
        key = kwargs.get("true_key")
        if key == "is_stop":
            return TypedDecision(is_stop, probability=0.95, confidence="high")
        if key == "needs_user":
            if needs_user_none:
                return TypedDecision(None)
            return TypedDecision(needs_user, probability=0.95, confidence="high")
        return TypedDecision(False, probability=0.95, confidence="high")

    monkeypatch.setattr(_llm_judge, "llm_decision_typed", fake)


def test_reversible_stop_is_pushed_back(tmp_path, monkeypatch) -> None:
    """症状②：可回滚的工程选型停轮等用户 → 强制续跑，要求标注假设自行决断。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _judge(monkeypatch, is_stop=True, needs_user=False)
    r = fg._on_pre_verify(
        session_id="s_rev", attempt=0, final_response=_ASK_REVERSIBLE, changed_paths=[],
    )
    assert r.get("action") == "continue"
    assert "假设" in r.get("message", "")


def test_reversible_stop_with_unlisted_wording_still_caught(tmp_path, monkeypatch) -> None:
    """停轮识别走语义不走词表：措辞里没有任何「拍板/等你/必须先确认」字样也照样触发。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _judge(monkeypatch, is_stop=True, needs_user=False)
    r = fg._on_pre_verify(
        session_id="s_unusual", attempt=0, final_response=_ASK_REVERSIBLE_UNUSUAL, changed_paths=[],
    )
    assert r.get("action") == "continue"
    assert "假设" in r.get("message", "")


def test_irreversible_plain_text_stop_redirected_to_clarify(tmp_path, monkeypatch) -> None:
    """症状①：真须拍板事项用纯文本停轮 → 强制改为 clarify 选项工具调用。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _judge(monkeypatch, is_stop=True, needs_user=True)
    r = fg._on_pre_verify(
        session_id="s_irr", attempt=0, final_response=_ASK_IRREVERSIBLE, changed_paths=[],
    )
    assert r.get("action") == "continue"
    assert "clarify" in r.get("message", "")


def test_irreversible_stop_that_used_clarify_passes(tmp_path, monkeypatch) -> None:
    """已经走了 clarify 工具的停轮不再打回（不重复惩罚正确形态）。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _judge(monkeypatch, is_stop=True, needs_user=True)
    monkeypatch.setattr(fg, "_turn_used_clarify", lambda sid: True)
    r = fg._on_pre_verify(
        session_id="s_clarified", attempt=0, final_response=_ASK_IRREVERSIBLE, changed_paths=[],
    )
    assert r == {}


def test_judge_unavailable_leaves_stop_untouched(tmp_path, monkeypatch) -> None:
    """第二步判定通道故障（None）→ 不动停轮（fail-open）。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _judge(monkeypatch, is_stop=True, needs_user_none=True)
    r = fg._on_pre_verify(
        session_id="s_none", attempt=0, final_response=_ASK_REVERSIBLE, changed_paths=[],
    )
    assert r == {}


def test_plain_answer_without_stop_untouched(tmp_path, monkeypatch) -> None:
    """正常汇报/答题不触发本闸门：第一步判「不是停轮」后不再做第二步。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    keys: list = []

    from plugins import _llm_judge
    from plugins._llm_judge import TypedDecision

    def spy(**kwargs):
        key = kwargs.get("true_key")
        keys.append(key)
        if key == "is_stop":
            return TypedDecision(False, probability=0.9, confidence="high")
        return TypedDecision(False, probability=0.9, confidence="high")

    monkeypatch.setattr(_llm_judge, "llm_decision_typed", spy)
    r = fg._on_pre_verify(
        session_id="s_plain", attempt=0,
        final_response="这个开关默认是关的，打开后每天凌晨两点跑一次。", changed_paths=[],
    )
    assert r == {}
    assert "needs_user" not in keys


def test_cron_silent_token_skips_no_advice_judge(tmp_path, monkeypatch) -> None:
    """定时任务静默标记不是拍板请求：不调判定件、不强制重写。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    calls: list = []
    monkeypatch.setattr(
        fg, "_decision_lacks_advice",
        lambda text, deadline=None: calls.append(text) or True,
    )
    r = fg._no_advice_nudge("[SILENT]", attempt=0, session_id="s_silent")
    assert r == {}
    assert calls == []
