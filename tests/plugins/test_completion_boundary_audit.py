"""completion-boundary-audit 跨轮消项闭环回归测试。

背景（2026-09-25 用户实录）：AI 每轮回复都披露未验证边界，但披露完就
撂挑子——下一轮把同一批边界原样再抄一遍，从不逐项消。根因：防线只有
「披露义务」没有「闭环义务」——judge 判据是「完成声明且未披露」才标记，
披露了就放行，披露成了免罪金牌。

根治：跨轮对账状态机——披露了边界 → 记 pending；下轮注入消项红牌
（能验证的当轮贴原始输出，外部依赖项写依赖方+等待条件）；同批 pending
连续 ≥2 轮未消 → 注入升级语；回复不再含边界且含完成声明 → 视为已消项。

Contract:
  Preconditions: 独立会话 state；judge 全部 monkeypatch（零真实 LLM 调用）
  Postconditions: 全部断言通过 = 状态机各转移正确、fail-open 不动状态、
                  旧「补披露」路径不回归
"""

from __future__ import annotations

import logging
import sys

import pytest

from plugins import finish_guard
from plugins.finish_guard import completion_boundary_audit as completion_module
# 本文件其它用例会就地替换 _judge_reply_side 且不还原：在加载时抓住真实实现。
_real_judge_reply_side = completion_module._judge_reply_side


def _load_plugin():
    """加载迁入 finish_guard 后的真实子模块。"""
    return completion_module


class _FakeCtx:
    """收集 register_hook 注册的钩子，供测试直接驱动。"""

    def __init__(self):
        self.hooks = {}

    def register_hook(self, name, fn):
        self.hooks[name] = fn


def _mk(mod, judge_result, sid):
    """装配插件：monkeypatch judge 返回固定结果，返回 (audit, inject, state)。"""
    ctx = _FakeCtx()
    mod.register(ctx)
    mod._judge_reply_side = lambda text: judge_result
    mod.llm_judge_bool = lambda **kw: None
    mod.llm_judge_multi = lambda **kw: {k: None for k in kw["keys"]}
    audit = ctx.hooks["transform_llm_output"]
    inject = ctx.hooks["pre_llm_call"]
    state = mod._state(sid)
    state.clear()
    return audit, inject, state


_LONG_TEXT = "修复已完成并全部提交。" + "细节说明" * 40  # 超过 _MIN_LENGTH
_LONG_TEXT2 = "部署已完成，全部通过。" + "补充说明" * 40  # 第 2 轮不同措辞（同文会被去重跳过）
_LONG_TEXT3 = "发布已完成，没有遗留。" + "另行说明" * 40  # 第 3 轮再次换措辞


@pytest.fixture(autouse=True)
def _clean_state():
    original_state = completion_module._state
    original_resolve = completion_module._resolve_verdict
    yield
    completion_module._state = original_state
    # 个别用例把判定函数换成抛错桩; 不还原会让其后的用例全部空转通过
    completion_module._resolve_verdict = original_resolve
    from plugins._shared_state import clear_session
    clear_session("cba-test")


def test_disclosed_boundary_sets_pending():
    """披露了边界 + 完成声明 → 记 pending（下一轮注入消项红牌）。

    期望：旧代码（披露即放行）不记 pending → 本用例在旧代码上跑红。
    """
    mod = _load_plugin()
    audit, inject, state = _mk(
        mod,
        {"uncertain": False, "needs_audit": False,
         "done_claim": True, "has_boundary": True},
        "cba-test",
    )
    assert audit(_LONG_TEXT, session_id="cba-test") is None  # 恒不改用户回复
    assert state.get("pending_reminder") is True  # 期望: 披露≠豁免，记 pending
    msg = inject(session_id="cba-test")
    assert msg is not None and "消" in msg["context"]  # 期望: 注入消项红牌


def test_idle_chat_turns_clear_the_pending_reminder():
    """挂起的边界提醒不能一直挂着: 连续两条不是交付声明的短回复后清零。"""
    mod = _load_plugin()
    audit, inject, state = _mk(
        mod,
        {"uncertain": False, "needs_audit": False,
         "done_claim": True, "has_boundary": True},
        "cba-test",
    )
    audit(_LONG_TEXT, session_id="cba-test")
    assert state.get("pending_reminder") is True
    for _ in range(mod._IDLE_TURNS_TO_CLEAR):
        audit("好的，谢谢。", session_id="cba-test")
    assert state.get("pending_reminder") is False  # 期望: 话题已离开交付, 旧账清零
    assert inject(session_id="cba-test") is None  # 期望: None=不再逐轮注入消项红牌


def test_stale_escalates():
    """同批边界连续 2 轮未消 → 注入升级语。"""
    mod = _load_plugin()
    judge = {"uncertain": False, "needs_audit": False,
             "done_claim": True, "has_boundary": True}
    audit, inject, _ = _mk(mod, judge, "cba-test")
    audit(_LONG_TEXT, session_id="cba-test")  # 第 1 轮
    inject(session_id="cba-test")
    audit(_LONG_TEXT2, session_id="cba-test")  # 第 2 轮：换了措辞仍原样披露未消项
    msg = inject(session_id="cba-test")
    assert msg is not None
    # 期望: stale>=2 时升级语点名「连续未消」
    assert ("连续" in msg["context"]) or ("撂挑子" in msg["context"])


def test_user_correction_supersedes_the_reminder():
    """用户这轮当面纠正 → 不注入催办、挂账清零 (真人的纠正比自动催办新)。

    背景: 用户连说「说人话」, 每轮都被塞「必须逐项消项、贴原始输出」, 回复越写越像报告。
    判官不可用或判为非纠正时, 行为与原先逐位相同。
    """
    mod = _load_plugin()
    judge = {"uncertain": False, "needs_audit": False, "done_claim": True, "has_boundary": True}
    audit, inject, state = _mk(mod, judge, "cba-test")
    audit(_LONG_TEXT, session_id="cba-test")
    assert state.get("pending_reminder") is True and state.get("streak") == 1
    mod._user_correcting = lambda message: True
    assert inject(session_id="cba-test", user_message="说人话") is None
    assert not state.get("pending_reminder") and state.get("streak") == 0  # 账清零: 下个无关问题不再挨催办
    assert inject(session_id="cba-test") is None

    audit(_LONG_TEXT2, session_id="cba-test")
    assert state.get("pending_reminder") is True
    mod._user_correcting = lambda message: False  # 用户在追问同一个交付: 照常催办
    msg = inject(session_id="cba-test", user_message="那第二项呢？")
    assert msg is not None and "连续" in msg["context"]

    audit(_LONG_TEXT3, session_id="cba-test")
    assert state.get("pending_reminder") is True
    mod._user_correcting = lambda message: None  # 判官不可用: 行为与原先相同
    assert inject(session_id="cba-test", user_message="说人话") is not None


def test_resolved_boundary_clears_pending():
    """红牌后回复不再列边界且含完成声明 → 视为已消项，清状态。"""
    mod = _load_plugin()
    audit, inject, state = _mk(
        mod,
        {"uncertain": False, "needs_audit": False,
         "done_claim": True, "has_boundary": True},
        "cba-test",
    )
    audit(_LONG_TEXT, session_id="cba-test")
    # 下一轮：全部消项，回复只报结果无边界清单（换措辞避开同文去重）
    mod._judge_reply_side = lambda text: {
        "uncertain": False, "needs_audit": False,
        "done_claim": True, "has_boundary": False}
    audit(_LONG_TEXT2, session_id="cba-test")
    assert not state.get("pending_reminder")  # 期望: 已消项清 pending
    assert inject(session_id="cba-test") is None  # 期望: 不再注入


def test_undisclosed_path_unchanged():
    """旧路径（完成声明+无披露→补披露红牌）不回归。"""
    mod = _load_plugin()
    audit, inject, state = _mk(
        mod,
        {"uncertain": False, "needs_audit": True,
         "done_claim": True, "has_boundary": False},
        "cba-test",
    )
    audit(_LONG_TEXT, session_id="cba-test")
    assert state.get("pending_reminder") is True
    msg = inject(session_id="cba-test")
    assert msg is not None and "披露" in msg["context"]  # 期望: 仍是补披露红牌


def test_judge_unavailable_is_logged_without_user_rewrite(caplog):
    """judge 返回 None → 状态与日志可见，不能伪装成正常通过或污染答案。"""
    mod = _load_plugin()
    audit, inject, state = _mk(mod, None, "cba-test")
    with caplog.at_level(
        logging.WARNING, logger="plugins.finish_guard.completion_boundary_audit"
    ):
        out = audit(_LONG_TEXT, session_id="cba-test")
        msg = inject(session_id="cba-test")
    assert out is None
    assert state.get("audit_unavailable") is True
    assert state.get("judge_failure_count") == 1
    assert msg is None
    assert "audit unavailable" in caplog.text
    assert "reminder skipped" in caplog.text


def test_judge_failure_opens_session_breaker(caplog):
    """连续失败不得每轮白等同一个坏通道：熔断期内直接复用不可用状态。"""
    mod = _load_plugin()
    calls = []

    def _failing_judge(text):
        calls.append(text)

    audit, _inject, state = _mk(mod, None, "cba-test")
    mod._judge_reply_side = _failing_judge
    with caplog.at_level(
        logging.WARNING, logger="plugins.finish_guard.completion_boundary_audit"
    ):
        first = audit(_LONG_TEXT, session_id="cba-test")
        second = audit(_LONG_TEXT2, session_id="cba-test")
    assert first is None and second is None
    assert "audit unavailable" in caplog.text
    assert "breaker active" in caplog.text
    assert len(calls) == 1  # 第二次命中熔断，不再调用 judge
    assert state.get("judge_failure_count") == 1


def test_malformed_shared_judge_falls_back_to_multi_judge():
    """A non-mapping shared verdict is one channel failing, not permission to skip audit."""
    mod = _load_plugin()
    audit, _inject, state = _mk(mod, "not-a-verdict", "cba-test")
    calls = []

    def _fallback(**kwargs):
        calls.append(kwargs)
        return {"done_claim": True, "has_boundary": False}

    mod.llm_judge_multi = _fallback
    assert audit(_LONG_TEXT, session_id="cba-test") is None
    assert calls
    assert state.get("pending_reminder") is True


def test_partial_shared_judge_falls_back_to_multi_judge():
    """One missing verdict key falls back instead of treating a half-answer as final."""
    mod = _load_plugin()
    audit, _inject, state = _mk(
        mod, {"done_claim": True, "has_boundary": None}, "cba-test",
    )

    mod.llm_judge_multi = lambda **kwargs: {
        "done_claim": True,
        "has_boundary": False,
    }
    assert audit(_LONG_TEXT, session_id="cba-test") is None
    assert state.get("pending_reminder") is True


def test_audit_internal_error_is_logged_without_user_rewrite(caplog):
    """An exception inside audit bookkeeping must not restore the old silent fail-open."""
    mod = _load_plugin()
    audit, _inject, state = _mk(mod, None, "cba-test")

    def _boom(_text):
        raise RuntimeError("verdict parser crashed")

    mod._resolve_verdict = _boom
    with caplog.at_level(
        logging.WARNING, logger="plugins.finish_guard.completion_boundary_audit"
    ):
        out = audit(_LONG_TEXT, session_id="cba-test")
    assert out is None
    assert state.get("audit_unavailable") is True
    assert "internal error" in caplog.text


def test_reminder_injection_failure_reaches_fail_closed_dispatch():
    """The audit gate must not swallow its own pre_llm failure back into a silent allow."""
    mod = _load_plugin()
    _audit, inject, _state = _mk(mod, None, "cba-test")

    def _state_broken(_sid):
        raise RuntimeError("session state unavailable")

    mod._state = _state_broken
    with pytest.raises(RuntimeError, match="session state unavailable"):
        inject(session_id="cba-test")


def test_no_done_claim_no_pending():
    """无完成声明的进度汇报（列了待办边界）→ 不记 pending。"""
    mod = _load_plugin()
    audit, _, state = _mk(
        mod,
        {"uncertain": False, "needs_audit": False,
         "done_claim": False, "has_boundary": True},
        "cba-test",
    )
    audit(_LONG_TEXT, session_id="cba-test")
    assert not state.get("pending_reminder")  # 期望: 进行中汇报不打扰


def test_skip_excuse_is_flagged_and_survives_style_correction():
    """把不验证归因于环境/范围且没贴绕开尝试 → 下一轮注入「借口不成立」红牌。

    用户当面骂偷懒时这张红牌不能让位: 那一刻正是最该注入的时刻。
    旧代码没有 skip_excuse 维度, 只会给普通消项牌 → 本用例在旧代码上跑红。
    """
    mod = _load_plugin()
    audit, inject, state = _mk(
        mod,
        {"done_claim": True, "has_boundary": True, "skip_excuse": True},
        "cba-test",
    )
    assert audit(_LONG_TEXT, session_id="cba-test") is None
    assert state.get("pending_reminder") is True
    mod._user_correcting = lambda message: True
    msg = inject(session_id="cba-test", user_message="又拿环境当借口，偷懒！")
    assert msg is not None and "【借口不成立】" in msg["context"]
    assert not state.get("skip_excuse")
    assert inject(session_id="cba-test") is None  # 注入一次即消费


def test_reply_with_a_real_workaround_gets_the_resolve_card_not_the_excuse_card():
    """贴了绕开尝试的回复不算借口: 走原有消项路径, 红牌里不出现「借口不成立」。"""
    mod = _load_plugin()
    audit, inject, _state = _mk(
        mod,
        {"done_claim": True, "has_boundary": True, "skip_excuse": False},
        "cba-test",
    )
    audit(_LONG_TEXT, session_id="cba-test")
    msg = inject(session_id="cba-test")
    assert msg is not None and "【消项闭环】" in msg["context"]
    assert "【借口不成立】" not in msg["context"]


def test_finish_guard_owner_registers_boundary_resolution_reminder():
    """The required finish owner must expose the audit's cross-turn reminder."""
    mod = _load_plugin()
    state = mod._state("cba-test")
    state.clear()
    state["pending_reminder"] = True
    state["streak"] = 1

    class _OwnerCtx:
        def __init__(self):
            self.hooks: dict[str, list] = {}

        def register_hook(self, name: str, fn):
            self.hooks.setdefault(name, []).append(fn)

    ctx = _OwnerCtx()
    finish_guard.register(ctx)
    contexts = [
        result["context"]
        for callback in ctx.hooks["pre_llm_call"]
        if (result := callback(session_id="cba-test")) and "context" in result
    ]

    assert any("【消项闭环】" in context for context in contexts)


def test_absent_reply_side_plugin_is_reported_once_per_process(monkeypatch, caplog):
    """reply-certainty-checker 被停用是预期状态：留一条记录即可。

    期望：同一进程里连续多次取不到该插件，告警只有一条；判定结果照旧为「不可用」。
    """
    def _missing(name):
        raise ModuleNotFoundError(name)

    for name in ("hermes_plugins.reply_certainty_checker", "plugins.reply_certainty_checker"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(completion_module, "_import_module", _missing)
    monkeypatch.setattr(completion_module, "_reply_side_absence_logged", False, raising=False)
    with caplog.at_level(logging.WARNING, logger=completion_module.logger.name):
        for _ in range(3):
            assert _real_judge_reply_side("一段足够长的回复文本") is None
    reports = [r for r in caplog.records
               if r.levelno >= logging.WARNING and "reply-side" in r.getMessage()]
    assert len(reports) == 1
