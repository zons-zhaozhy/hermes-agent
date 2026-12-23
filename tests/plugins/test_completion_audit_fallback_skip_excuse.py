"""兜底判定通道必须也问 skip_excuse，否则「借口红牌」永远不触发。

事故形态（2026-12-23 用户主诉「做事情很不彻底、很不到位」）：finish_guard 的
completion_boundary_audit 有两套判定通道——
  * reply-side 合并通道（reply-certainty-checker 插件提供，含 skip_excuse 键）
  * 兜底通道 _resolve_verdict（该插件未启用时走这条）
而兜底通道的 _VERDICT_SYSTEM 只问 done_claim / has_boundary 两个键，skip_excuse
被硬编码成 False。本机 `hermes plugins list` 显示 reply-certainty-checker 是
`not enabled`，所以走的一直是兜底通道：skip_excuse 恒为 False，借口红牌
（`_INJECT_EXCUSE`，2026-09-25 加的「以环境/范围为理由跳过验证」拦截）一次都没
触发过——回答提问时草草收尾永远不会被机器拦住，只能靠用户盯着。

契约：兜底通道的判定说明必须包含 skip_excuse 这一问，解析时取它的布尔值。
"""

from __future__ import annotations

import plugins.finish_guard.completion_boundary_audit as cba


def test_fallback_verdict_asks_skip_excuse(monkeypatch) -> None:
    """兜底通道发问时，keys 里必须带上 skip_excuse（否则判定器不会答这个键）。"""
    monkeypatch.setattr(cba, "_judge_reply_side", lambda text: None)
    seen: dict = {}

    def fake_multi(**kwargs):
        seen["keys"] = list(kwargs.get("keys", []))
        seen["system"] = kwargs.get("system", "")
        return {"done_claim": False, "has_boundary": False, "skip_excuse": False}

    monkeypatch.setattr(cba, "llm_judge_multi", fake_multi)
    cba._resolve_verdict("一段足够长的回复内容，用来触发判定通道，不短于八十个字符。" * 3)
    assert "skip_excuse" in seen["keys"], "兜底通道没问 skip_excuse"
    assert "skip_excuse" in seen["system"], "判定说明里没有 skip_excuse 的定义"


def test_fallback_channel_carries_skip_excuse(monkeypatch) -> None:
    """reply-side 不可用 → 兜底通道；judge 说 skip_excuse=True，就传下去。"""
    monkeypatch.setattr(cba, "_judge_reply_side", lambda text: None)

    def fake_multi(**kwargs):
        assert "skip_excuse" in kwargs.get("keys", []), "兜底通道没问 skip_excuse"
        return {"done_claim": False, "has_boundary": False, "skip_excuse": True}

    monkeypatch.setattr(cba, "llm_judge_multi", fake_multi)
    verdict = cba._resolve_verdict(
        "这个先不管，与本次改动无关，我没去查。"
        "另外还有一堆说明文字，用来确保这条回复的长度确实超过最短阈值八十字，"
        "字符串长度不够就会被快速返回分支挡住，走不到真正的判定通道，所以这里写长一些。"
    )
    assert verdict["skip_excuse"] is True


def test_fallback_channel_false_when_no_excuse(monkeypatch) -> None:
    """没有借口 → skip_excuse=False，不误伤正常回复。"""
    monkeypatch.setattr(cba, "_judge_reply_side", lambda text: None)
    monkeypatch.setattr(
        cba, "llm_judge_multi",
        lambda **kw: {"done_claim": True, "has_boundary": True, "skip_excuse": False},
    )
    verdict = cba._resolve_verdict(
        "已完成修复并跑了测试，未验证项是外部服务。"
        "这段补齐是为了让测试文本长度确实超过最短阈值八十字，从而走到真正的判定通道，"
        "否则会被快速返回分支挡住，测不出 skip_excuse 这个键的行为。"
    )
    assert verdict["skip_excuse"] is False
