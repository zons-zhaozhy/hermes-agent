"""finish_guard：宣称修复缺陷却没给「修复前红、修复后绿」的复现证据 → 打回一次补证据。

事故形态（2026-12-31 本会话实测）：第一版修复只给续跑指令加了一句字面词，单元测试绿、
回放绿，回复写「已修复」；真机一跑仍三次打回——测试是按同一个假设写的，没有独立的
红转绿证据。门禁要求：修复类声明必须同时给出修复前的失败输出与修复后的通过输出。
"""
from __future__ import annotations

from plugins import finish_guard as fg
from plugins._llm_judge import TypedDecision


def _patch_judge(monkeypatch, verdict):
    monkeypatch.setattr(fg, "_judge_fix_repro_once", lambda text: TypedDecision(verdict, probability=0.95, confidence="high"))


_FIX_CLAIM = "已修复停轮门禁误拦的问题。提交 1d0ffb364fb。"


def test_fix_claim_without_repro_is_nudged_once(monkeypatch):
    _patch_judge(monkeypatch, True)
    out = fg._on_pre_verify(attempt=0, session_id="s-fixrepro-1", final_response=_FIX_CLAIM, changed_paths=["/tmp/x.py"])
    assert out.get("action") == "continue"
    assert "修复前" in out["message"] and "修复后" in out["message"]  # 期望: 指令点名要哪两份输出
    again = fg._on_pre_verify(attempt=1, session_id="s-fixrepro-1", final_response=_FIX_CLAIM, changed_paths=["/tmp/x.py"])
    assert again == {}  # 期望: 同一停轮序列只为复现证据打回一次


def test_fix_claim_with_repro_passes(monkeypatch):
    _patch_judge(monkeypatch, False)
    out = fg._on_pre_verify(attempt=0, session_id="s-fixrepro-2", final_response=_FIX_CLAIM, changed_paths=["/tmp/x.py"])
    assert out == {}  # 期望: 带红转绿证据的修复声明放行


def test_zero_edit_turn_is_not_judged(monkeypatch):
    calls = []
    monkeypatch.setattr(fg, "_judge_fix_repro_once", lambda text: calls.append(text) or TypedDecision(True, probability=0.95, confidence="high"))
    out = fg._on_pre_verify(attempt=0, session_id="s-fixrepro-3", final_response=_FIX_CLAIM, changed_paths=[])
    assert out == {} and calls == []  # 期望: 零写入回合是回答，不走修复证据判定
