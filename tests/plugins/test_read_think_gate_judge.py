"""read_think_gate 调查质量评审：调用链完整（导入不坏）、关思考、反馈原文透传。

坏损形态（2026-12-31 实测）：评审从 agent.auxiliary_client 导入已不存在的
build_judge_thinking_extra_body，每次调用 ImportError → fail-closed；配置里
use_llm_judge=false 把坏损盖住，调查门退化成「3 次读 + 300 字」的计数门。
"""
from __future__ import annotations

import types

from plugins.read_think_gate import gate as g


class _FakeCompletions:
    def __init__(self, reply: str):
        self.reply = reply
        self.kwargs: dict = {}

    def create(self, **kwargs):
        self.kwargs = kwargs
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=self.reply))]
        )


def _patch_client(monkeypatch, reply: str):
    fake = _FakeCompletions(reply)
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake))
    monkeypatch.setattr("agent.auxiliary_client.get_text_auxiliary_client",
                        lambda task: ((client, "judge-model") if task == "investigation_judge" else (None, "")))


def test_judge_call_does_not_import_a_removed_helper(monkeypatch):
    _patch_client(monkeypatch, "APPROVED")
    approved, feedback, infra = g._judge_investigation("修 X", "patch", "read_file a.py", "症状 a.py:1 根因 b.py:2", [])
    assert (approved, feedback, infra) == (True, "", False)  # 期望: 评审链路通，不再按基础设施故障锁死


def test_judge_disables_thinking_like_sibling_judges(monkeypatch):
    _patch_client(monkeypatch, "APPROVED")
    g._judge_investigation("修 X", "patch", "read_file a.py", "症状 a.py:1 根因 b.py:2", [])
    import agent.auxiliary_client as aux
    fake = aux.get_text_auxiliary_client("investigation_judge")[0].chat.completions
    assert fake.kwargs["extra_body"].get("reasoning_effort") == "none"  # 期望: 判定件关思考，同 _llm_judge


def test_judge_returns_item_feedback_verbatim(monkeypatch):
    _patch_client(monkeypatch, "A. PASS\nB. PASS\nF. FAIL: 没有症状位置与根因位置，也没有复现命令\nNEEDS_MORE_WORK")
    approved, feedback, infra = g._judge_investigation("修 X", "patch", "read_file a.py", "根因是 X", [])
    assert approved is False and infra is False
    assert "F. FAIL" in feedback and "NEEDS_MORE_WORK" not in feedback  # 期望: 逐项反馈原文回传给模型


def test_judge_prompt_states_the_root_cause_chain_requirement():
    assert "F. 根因链" in g._JUDGE_PROMPT and "6 条全 PASS" in g._JUDGE_PROMPT  # 期望: 评审项含根因链
