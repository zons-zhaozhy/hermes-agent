"""四轴副防线与 ReadThink 主闸门说的是同一件事（根因/影响与风险/方案/验证）。

同一会话、同一目标，被主闸门拦过之后副防线再把同一段长文贴一遍，只是重复。
7 天实测：四轴提示 1,257 次、ReadThink 调查门禁 1,667 次，正文几乎相同。

Contract:
    Preconditions: plugins/guards/four_axis.py 存在
    Postconditions: 主闸门刚拦过时副防线只回一行刻度；没拦过时仍给完整指引

# red-ok: 本测试在修改前实跑确认断言失败（副防线每次都整段重贴），不是 ImportError。
"""

import importlib.util
from pathlib import Path
from typing import Any


def _load_guard() -> Any:
    repo = Path(__file__).resolve().parents[2]
    path = repo / "plugins" / "guards" / "four_axis.py"
    spec = importlib.util.spec_from_file_location("four_axis_dedup_under_test", path)
    assert spec is not None and spec.loader is not None  # 期望: 插件文件可定位
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_main_gate_blocked_turns_full_guidance_into_one_line() -> None:
    guard = _load_guard()
    full = guard._block_message("patch", ["根因"])
    assert full is not None and len(full["message"]) > 400  # 基准：完整指引是长文

    guard._note_main_gate_block("s1", "patch", "/a/x.py")
    short = guard._block_message("patch", ["根因"], main_gate_blocked=True)
    assert short is not None and len(short["message"]) < 400
    assert "四轴" in short["message"] or "同上" in short["message"]


def test_without_a_main_gate_block_the_full_message_stays() -> None:
    guard = _load_guard()
    out = guard._block_message("patch", ["根因"], main_gate_blocked=False)
    assert out is not None and len(out["message"]) > 400


def test_note_main_gate_block_is_scoped_to_session_and_target() -> None:
    guard = _load_guard()
    guard._note_main_gate_block("s1", "patch", "/a/x.py")
    assert guard._main_gate_blocked("s1", "patch", "/a/x.py") is True
    assert guard._main_gate_blocked("s2", "patch", "/a/x.py") is False
    assert guard._main_gate_blocked("s1", "patch", "/a/y.py") is False
