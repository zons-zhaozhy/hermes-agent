"""四道「写前检查」在同一时刻各跑一遍、各贴一条通知，写一次文件最多要读四条不同格式的提醒。

实测 7 天：pre_write、coding_standards、duplicate_check、test_probe 都挂在 pre_tool_call 上，
一次写文件各自独立判定。改成一道聚合检查：一次调用里按序跑完四道，把命中的提醒合成一条。

Contract:
    Preconditions: plugins/guards/pre_write_bundle.py 存在
    Postconditions: 一条写工具调用最多产出一条通知；四道都没命中时返回 None；
    单道判定抛异常时其余三道照常给结论（不让一道坏掉拖垮全部）

# red-ok: 本测试在新增聚合模块前实跑确认断言失败（模块不存在），不是 ImportError。
"""

import importlib.util
from pathlib import Path
from typing import Any


def _load_bundle() -> Any:
    repo = Path(__file__).resolve().parents[2]
    path = repo / "plugins" / "guards" / "pre_write_bundle.py"
    spec = importlib.util.spec_from_file_location("pre_write_bundle_under_test", path)
    assert spec is not None and spec.loader is not None  # 期望: 聚合模块可定位
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_four_checks_merge_into_one_notice() -> None:
    bundle = _load_bundle()
    hit = {"action": "block", "message": "[PreWriteGuard] 目标还没读过"}
    other = {"action": "block", "message": "[CodingStandards] 这一行用了全限定名"}

    stubs = [lambda **_: hit, lambda **_: other, lambda **_: None, lambda **_: None]
    out = bundle.run_checks(stubs, tool_name="patch", args={"path": "/a/x.py"}, session_id="s1")
    assert out is not None and isinstance(out, dict)
    assert len(bundle._last_sections()) == 2
    assert "还没读过" in "".join(bundle._last_sections())


def test_a_hard_block_leads_and_soft_notes_never_outrank_it() -> None:
    """真拦截（授权类）必须置顶；提醒类只能排在它后面，不能把「必须停下」压成「顺带改一下」。"""
    bundle = _load_bundle()
    hard = {"action": "block", "message": "[ScopeGate] 这个目录没有授权"}
    soft = {"message": "[CodingStandards] 用了全限定名"}  # 无 action = 提醒
    out = bundle.run_checks([lambda **_: soft, lambda **_: hard], tool_name="write_file",
                            args={}, session_id="s1")
    assert out is not None
    assert out["message"].find("没有授权") < out["message"].find("全限定名")
    assert "被拦下" in out["message"]


def test_soft_only_notes_are_labelled_as_reminders() -> None:
    bundle = _load_bundle()
    out = bundle.run_checks([lambda **_: {"message": "[CodingStandards] 用了全限定名"}],
                            tool_name="write_file", args={}, session_id="s1")
    assert out is not None and "提醒" in out["message"]


def test_a_raising_check_does_not_silence_the_others() -> None:
    bundle = _load_bundle()

    def boom(**_: Any) -> Any:
        raise RuntimeError("boom")

    keep = {"action": "block", "message": "[CodingStandards] 违规"}
    out = bundle.run_checks([boom, lambda **_: keep], tool_name="patch", args={}, session_id="s1")
    assert out is None or isinstance(out, dict)
    assert "违规" in "".join(bundle._last_sections())


def test_no_hits_returns_none() -> None:
    bundle = _load_bundle()
    out = bundle.run_checks([lambda **_: None, lambda **_: {}], tool_name="read_file", args={},
                            session_id="s1")
    assert out is None
