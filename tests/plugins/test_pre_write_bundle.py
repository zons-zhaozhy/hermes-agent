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
    assert out is not None and "提醒" in out["notes"]
    # 提醒不许变成拦截：调用方见到 action == "block" 就真的拦下这次写入
    # （hermes_cli/plugins.py::_resolve_block_from_details 只认这个字段），
    # 但调用方也只认 block/approve，其余返回值丢弃——所以正文走 notes，
    # 由聚合钩子挂进待发队列送到工具结果里。
    assert out.get("action") != "block"  # 期望: 只有提醒时放行，只把话带到结果里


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


def test_soft_only_note_reaches_the_tool_result_without_blocking(monkeypatch) -> None:
    """只有提醒时：不拦这次写入，但正文要经待发队列送到工具结果里。

    调用方只认 block/approve 两种指令，其余返回值被静默丢弃（hermes_cli/plugins.py::
    _get_pre_tool_call_directive_details），所以提醒不能靠返回值送达。
    """
    from plugins import _advisory
    from plugins import guards as guards_pkg
    from plugins.guards import pre_write_bundle as bundle_mod

    _advisory._PENDING.clear()

    class _Ctx:
        def __init__(self) -> None:
            self.hooks: list[tuple[str, Any]] = []

        def register_hook(self, name: str, fn: Any, *a: Any, **kw: Any) -> None:
            self.hooks.append((name, fn))

    # 走真实注册路径，但让聚合的四道判定里只命中一条提醒
    monkeypatch.setattr(bundle_mod, "run_checks",
                        lambda checks, **kw: {"notes": "[写前检查 · 提醒] 只有一条提醒"})
    ctx = _Ctx()
    guards_pkg.register(ctx)
    bundled = [cb for name, cb in ctx.hooks
               if name == "pre_tool_call" and getattr(cb, "__module__", "") == "plugins.guards"]
    assert bundled  # 期望: 聚合钩子在场
    args = {"path": "/tmp/zz_soft_only_probe.py"}
    outs = [cb(tool_name="write_file", args=args, session_id="s-soft", tool_call_id="c1")
            for cb in bundled]
    assert not [o for o in outs if isinstance(o, dict) and o.get("action") == "block"]  # 期望: 不拦
    note = _advisory.append_notes(tool_name="write_file", args=args,
                                  result='{"output": "written", "exit_code": 0}',
                                  tool_call_id="c1", session_id="s-soft")
    assert note is not None and "只有一条提醒" in note  # 期望: 正文随结果送达


def test_a_real_duplicate_check_verdict_arrives_as_a_note_not_a_veto() -> None:
    """真实判定的命中（不是假的提醒正文）：查重判出重复实现，走聚合之后仍只提醒、不拦。

    duplicate_check 的判定函数单独调用会返回 action="block"。合进写前检查后，
    这条命中要降为提醒，并且正文真的出现在这次写入的工具结果里。
    """
    from plugins import _advisory
    from plugins import guards as guards_pkg

    _advisory._PENDING.clear()

    class _Ctx:
        def __init__(self) -> None:
            self.hooks: list[tuple[str, Any]] = []

        def register_hook(self, name: str, fn: Any, *a: Any, **kw: Any) -> None:
            self.hooks.append((name, fn))

    ctx = _Ctx()
    guards_pkg.register(ctx)
    bundled = [cb for name, cb in ctx.hooks
               if name == "pre_tool_call" and getattr(cb, "__module__", "") == "plugins.guards"]
    assert bundled  # 期望: 聚合钩子在场
    # 这个符号名在标准库 turtledemo 里已有同名定义，查重会判成疑似重复实现
    args = {"path": "/tmp/zz_dup_probe_real.py", "content": "def f():\n    return 1\n"}
    cid = "c-dup-real"
    outs = [cb(tool_name="write_file", args=args, session_id="s-dup-real",
               tool_call_id=cid, cwd="/tmp") for cb in bundled]
    assert not [o for o in outs if isinstance(o, dict) and o.get("action") == "block"]  # 期望: 不拦
    note = _advisory.append_notes(tool_name="write_file", args=args,
                                  result='{"output": "written", "exit_code": 0}',
                                  tool_call_id=cid, session_id="s-dup-real")
    assert note is not None  # 期望: 查重的结论随这次写入的结果送回
    assert "查重" in note or "重复" in note  # 期望: 送到的是查重那条结论


def test_coding_standards_and_test_probe_verdicts_also_arrive_as_notes() -> None:
    """另两道检查的真实命中：编码规范违规、测试文件导入的模块没跑过，都只提醒不拦。

    两道各自的判定函数单独调用都返回 action="block"；合进写前检查后要降为提醒，
    并且正文出现在这次写入的工具结果里。
    """
    from plugins import _advisory
    from plugins import guards as guards_pkg

    root = Path(__file__).resolve().parents[2]
    cases = [
        ("coding standards：except 块里只有 pass",
         {"path": "/tmp/zz_cs_probe_real.py",
          "content": "def f():\n    try:\n        return 1\n    except Exception:\n        pass\n"},
         "CodingStandards"),
        ("test probe：测试导入的仓库内模块本会话没跑过",
         {"path": str(root / "tests" / "test_zz_probe_real.py"),
          "content": "from hermes_constants import get_hermes_home\n\n"
                     "def test_x():\n    assert get_hermes_home()\n"},
         "TEST-PROBE"),
    ]

    class _Ctx:
        def __init__(self) -> None:
            self.hooks: list[tuple[str, Any]] = []

        def register_hook(self, name: str, fn: Any, *a: Any, **kw: Any) -> None:
            self.hooks.append((name, fn))

    for label, args, marker in cases:
        _advisory._PENDING.clear()
        ctx = _Ctx()
        guards_pkg.register(ctx)
        bundled = [cb for name, cb in ctx.hooks
                   if name == "pre_tool_call"
                   and getattr(cb, "__module__", "") == "plugins.guards"]
        assert bundled  # 期望: 聚合钩子在场
        cid = f"c-real-{marker}"
        sid = f"s-real-{marker}"
        outs = [cb(tool_name="write_file", args=args, session_id=sid,
                   tool_call_id=cid, cwd=str(root)) for cb in bundled]
        assert not [o for o in outs if isinstance(o, dict) and o.get("action") == "block"], label
        note = _advisory.append_notes(tool_name="write_file", args=args,
                                      result='{"output": "written", "exit_code": 0}',
                                      tool_call_id=cid, session_id=sid)
        assert note is not None and marker in note, label  # 期望: 这一道的结论随结果送回
