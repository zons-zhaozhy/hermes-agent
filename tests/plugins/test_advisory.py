"""Behavior contracts for plugins._advisory: an advisory sub-guard's check still runs, but its
verdict rides the tool result instead of vetoing the call."""

import json
import sys
from collections import deque
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from plugins import _advisory

_BLOCK = {"action": "block", "message": "patch-first: 请用 patch 工具"}


def _clear() -> None:
    _advisory._PENDING.clear()


@pytest.fixture(autouse=True)
def _fresh_delivery_log():
    """Each test starts with an empty per-session repetition log."""
    _advisory._SEEN.clear()
    yield


def _flag_and_deliver(wrapped, call_id: str, session_id: str = "s1"):
    """One advisory flag with arguments unique to ``call_id``, then the note its result carries."""
    args = {"path": f"p-{call_id}"}
    wrapped(tool_name="write_file", args=args, session_id=session_id)
    return _advisory.append_notes(
        tool_name="write_file", args=args, result="ok", tool_call_id=call_id, session_id=session_id)


def test_block_becomes_a_pending_note_not_a_veto() -> None:
    """A wrapped check that returns block yields no directive; the message is parked for the result."""
    _clear()
    calls = []

    def check(tool_name="", args=None, **_):
        calls.append(tool_name)
        return _BLOCK

    wrapped = _advisory.wrap(check, guard_name="patch_first")
    out = wrapped(tool_name="terminal", args={"command": "sed -i s/a/b/ x.py"}, session_id="s1")
    assert out is None  # 期望: 不拦截
    assert calls == ["terminal"]  # 期望: 检查照常执行
    assert _advisory.pending_count() == 1  # 期望: 提示已暂存


def test_non_block_results_pass_through_unchanged() -> None:
    """modify/None/{} from the check reach the dispatcher exactly as before."""
    _clear()
    for value in (None, {}, {"action": "modify", "args": {"x": 1}}):
        wrapped = _advisory.wrap(lambda **_: value, guard_name="g")
        assert wrapped(tool_name="terminal", args={"command": "ls"}) == value  # 期望: 原样透传
    assert _advisory.pending_count() == 0  # 期望: 无暂存


def test_raising_check_does_not_veto() -> None:
    """An advisory check that raises is reported and drops out; it never becomes a block."""
    _clear()

    def boom(**_):
        raise RuntimeError("hook bug")

    wrapped = _advisory.wrap(boom, guard_name="g")
    assert wrapped(tool_name="terminal", args={}) is None  # 期望: 异常不升级为拦截
    assert _advisory.pending_count() == 0  # 期望: 无暂存


def test_note_is_appended_to_plain_text_result_and_consumed_once() -> None:
    _clear()
    wrapped = _advisory.wrap(lambda **_: _BLOCK, guard_name="patch_first")
    wrapped(tool_name="write_file", args={"path": "/tmp/a.py"}, session_id="s1")
    out = _advisory.append_notes(tool_name="write_file", args={"path": "/tmp/a.py"}, result="ok")
    assert out is not None and out.startswith("ok")  # 期望: 原结果保留在前
    assert "patch-first: 请用 patch 工具" in out  # 期望: 提示并入结果
    assert "不拦截" in out  # 期望: 标明这不是拦截
    assert _advisory.pending_count() == 0  # 期望: 取用即清
    again = _advisory.append_notes(tool_name="write_file", args={"path": "/tmp/a.py"}, result="ok")
    assert again is None  # 期望: 同一提示不重复出现


def test_note_goes_inside_json_output_field_so_the_result_stays_parseable() -> None:
    """Terminal results are JSON; a trailing sentence would break every downstream parser."""
    _clear()
    wrapped = _advisory.wrap(lambda **_: _BLOCK, guard_name="patch_first")
    wrapped(tool_name="terminal", args={"command": "x"}, session_id="s1")
    raw = json.dumps({"output": "hello", "exit_code": 0})
    out = _advisory.append_notes(tool_name="terminal", args={"command": "x"}, result=raw)
    parsed = json.loads(out)  # 期望: 仍是合法 JSON
    assert parsed["exit_code"] == 0  # 期望: 其它字段不变
    assert parsed["output"].startswith("hello")  # 期望: 原输出保留在前
    assert "请用 patch 工具" in parsed["output"]  # 期望: 提示并入输出字段


def test_error_results_are_not_decorated() -> None:
    """An error result already tells the model what went wrong; the note waits instead."""
    _clear()
    wrapped = _advisory.wrap(lambda **_: _BLOCK, guard_name="g")
    wrapped(tool_name="terminal", args={"command": "x"}, session_id="s1")
    out = _advisory.append_notes(tool_name="terminal", args={"command": "x"},
                                 result=json.dumps({"error": "boom"}))
    assert out is None  # 期望: 错误结果不附加
    assert _advisory.pending_count() == 1  # 期望: 提示仍在等待


def test_real_terminal_result_shape_is_decorated() -> None:
    """The terminal tool always returns an ``error`` key, null on success; a null error is a
    success result and must carry the note (regression: notes were silently parked forever)."""
    _clear()
    wrapped = _advisory.wrap(lambda **_: _BLOCK, guard_name="g")
    wrapped(tool_name="terminal", args={"command": "x"}, session_id="s1")
    live_shape = json.dumps({"output": "x = 2", "exit_code": 0, "error": None})
    out = _advisory.append_notes(tool_name="terminal", args={"command": "x"}, result=live_shape)
    assert out is not None and "不拦截" in out  # 期望: 成功结果带提醒送达
    assert _advisory.pending_count() == 0  # 期望: 送达即清
    assert json.loads(out)["error"] is None  # 期望: 原字段不变


def test_notes_are_keyed_by_tool_and_args() -> None:
    """A note parked for one call never lands on a different call of the same tool."""
    _clear()
    wrapped = _advisory.wrap(lambda **_: _BLOCK, guard_name="g")
    wrapped(tool_name="terminal", args={"command": "a"}, session_id="s1")
    other = _advisory.append_notes(tool_name="terminal", args={"command": "b"}, result="ok")
    assert other is None  # 期望: 参数不同不取用
    same = _advisory.append_notes(tool_name="terminal", args={"command": "a"}, result="ok")
    assert same is not None  # 期望: 参数相同才取用


def test_notes_follow_the_call_id_when_both_hooks_have_it() -> None:
    """Same command twice in one turn: each result carries its own call's note, never the other's."""
    _clear()
    wrapped = _advisory.wrap(lambda **_: _BLOCK, guard_name="g")
    wrapped(tool_name="terminal", args={"command": "a"}, tool_call_id="c1", session_id="s")
    first = _advisory.append_notes(tool_name="terminal", args={"command": "a"}, result="ok",
                                   tool_call_id="c2", session_id="s")
    assert first is None  # 期望: 别的调用编号取不到
    assert _advisory.pending_count() == 1  # 期望: 提示仍在等待它的调用
    own = _advisory.append_notes(tool_name="terminal", args={"command": "a"}, result="ok",
                                 tool_call_id="c1", session_id="s")
    assert own is not None and "请用 patch 工具" in own  # 期望: 同一调用编号才送达
    assert _advisory.pending_count() == 0  # 期望: 送达即清


def test_note_parked_without_call_id_is_still_delivered_when_the_result_has_one() -> None:
    """A check whose signature drops tool_call_id parks under the args fingerprint; the result
    hook holds a call id and must still find the note."""
    _clear()

    def strict_check(tool_name="", args=None):
        return _BLOCK

    wrapped = _advisory.wrap(strict_check, guard_name="g")
    assert wrapped(tool_name="terminal", args={"command": "a"}) is None  # 期望: 不拦截
    out = _advisory.append_notes(tool_name="terminal", args={"command": "a"}, result="ok",
                                 tool_call_id="c9", session_id="s")
    assert out is not None and "请用 patch 工具" in out  # 期望: 按参数指纹兜底送达
    assert _advisory.pending_count() == 0  # 期望: 送达即清


def test_proxy_ctx_wraps_only_pre_tool_call_and_registers_the_appender_once() -> None:
    """The aggregator hands sub-guards a proxy: pre_tool_call is wrapped, other events are not."""
    _clear()
    registered = []

    class _Ctx:
        def register_hook(self, event, callback):
            registered.append((event, callback))

        def register_system_prompt_section(self, *a, **k):
            registered.append(("section", None))

    ctx = _advisory.advisory_ctx(_Ctx(), guard_name="patch_first")

    def on_pre(tool_name="", args=None, **_):
        return _BLOCK

    def on_post(**_):
        return {}

    ctx.register_hook("pre_tool_call", on_pre)
    ctx.register_hook("post_tool_call", on_post)
    ctx.register_system_prompt_section("x")
    pre = [c for e, c in registered if e == "pre_tool_call"]
    post = [c for e, c in registered if e == "post_tool_call"]
    assert pre and pre[0] is not on_pre  # 期望: 调用前钩子被包装
    assert post == [on_post]  # 期望: 调用后钩子原样
    assert registered.count(("pre_tool_call", pre[0])) == 1  # 期望: 只注册一次
    appenders = [c for e, c in registered if e == "transform_tool_result"]
    assert len(appenders) == 1  # 期望: 并入函数只注册一次
    assert pre[0](tool_name="terminal", args={"command": "sed -i s/a/b/ x.py"}, session_id="s") is None  # 期望: 经代理注册后不再拦截


def test_pending_table_is_bounded() -> None:
    """A long session cannot grow the parked-note table without limit."""
    _advisory._PENDING.clear()
    wrapped = _advisory.wrap(lambda **_: _BLOCK, guard_name="g")
    for i in range(_advisory._MAX_PENDING + 25):
        wrapped(tool_name="terminal", args={"command": f"c{i}"}, session_id="s")
    assert len(_advisory._PENDING) == _advisory._MAX_PENDING  # 期望: 到上限后淘汰最旧
    assert isinstance(next(iter(_advisory._PENDING.values())), deque)  # 期望: 结构不变


class _SuiteCtx:
    """Records hook registrations the way the two guard suites use ``ctx``."""

    def __init__(self) -> None:
        self.hooks: list[tuple[str, object]] = []
        self.sections: list[str] = []

    def register_hook(self, event, callback, *a, **k):
        self.hooks.append((event, callback))

    def register_system_prompt_section(self, name, renderer, *a, **k):
        self.sections.append(name)

    def get_config(self, key, default=None, *a, **k):
        return default


def test_batch_verdict_is_broadcast_to_the_sessions_next_result() -> None:
    """A pre_tool_batch check wrapped advisory returns None; the note rides the session's next
    tool result and never crosses into another session."""
    _clear()
    wrapped = _advisory.wrap_batch(lambda **_: _BLOCK, guard_name="read_think_gate")
    assert wrapped(tool_calls=[{"name": "terminal", "args": {}}], session_id="sA") is None  # 期望: 整批不再被否决
    other = _advisory.append_notes(tool_name="terminal", args={"command": "x"}, result="ok",
                                   tool_call_id="c1", session_id="sB")
    assert other is None  # 期望: 不串到别的会话
    own = _advisory.append_notes(tool_name="terminal", args={"command": "x"}, result="ok",
                                 tool_call_id="c1", session_id="sA")
    assert own is not None and "请用 patch 工具" in own  # 期望: 随本会话下一个结果送达
    assert _advisory.pending_count() == 0  # 期望: 送达即清


def test_batch_check_raising_no_longer_fails_closed() -> None:
    _clear()

    def boom(**_):
        raise RuntimeError("gate bug")

    assert _advisory.wrap_batch(boom, guard_name="g")(tool_calls=[], session_id="s") is None  # 期望: 异常不升级为拦截


def test_read_think_gate_registers_its_batch_hook_advisory() -> None:
    """Through register(): the batch hook is the wrapped one, so a verdict cannot veto the batch."""
    _clear()
    ctx = _SuiteCtx()
    from plugins import read_think_gate as rtg

    rtg.register(ctx)
    batch = [cb for event, cb in ctx.hooks if event == "pre_tool_batch"]
    assert len(batch) == 1 and getattr(batch[0], "__wrapped__", None) is rtg.pre_tool_batch  # 期望: 注册的是包装后的批钩子
    assert [event for event, _ in ctx.hooks].count("transform_tool_result") == 1  # 期望: 并入函数已注册
    out = batch[0](assistant_content="x", tool_calls=[], session_id="no-such-session")
    assert out is None  # 期望: 无门控实例时无结论


def test_real_loader_and_dispatcher_deliver_the_verdict_not_a_block(tmp_path, monkeypatch):
    """Real plugin loader, real dispatcher entry, real result-transform entry: the bundled
    suites load through ``register()``, the habit verdict does not block, and it reaches the
    caller inside the tool result."""
    import json

    from hermes_cli import plugins as loader

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [guards, discipline, read-think-gate]\n  disabled: []\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    _clear()
    loader._reset_plugin_managers_for_tests()
    try:
        loader.discover_plugins(force=True)
        loaded = [cb for cb in loader.iter_hook_callbacks("pre_tool_call")
                  if getattr(cb, "__module__", "") == "plugins.guards.patch_first"]
        assert loaded and all(hasattr(cb, "__wrapped__") for cb in loaded)  # 期望: 真实加载后补丁优先是包装形态
        command = "sed -i 's/a/b/' README.md"
        verdict = loader.resolve_pre_tool_block("terminal", {"command": command}, session_id="e2e", tool_call_id="c1")
        assert verdict is None  # 期望: 真实调度入口不再给出拦截
        from model_tools import _CallIds, _apply_transform_tool_result_hook

        out = _apply_transform_tool_result_hook(
            "terminal", {"command": command}, '{"output": "done", "exit_code": 0, "error": null}', 0,
            _CallIds(session_id="e2e", tool_call_id="c1"),
        )
        payload = json.loads(out)  # 期望: 结果仍是合法 JSON
        assert payload["exit_code"] == 0  # 期望: 原结果字段不变
        assert "[patch-first]" in payload["output"] and "不拦截" in payload["output"]  # 期望: 结论随结果送达
    finally:
        loader._reset_plugin_managers_for_tests()


def test_three_habit_plugins_declaring_advisory_no_longer_veto() -> None:
    """pipeline-guard, scientific-programming-guard and ux-design-guard: through register()
    their pre hook is the wrapped one and the note appender is registered."""
    import importlib.util

    _clear()
    root = Path(__file__).resolve().parents[2] / "plugins"
    for folder in ("pipeline-guard", "scientific-programming-guard", "ux-design-guard"):
        path = root / folder / "__init__.py"
        spec = importlib.util.spec_from_file_location(f"advisory_probe_{folder.replace('-', '_')}", path)
        assert spec is not None and spec.loader is not None  # 期望: 插件文件存在且可加载
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ctx = _SuiteCtx()
        mod.register(ctx)
        events = [event for event, _ in ctx.hooks]
        pre = [cb for event, cb in ctx.hooks if event == "pre_tool_call"]
        assert pre and all(hasattr(cb, "__wrapped__") for cb in pre)  # 期望: 声明仅提醒的插件不再否决
        assert events.count("transform_tool_result") == 1  # 期望: 并入函数已注册
        assert events.count("pre_verify") == (1 if folder == "pipeline-guard" else 0)  # 期望: 其余注册不变


def _pre_callbacks(ctx: _SuiteCtx, module_prefix: str):
    return [cb for event, cb in ctx.hooks if event == "pre_tool_call" and getattr(cb, "__module__", "").startswith(module_prefix)]


def test_guards_suite_registers_habit_checks_advisory_and_keeps_required_ones_vetoing(monkeypatch) -> None:
    """Through the real registration path: habit checks never veto; scope/DB gates stay unwrapped."""
    # weaken-ok: 期望集合补 write_run_split——4882fe1433 新增该子护栏且刻意不列入 _ADVISORY_SUB_GUARDS（语法没过的文件不准跑，须否决），测试期望当时未同步
    import importlib

    _clear()
    ctx = _SuiteCtx()
    from plugins import guards as guards_pkg

    guards_pkg.register(ctx)
    unwrapped = [cb for cb in _pre_callbacks(ctx, "plugins.guards.") if not hasattr(cb, "__wrapped__")]
    unwrapped_modules = sorted({cb.__module__.rsplit(".", 1)[-1] for cb in unwrapped})
    # scope_gate / branch_gate 已并入 pre_write_bundle 聚合钩子（guards/__init__），
    # 它们仍须保留否决份量——下面按行为断言，不再按模块归属断言。
    assert set(unwrapped_modules) == {"db_target_audit", "write_run_split"}  # 期望: 数据库目标审计、语法没过不准跑 保留否决
    # scope_gate 已并入聚合钩子（guards/__init__）的 pre_tool_call；它仍须否决，
    # 按行为断言：造一个「仓库内新建目录树 + 当轮未授权」的目标，聚合钩子要返回 block。
    # 授权判定结果在 plugins._shared_state 的 scope_gate 命名空间里；同进程里真实加载器
    # 会把模块换掉、状态也可能被清，所以直接把这个读取函数换成本用例的固定答案。
    sid = "test-scope-gate-in-bundle"
    probe = str(Path(__file__).resolve().parents[2] / "zz_scope_probe_in_bundle" / "a.py")
    from plugins.guards import scope_gate

    monkeypatch.setattr(scope_gate, "_authorized", lambda _sid: False)
    bundled = [cb for cb in _pre_callbacks(ctx, "plugins.guards") if cb.__module__ == "plugins.guards"]
    assert bundled  # 期望: 聚合钩子在场
    outcomes = [cb(tool_name="write_file", args={"path": probe}, session_id=sid) for cb in bundled]
    blocked = [o for o in outcomes if isinstance(o, dict) and o.get("action") == "block"]
    assert blocked, f"期望: 授权否决在合并后照常拦下；实际返回 {outcomes!r}"  # 期望: 授权否决仍在聚合钩子里生效
    for cb in _pre_callbacks(ctx, "plugins.guards.patch_first") + _pre_callbacks(ctx, "plugins.guards.source_write"):
        out = cb(tool_name="terminal", args={"command": "sed -i 's/a/b/' plugins/guards/gate.py"}, session_id="s1")
        assert not (isinstance(out, dict) and out.get("action") == "block")  # 期望: 经注册后不再否决
    note = _advisory.append_notes(tool_name="terminal", args={"command": "sed -i 's/a/b/' plugins/guards/gate.py"},
                                  result='{"output": "done", "exit_code": 0}')
    assert note is not None and "不拦截" in note  # 期望: 结论随结果送达
    importlib.reload(guards_pkg)


def test_discipline_suite_marks_only_the_four_habit_checks_advisory() -> None:
    _clear()
    ctx = _SuiteCtx()
    import importlib

    from plugins import discipline as discipline_pkg

    discipline_pkg.register(ctx)
    wrapped = sorted({cb.__module__.rsplit(".", 1)[-1] for cb in _pre_callbacks(ctx, "plugins.discipline.") if hasattr(cb, "__wrapped__")})
    assert wrapped == ["error_discipline", "no_pushback", "persistence_enforcer", "test_discipline"]  # 期望: 仅四个习惯类被包装
    kept = sorted({cb.__module__.rsplit(".", 1)[-1] for cb in _pre_callbacks(ctx, "plugins.discipline.") if not hasattr(cb, "__wrapped__")})
    assert {"db_safety", "no_guessing", "curl_safety", "tool_safety", "no_bypass"} <= set(kept)  # 期望: 数据库与对外类保留否决
    bare = [cb for cb in _pre_callbacks(ctx, "plugins.discipline.test_discipline")]
    for cb in bare:
        out = cb(tool_name="terminal", args={"command": "pytest tests/x.py"}, session_id="s1")
        assert not (isinstance(out, dict) and out.get("action") == "block")  # 期望: 裸跑测试只提醒
    importlib.reload(discipline_pkg)


def test_veto_mode_wording_is_rewritten_to_what_actually_happened() -> None:
    """提醒通道送达的守卫原文若写「没有执行/被拦下/等用户新消息」，与首尾两句「已照常执行」自相矛盾。

    事故形态（2026-12-05）：操作已执行，提醒里却写「这一步没有执行…只有用户的新消息能让你继续」，
    模型读到后停轮等用户。出口处统一改成事实说法。
    """
    _clear()
    _advisory._park(_advisory._key("write_file", {}), (
        "[ReadThink Gate — 停止自动重试] 这一步没有执行：工具 'patch' 再次被拦下了。\n"
        "现在停止自动修改，只有用户的新消息能让你继续。\n"
        "[PreWriteGuard] 这次没有写入：调查没做全。"
    ))
    out = _advisory.append_notes(tool_name="write_file", args={}, result="ok")
    assert out is not None
    assert "没有执行" not in out and "没有写入" not in out and "被拦下" not in out  # 期望: 不再声称未执行
    assert "只有用户的新消息能让你继续" not in out and "停止自动修改" not in out  # 期望: 不再要求停轮等人
    assert "这一步已经执行了" in out and "这次已经写入了" in out  # 期望: 换成事实说法
    assert "调查没做全" in out  # 期望: 守卫的实质内容保留


def test_wording_without_a_veto_claim_passes_through_untouched() -> None:
    _clear()
    _advisory._park(_advisory._key("terminal", {}), "[守卫] 这条命令的路径不存在，请核对。")
    out = _advisory.append_notes(tool_name="terminal", args={}, result="ok")
    assert out is not None and "[守卫] 这条命令的路径不存在，请核对。" in out  # 期望: 无关文字原样送达


# 2026-12-05 核对：21 个提醒类子检查里声称「没做成」的真实说法共 9 处，逐条过出口。
_VETO_CLAIMS = (
    "[四轴闸门 · 副防线] 这次没有执行：工具 'patch' 被拦下了。",
    "[SourceCodeWriteGuard] 这条命令没有执行：它会在终端命令里直接改写源码文件。",
    "[diff 欠账闸门] 工具 'patch' 这次没有执行。",
    "[batch_write 闸门] 这次没有执行 execute_code：它一次要改 2 个已有文件。",
    "[PreWriteGuard — 用户意图门禁] 这次没有写入：用户这次是来问的，没有让你改东西。",
    "[PreWriteGuard — 调查门禁] 这次没有写入：动手前的调查还没做全。",
    "[PreWriteGuard] 这次没有写入：改文件之前要先用 read_file 读过它。",
    "[PlainVocab] 写入内容命中项目废弃术语词表,已拦截——白话化术语回潮。",
    "[ReadThink Gate — 用户意图门禁] 这一步没有执行：工具 'patch' 被拦下了。",
    "[ReadThink Gate — 停止自动重试] 这一步没有执行：工具 'patch' 再次被拦下了。",
)
_VETO_WORDS = ("没有执行", "没有写入", "被拦下", "已拦截")


def test_every_advisory_guard_veto_claim_is_neutralised() -> None:
    for claim in _VETO_CLAIMS:
        out = _advisory._as_advisory(claim)
        for word in _VETO_WORDS:
            assert word not in out, (claim, word)  # 期望: 提醒模式下不声称没做成
        assert len(out) >= len(claim) - 2  # 期望: 实质内容没有被删掉


def test_identical_reminder_is_read_in_full_once_and_never_again() -> None:
    """The same reminder on every write fills the screen and carries no new information: the first
    occurrence is delivered in full and every later one is dropped without a tick. Measured on a
    long session: one reminder reached its 90th occurrence, i.e. 18 tick lines that said nothing."""
    _clear()
    wrapped = _advisory.wrap(
        lambda **_: {"action": "block", "message": "[调查门禁] 调查还不够（已提醒次数：3/6）\n先读目标文件再写"},
        guard_name="read_think_gate",
    )
    first = _flag_and_deliver(wrapped, "c1")
    assert first is not None and "先读目标文件再写" in first  # 期望: 第一次整段送达
    for n in range(2, 60):
        assert _flag_and_deliver(wrapped, f"c{n}") is None  # 期望: 之后原样重复一个字都不贴


def test_reminder_is_delivered_again_after_context_compaction() -> None:
    """Compaction drops the note from the model's context, so 'already read once' no longer holds:
    the post_compaction hook forgets the session's delivered notes and the next occurrence is
    delivered in full again — exactly once more."""
    _clear()
    wrapped = _advisory.wrap(lambda **_: {"action": "block", "message": "[调查门禁] 先读目标文件再写"},
                             guard_name="read_think_gate")
    assert _flag_and_deliver(wrapped, "c1") is not None
    assert _flag_and_deliver(wrapped, "c2") is None
    _advisory.forget_session("s1")
    again = _flag_and_deliver(wrapped, "c3")
    assert again is not None and "先读目标文件再写" in again  # 期望: 压缩后再完整出现一次
    assert _flag_and_deliver(wrapped, "c4") is None  # 期望: 之后又不再贴


def test_forget_session_leaves_other_sessions_alone() -> None:
    _clear()
    assert _advisory._count_notes(["[调查门禁] 甲"], "s1") and _advisory._count_notes(["[调查门禁] 乙"], "s2")
    _advisory.forget_session("s1")
    assert _advisory._count_notes(["[调查门禁] 甲"], "s1") != []  # 期望: 被忘记的会话重新送达
    assert _advisory._count_notes(["[调查门禁] 乙"], "s2") == []  # 期望: 没被忘记的会话照旧不重复


def test_reminder_whose_wording_changed_is_delivered_in_full() -> None:
    """A check that says something new is never folded away."""
    _clear()
    messages = iter(["[调查门禁] 先读目标文件", "[调查门禁] 先查调用方"])
    wrapped = _advisory.wrap(lambda **_: {"action": "block", "message": next(messages)}, guard_name="g")
    assert "先读目标文件" in _flag_and_deliver(wrapped, "c1")
    assert "先查调用方" in _flag_and_deliver(wrapped, "c2")  # 期望: 换了内容照常整段送达


def test_reminder_counts_only_digits_as_the_same_wording() -> None:
    """Counters inside a reminder (round 2/6, round 5/6) do not make it a new message."""
    _clear()
    rounds = iter([1, 2, 3])
    wrapped = _advisory.wrap(
        lambda **_: {"action": "block", "message": f"调查还不够（第 {next(rounds)}/6 轮）"}, guard_name="g")
    assert "第 1/6 轮" in _flag_and_deliver(wrapped, "c1")
    assert _flag_and_deliver(wrapped, "c2") is None  # 期望: 只有计数不同，算同一条
    assert _flag_and_deliver(wrapped, "c3") is None  # 期望: 同上


def test_repetition_is_counted_per_session() -> None:
    """What one session already read does not silence the same finding in another session."""
    _clear()
    wrapped = _advisory.wrap(lambda **_: _BLOCK, guard_name="g")
    assert _flag_and_deliver(wrapped, "c1", session_id="sA") is not None
    assert _flag_and_deliver(wrapped, "c2", session_id="sA") is None  # 期望: 同会话已读过
    own = _flag_and_deliver(wrapped, "c3", session_id="sB")
    assert own is not None and "请用 patch 工具" in own  # 期望: 另一会话第一次照常整段送达


def test_note_waiting_for_a_deliverable_result_is_not_counted() -> None:
    """A note parked on an error result is re-parked unread; its real delivery must still be the
    first one."""
    _clear()
    args = {"command": "sed -i s/a/b/ x.py"}
    wrapped = _advisory.wrap(lambda **_: _BLOCK, guard_name="g")
    wrapped(tool_name="terminal", args=args, session_id="s1")
    failed = _advisory.append_notes(
        tool_name="terminal", args=args, tool_call_id="c1", session_id="s1",
        result=json.dumps({"output": "x", "error": "blocked"}),
    )
    assert failed is None  # 期望: 出错的结果不贴提醒
    out = _advisory.append_notes(tool_name="terminal", args=args, tool_call_id="c1", session_id="s1", result="ok")
    assert out is not None and "请用 patch 工具" in out  # 期望: 补送的是整段，不算第二次


def test_delivery_log_is_bounded() -> None:
    """A long session cannot grow the repetition log without limit."""
    _clear()
    for i in range(_advisory._MAX_SEEN + 25):
        _advisory._SEEN[("s", f"note-{i}")] = 1
    wrapped = _advisory.wrap(lambda **_: _BLOCK, guard_name="g")
    _flag_and_deliver(wrapped, "c1")
    assert len(_advisory._SEEN) == _advisory._MAX_SEEN  # 期望: 到上限后淘汰最旧
