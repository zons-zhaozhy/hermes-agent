"""skill_diff_echo 的挂载面——技能快照只许挂在 fail-open 的 ``on_tool_start`` 观察钩子上。

挂过 ``pre_tool_call``：按名查技能要扫技能目录（实测空闲 0.3–0.9s，机器忙时超过 5s 预算），
一次超时即拒绝执行，随后 60s 内所有工具的调用前检查都被连坐跳过。差异回显是附加信息，
不得有能力让工具跑不了。
"""

import sys
from pathlib import Path

from hermes_cli.plugins_manifest import parse_manifest_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _manifest_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "plugins" / "skill_diff_echo"


def _manifest():
    manifest = parse_manifest_file(_manifest_dir() / "plugin.yaml", _manifest_dir(), "bundled", "")
    assert manifest is not None
    return manifest


def test_snapshot_rides_on_tool_start_not_the_fail_closed_gate() -> None:
    hooks = set(_manifest().provides_hooks)
    assert "on_tool_start" in hooks  # 期望: 快照挂在授权后、执行前的观察钩子
    assert "pre_tool_call" not in hooks  # 期望: 不占拒绝类钩子，慢也不会让工具跑不了


def test_plugin_is_not_a_guard() -> None:
    assert "guard" not in _manifest().tags  # 期望: 不执行闸门，不进守卫分类，免哨兵误报缺席
    assert "gate_" not in (_manifest_dir() / "plugin.yaml").read_text(encoding="utf-8")


def test_register_binds_the_snapshot_to_on_tool_start() -> None:
    import plugins.skill_diff_echo as plugin

    bound: dict[str, object] = {}

    class _Ctx:
        def register_hook(self, hook: str, callback) -> None:
            bound[hook] = callback

    plugin.register(_Ctx())
    assert bound["on_tool_start"] is plugin.on_tool_start  # 期望: 注册的就是快照函数本体
    assert "pre_tool_call" not in bound
    assert set(bound) == {"on_tool_start", "transform_tool_result"}


def test_real_tool_start_emitter_payload_drives_the_snapshot(tmp_path, monkeypatch) -> None:
    import agent.inline_tool_executors as executors
    from hermes_cli import lifecycle
    import plugins.skill_diff_echo as plugin
    from types import SimpleNamespace
    from unittest import mock

    skill = tmp_path / "my-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("alpha\n", encoding="utf-8")
    captured: dict[str, dict] = {}
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: name == "on_tool_start")
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda name, **payload: captured.update({name: payload}))
    args = {"action": "patch", "name": "my-skill", "old_string": "alpha", "new_string": "ALPHA"}

    executors.emit_on_tool_start(  # 真实发射端：授权后、执行前
        SimpleNamespace(session_id="s1"), function_name="skill_manage", function_args=args,
        effective_task_id="", tool_call_id="c1",
    )
    assert captured, "期望: 发射端确实派发了 on_tool_start"
    with mock.patch("tools.skill_manager_tool._find_skill", return_value={"path": skill}):
        plugin.on_tool_start(**captured["on_tool_start"])
    key = (0, str(skill / "SKILL.md"))
    assert plugin._snapshots.pop(key, None) == "alpha\n"  # 期望: 真实载荷下快照内容正确
