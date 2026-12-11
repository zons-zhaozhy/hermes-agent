"""skill_diff_echo 的挂载面——它只改写技能管理工具的结果，不占任何工具调用前后的钩子。

按名查技能要扫技能目录（732 个技能、2.3 万个条目，空闲机器实测 0.2–0.4s），这是工具
自己执行时本来就做的一遍；插件再做一遍纯属重复，挂在拒绝类钩子上时一次超时还会让工具
跑不了并连坐其它工具。原文由工具写之前读到的那份提供，插件只取用。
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


def test_plugin_only_transforms_tool_results() -> None:
    hooks = set(_manifest().provides_hooks)
    assert hooks == {"transform_tool_result"}  # 期望: 只改写结果, 不占调用前后任何钩子


def test_plugin_is_not_a_guard() -> None:
    assert "guard" not in _manifest().tags  # 期望: 不执行闸门，不进守卫分类，免哨兵误报缺席
    assert "gate_" not in (_manifest_dir() / "plugin.yaml").read_text(encoding="utf-8")


def test_register_binds_only_the_result_transform() -> None:
    import plugins.skill_diff_echo as plugin

    bound: dict[str, object] = {}

    class _Ctx:
        def register_hook(self, hook: str, callback) -> None:
            bound[hook] = callback

    plugin.register(_Ctx())
    assert bound == {"transform_tool_result": plugin.transform_tool_result}  # 期望: 只注册结果改写
