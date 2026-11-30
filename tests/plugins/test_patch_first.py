"""patch-first 直接行为契约：sed 分类委托唯一事实源。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from plugins import guards
from plugins.guards import patch_first


def test_terminal_read_sed_passes_and_write_sed_blocks() -> None:
    assert patch_first._is_sed_write(
        "terminal", {"command": "sed -n '10,20p' src.py"}
    ) is False
    assert patch_first._is_sed_write(
        "terminal", {"command": "sed -n '/pattern/p' src.py"}
    ) is False

    for command in (
        "sed -i 's/a/b/' src.py",
        "sed -n '1p' src.py; sed -i 's/a/b/' src.py; printf ' -p'",
        "sed 's/a/b/w copy.txt' src.py",
        "sed 's/a/b/' src.py > out.txt",
    ):
        assert patch_first._is_sed_write("terminal", {"command": command}) is True
    # 带文件操作数但只打印到屏幕的替换不写任何文件
    assert patch_first._is_sed_write("terminal", {"command": "sed 's/a/b/' src.py"}) is False


def test_execute_code_embedded_sed_write_is_blocked() -> None:
    code = "subprocess.run(['sed', '-i', 's/a/b/', 'src.py'], check=True)"
    assert patch_first._is_sed_write("execute_code", {"code": code}) is True


def test_execute_code_write_open_blocks_and_read_open_passes() -> None:
    assert patch_first._is_sed_write(
        "execute_code", {"code": "open('out.txt', 'w')"}
    ) is True
    assert patch_first._is_sed_write(
        "execute_code", {"code": "with open('in.txt') as f: print(f.read())"}
    ) is False


def test_pre_tool_callback_blocks_only_detected_write() -> None:
    assert patch_first._on_pre_tool_call(
        tool_name="terminal", args={"command": "sed -n '1,2p' README.md"}
    ) is None
    blocked = patch_first._on_pre_tool_call(
        tool_name="terminal", args={"command": "sed -i 's/a/b/' README.md"}
    )
    assert blocked is not None
    assert blocked["action"] == "block"
    assert "[patch-first]" in blocked["message"]


def test_non_string_and_malformed_input_do_not_raise() -> None:
    assert patch_first._is_sed_write("terminal", {"command": None}) is False
    assert patch_first._is_sed_write("execute_code", {"code": "sed -n '1p"}) in {
        True,
        False,
    }
    assert patch_first._is_sed_write("unknown", {"command": "sed -i 's/a/b/' x"}) is False


class _OwnerCtx:
    def __init__(self) -> None:
        self.hooks: dict[str, list] = {}

    def register_hook(self, name: str, callback) -> None:
        self.hooks.setdefault(name, []).append(callback)

    def register_system_prompt_section(self, section_id: str, renderer) -> None:
        return None


def test_guards_owner_registers_patch_first_advisory() -> None:
    """Through the suite's real registration path, patch-first no longer vetoes the call: its
    verdict is parked and reaches the caller inside that call's tool result."""
    from plugins import _advisory

    _advisory._PENDING.clear()
    ctx = _OwnerCtx()
    guards.register(ctx)

    command = "sed -i 's/a/b/' README.md"
    results = [
        callback(tool_name="terminal", args={"command": command})
        for callback in ctx.hooks["pre_tool_call"]
    ]

    assert not any(
        isinstance(result, dict) and result.get("action") == "block" and "[patch-first]" in str(result.get("message"))
        for result in results
    )  # 期望: 经注册后不再否决
    delivered = _advisory.append_notes(
        tool_name="terminal", args={"command": command}, result='{"output": "done", "exit_code": 0}'
    )
    assert delivered is not None and "[patch-first]" in delivered  # 期望: 结论随结果送达
    assert "未拦截" in delivered  # 期望: 标明这不是拦截
