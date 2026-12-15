"""guards.test_probe — 写测试文件前，导入的仓库内模块须在本会话真跑过。

Motivation: 近 14 天会话记录里，测试第一遍跑错的可见样例集中在三类——引用了源码里
不存在的函数或模块、用错解释器或运行方式、预期值靠脑算。三者的共同点是动笔前没在
真代码上跑过。本护栏只管能机器核对的那一类：测试文件里 ``import``/``from`` 到的
仓库内模块（相对被测项目根或其 src/ 能找到对应包或文件），必须在本会话有一条
「跑成功、提到该模块、且形态是运行（import/python/pytest/run_tests）」的命令。
grep、cat、read_file 这类只看不算。

Detection (ALL must hold):
  1. write_file / patch / execute_code 的写入目标是测试文件（test_*.py / *_test.py）
  2. 新内容解析出的导入里有仓库内模块
  3. 该模块在本会话没有成功运行过的探测命令
  4. 新内容里没有行内豁免 ``# probe-ok: <理由>``

提醒信息同时写明另两类（预期值取探测输出、运行命令按项目登记）——那两类机器核对
不了，只能在动笔那一刻提醒。

Contract:
  Preconditions: plugin system fires pre_tool_call with tool_name/args，post_tool_call
    额外带 result。
  Postconditions: on_pre_tool_call 返回 {}（放行）或 {"action": "block", "message": str}，
    由套件的提醒代理并入工具结果；不抛异常。on_post_tool_call 记录跑成功的命令文本，
    每会话只留最近 _MAX_RECORDS 条。
"""

from __future__ import annotations

import ast
import json
import logging
import os
from typing import Any, Optional

from plugins._shared_state import get_session_state
from plugins.guards.pre_write import _write_targets_of
from plugins.guards.tool_classification import STANDARD_WRITE_TOOLS
from plugins.read_think_gate_terminal import _target_is_scratch

logger = logging.getLogger(__name__)

_NAMESPACE = "test_probe_guard"
_WAIVER_MARK = "# probe-ok"
_MAX_RECORDS = 40
_ROOT_MARKERS = ("pyproject.toml", "setup.py", "setup.cfg", ".git")
_RUN_HINTS = ("import ", "python", "pytest", "run_tests")


def is_test_path(path: str) -> bool:
    name = os.path.basename(str(path))
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def repo_root(target: str) -> Optional[str]:
    """被测项目根：从目标文件所在目录向上找第一个带项目标记的目录；找不到返回 None。

    Contract:
      Preconditions: target 为文件路径字符串。
      Postconditions: 返回值是 target 的某个祖先目录且含 _ROOT_MARKERS 之一，或为 None。
    """
    current = os.path.dirname(os.path.abspath(target))
    while True:
        if any(os.path.exists(os.path.join(current, marker)) for marker in _ROOT_MARKERS):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


def imported_repo_modules(source: str, root: str) -> list[str]:
    """新内容里导入的、在项目根或其 src/ 下确有对应包或文件的模块（点分全名）。

    Contract:
      Preconditions: root 为项目根目录；source 为待写入的 Python 源码。
      Postconditions: 返回值去重且按名字排序，每一项在 root 或 root/src 下有同名 .py 或包目录；
        source 语法错时返回空表。
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:  # loud-ok: 语法错的内容写不进可用测试，随后的测试运行必然报错
        logger.warning("guards.test_probe: test source unparsable", exc_info=True)
        return []
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
    found = []
    for name in sorted(names):
        rel = name.replace(".", os.sep)
        for base in (root, os.path.join(root, "src")):
            candidate = os.path.join(base, rel)
            if os.path.isfile(candidate + ".py") or os.path.isfile(os.path.join(candidate, "__init__.py")):
                found.append(name)
                break
    return found


def _is_probe(command: str, module: str) -> bool:
    """命令是否算对该模块的探测。

    Contract:
      Preconditions: command、module 为字符串。
      Postconditions: 命令（不分大小写）提到模块的点分或斜杠写法，且含 _RUN_HINTS 之一才返回 True。
    """
    lowered = command.lower()
    mentions = module.lower() in lowered or module.lower().replace(".", "/") in lowered
    return mentions and any(hint in lowered for hint in _RUN_HINTS)


def _succeeded(result: Any) -> bool:
    """工具执行结果是否算跑成功。

    Contract:
      Preconditions: result 为钩子拿到的工具结果（JSON 字符串或字典）。
      Postconditions: 带非空 error、退出码非 0、status 非 success、或无法解析时返回 False；
        退出码为 0 且无 error，或 status 为 success 时返回 True。
    """
    data: Any = result
    if isinstance(result, str):
        try:
            data = json.loads(result)
        except ValueError:  # loud-ok: 解析不了的结果不算探测证据，按未探测处理并留痕
            logger.warning("guards.test_probe: tool result unparsable", exc_info=True)
            return False
    if not isinstance(data, dict):
        return False
    if data.get("error"):
        return False
    if "exit_code" in data:
        return data.get("exit_code") == 0
    return data.get("status") == "success"


def _probed_commands(sid: str) -> list[str]:
    return get_session_state(sid, _NAMESPACE).setdefault("probed_commands", [])


def _new_content(tool_name: str, args: dict) -> str:
    """这次写入带来的新内容。

    Contract:
      Preconditions: tool_name 属于写工具；args 为该调用的参数。
      Postconditions: write_file 取 content，patch 取 content 或 new_string，其余取 code；取不到返回空串。
    """
    for key in (("content", "new_string") if tool_name == "patch" else ("content",) if tool_name == "write_file" else ("code",)):
        value = args.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _run_hint(root: Optional[str]) -> str:
    """按项目登记给出测试运行命令提示。

    Contract:
      Preconditions: root 为项目根或 None。
      Postconditions: root 下有 scripts/run_tests.sh 时返回点名该脚本的提示，否则返回空串。
    """
    if root and os.path.isfile(os.path.join(root, "scripts", "run_tests.sh")):
        return "（本项目的测试运行命令是 scripts/run_tests.sh <测试文件>）"
    return ""


def on_post_tool_call(**kwargs) -> None:
    """记录本会话跑成功的 terminal / execute_code 命令文本，作为探测证据。

    Contract:
      Preconditions: kwargs 含 tool_name；terminal / execute_code 调用带 args 与 result。
      Postconditions: 仅当有会话标识、结果算成功、命令文本非空时追加一条；每会话只留最近 _MAX_RECORDS 条。
    """
    if kwargs.get("tool_name") not in ("terminal", "execute_code"):
        return
    sid = str(kwargs.get("session_id", "") or kwargs.get("task_id", "") or "")
    if not sid or not _succeeded(kwargs.get("result")):
        return
    args = kwargs.get("args") or {}
    text = str(args.get("command") or args.get("code") or "")
    if not text:
        return
    commands = _probed_commands(sid)
    commands.append(text)
    del commands[:-_MAX_RECORDS]


def on_pre_tool_call(**kwargs) -> dict[str, Any]:
    """pre_tool_call hook: 写测试文件时核对仓库内导入是否探测过。"""
    try:
        tool_name = kwargs.get("tool_name", "") or ""
        if tool_name not in STANDARD_WRITE_TOOLS:
            return {}
        sid = str(kwargs.get("session_id", "") or kwargs.get("task_id", "") or "")
        args = kwargs.get("args") or {}
        targets = [t for t in _write_targets_of(tool_name, args) if is_test_path(t) and not _target_is_scratch(t)]
        if not sid or not targets:
            return {}
        content = _new_content(tool_name, args)
        if not content or _WAIVER_MARK in content:
            return {}
        roots = {root for root in (repo_root(t) for t in targets) if root}
        modules: list[str] = []
        for root in sorted(roots):
            modules.extend(imported_repo_modules(content, root))
        commands = _probed_commands(sid)
        missing = [m for m in modules if not any(_is_probe(cmd, m) for cmd in commands)]
        if not missing:
            return {}
        return {
            "action": "block",
            "message": (
                f"[TEST-PROBE] 这份测试导入了仓库里的模块 {missing}，但本会话还没有真跑过它们。"
                "测试第一遍写错最常见三类：引用了不存在的函数或模块、预期值靠脑算、用错解释器或运行方式。\n"
                "  动笔前先用该项目的解释器跑一条探测命令，把真实输出拿到手，"
                f'例如 python -c "from 模块 import 函数; print(函数(样例输入))"；'
                f"断言里的预期值直接取这条输出，不要心算{('；' + _run_hint(next(iter(roots)))) if roots else ''}。\n"
                "  纯文本检查、没有可探测模块的测试，在文件里写 `# probe-ok: <理由>`。"
            ),
        }
    except Exception:  # noqa: D5 — 守卫自身故障不得拖垮工具调用
        logger.warning("guards.test_probe: check failed", exc_info=True)
        return {}


def register(ctx) -> None:
    ctx.register_hook("pre_tool_call", on_pre_tool_call)
    ctx.register_hook("post_tool_call", on_post_tool_call)
    logger.info("guards.test_probe registered")
