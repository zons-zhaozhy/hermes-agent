# dupcheck-ok: 写入后语法判定复用写工具自带的 lint 结论，本模块不另起检查器；查重见 docs/guard-system-architecture.md 守卫清单，无同功能模块
"""guards.write_run_split — 改完先检查，检查通过才准跑。

同一批工具调用并行执行，只保证起跑顺序。「写文件」和「跑测试/跑程序」同批发出时，
运行命令在写入结果（含语法检查结论）出来之前就已起跑：带语法错误的文件照样被拿去跑，
白挂一轮。本模块把「检查通过才准跑」落成机器判定：

  pre_tool_batch   整文件写入(.py)在整批执行前直接解析新内容；解析失败即标记本批。
                   同时登记本批待落盘的代码写入数。
  post_tool_call   写入结果里 lint 结论为 error → 该文件进「未通过检查」表；
                   干净写入 → 移出。
  pre_tool_call    运行类命令(测试/编译/跑脚本)：命令点名的文件未通过检查、或本批
                   有未通过检查的写入 → block，带上语法错误原文。

放行边界（宁纵勿枉）：
  - 后台长跑命令、定时(cron)会话不拦
  - 只读调用（--version / -h / --collect-only）不算运行
  - 批内写入结果在等待上限内没到 → 放行（退回本模块介入前的行为）

Contract:
  Preconditions: 插件系统提供 pre_tool_batch / pre_tool_call / post_tool_call 钩子。
  Postconditions: 永不在 batch 层拦（会连坐同批读工具）；pre 层命中返回
    {"action":"block",...}，其余一律 None。
  Invariants: 「未通过检查」表只在写入工具给出 lint error 时增长，干净写入必须移除；
    任何解析异常放行并记日志。
"""

from __future__ import annotations

import ast
import json
import logging
import os
import time
from typing import Any, Optional

from plugins._shared_state import get_session_state
from plugins.guards.tool_classification import FILE_WRITE_TOOLS as _WRITE_TOOLS

logger = logging.getLogger(__name__)

_STATE_PREFIX = "write_run_split"
_BATCH_WAIT_SECONDS = 1.5
_MESSAGE_LINT_LINES = 3

# 语法预检只做 Python：整文件内容在手即可解析；其他语言的结论取写工具自带的 lint。
_PYTHON_EXT = ".py"
# 命令里按文件名匹配「未通过检查」表时认的代码后缀。
_CODE_EXTS = (".py", ".java", ".vue", ".ts", ".js", ".tsx", ".jsx", ".sh", ".sql", ".go", ".rs")

_SHELL_SEPARATORS = ("&&", "||", ";", "|", "\n")
_SKIP_PREFIX_WORDS = ("env", "time", "nohup", "exec")
_READ_ONLY_FLAGS = ("--version", "-V", "-h", "--help", "--collect-only", "--co")
_DIRECT_RUNNERS = frozenset({
    "pytest", "py.test", "mvn", "mvnw", "gradle", "gradlew", "jest", "vitest", "tsc", "vue-tsc",
    "eslint", "ruff", "mypy", "pyflakes", "javac", "run_tests.sh", "just",
})
_SUBCOMMAND_RUNNERS = {
    "npm": frozenset({"run", "test", "build", "lint", "typecheck", "tsc", "check", "start"}),
    "pnpm": frozenset({"run", "test", "build", "lint", "typecheck", "tsc", "check", "start"}),
    "yarn": frozenset({"run", "test", "build", "lint", "typecheck", "tsc", "check", "start"}),
    "go": frozenset({"test", "build", "vet"}),
    "cargo": frozenset({"test", "build", "check"}),
}


def _state(session_id: Any) -> dict[str, Any]:
    """Contract: 返回本模块命名空间的会话状态 dict。"""
    return get_session_state(str(session_id or ""), namespace=_STATE_PREFIX)


def _is_cron(session_id: Any) -> bool:
    return str(session_id or "").startswith("cron_")


def _is_code_path(path: str) -> bool:
    return str(path or "").endswith(_CODE_EXTS)


def _strip_substitutions(text: str) -> str:
    """Contract: 输入里的 $(...) 命令替换组全部移除，其余字符原样保留。

    替换体内的词不是本条命令的可执行文件，不能拿来判运行命令。
    """
    out: list[str] = []
    depth = 0
    i = 0
    while i < len(text):
        if text.startswith("$(", i):
            depth += 1
            i += 2
            continue
        ch = text[i]
        if depth and ch == ")":
            depth -= 1
        elif not depth:
            out.append(ch)
        i += 1
    return "".join(out)


def _executable(tokens: list[str]) -> tuple[str, list[str]]:
    """Contract: 返回 (可执行文件名, 其后参数)；整段只有赋值/cd/export/unset 时返回 ("", [])。

    一段命令里跳过环境变量赋值、cd、export/unset。
    """
    i = 0
    while i < len(tokens):
        tok = tokens[i].strip("\"'")
        i += 1
        if not tok or tok in _SKIP_PREFIX_WORDS:
            continue
        head = tok.split("=", 1)[0]
        if "=" in tok and head.isidentifier():
            continue
        if tok == "export":
            while i < len(tokens) and "=" in tokens[i]:
                i += 1
            continue
        if tok == "unset":
            while i < len(tokens) and not tokens[i].startswith("-"):
                i += 1
            continue
        if tok == "cd":
            i += 1
            continue
        return os.path.basename(tok), tokens[i:]
    return "", []


def is_run_command(command: str) -> bool:
    """Contract: 任一段命令的可执行文件是测试/编译/跑脚本类 → True；只读调用 → False。"""
    text = _strip_substitutions(str(command or ""))
    for sep in _SHELL_SEPARATORS:
        text = text.replace(sep, "\x00")
    for segment in text.split("\x00"):
        tokens = segment.split()
        if not tokens:
            continue
        exe, rest = _executable(tokens)
        if not exe or any(tok in _READ_ONLY_FLAGS for tok in tokens):
            continue
        if exe in _DIRECT_RUNNERS or exe.startswith("python") or exe in ("node", "nodejs"):
            return True
        allowed = _SUBCOMMAND_RUNNERS.get(exe)
        if allowed and rest and rest[0] in allowed:
            return True
    return False


def _syntax_error(source: str) -> str:
    """Contract: 整文件 Python 源码可解析 → 空串；不可解析 → 「错误类型: 原因 (行, 列)」。"""
    try:
        ast.parse(source.encode("utf-8", "surrogateescape"))
    except SyntaxError as e:
        msg = f"SyntaxError: {e.msg} (line {e.lineno}, column {e.offset})"
    except ValueError as e:
        msg = f"ValueError: {e}"
    else:
        return ""
    logger.warning("write_run_split: syntax precheck failed: %s", msg)
    return msg


def _normalize(path: str, cwd: str) -> str:
    return os.path.abspath(os.path.join(cwd or "", os.path.expanduser(path)))


def _names_broken_file(command: str, broken: dict[str, str], cwd: str) -> Optional[str]:
    """Contract: 命令里点名的代码文件在「未通过检查」表里 → 返回表里的那个路径；没有 → None。

    路径绝对相等、或一方是另一方的路径后缀，即算点名。
    """
    for raw in command.replace("\"", " ").replace("'", " ").split():
        if not raw.endswith(_CODE_EXTS):
            continue
        for bad in broken:
            if raw == bad or raw.endswith("/" + bad) or bad.endswith("/" + raw):
                return bad
        full = _normalize(raw, cwd)
        if full in broken:
            return full
    return None


def _wait_for_batch_writes(state: dict[str, Any]) -> None:
    """Contract: 最多等 _BATCH_WAIT_SECONDS；同批写入计数归零或超时即返回，不抛异常。

    同批写入还没出结果时稍等，让检查结论先于运行命令到手；超时即放行。
    """
    deadline = time.monotonic() + _BATCH_WAIT_SECONDS
    while state.get("pending", 0) > 0 and time.monotonic() < deadline:
        time.sleep(0.05)


def _block(files: list[str]) -> dict[str, Any]:
    """Contract: 返回 {"action": "block", "message": ...}，message 含至多 _MESSAGE_LINT_LINES 条错误原文。"""
    detail = "\n".join(files[:_MESSAGE_LINT_LINES])
    return {
        "action": "block",
        "message": (
            "[改完先检查] 这条运行/测试命令这次没有执行：刚写入的文件有语法错误，还没改好，"
            "现在运行只会失败。\n"
            f"{detail}\n"
            "先把它改到语法检查通过，再运行。"
        ),
    }


def on_pre_tool_batch(**kwargs: Any) -> None:
    """Contract: 只登记会话状态（待落盘写入数、本批写坏的文件），恒返回 None，永不拦。

    pre_tool_batch：整文件写入先做语法预检，并登记本批待落盘的代码写入。
    """
    state = _state(kwargs.get("session_id"))
    state["pending"] = 0
    state["batch_broken"] = {}
    calls = kwargs.get("tool_calls") or []
    for call in calls:
        if not isinstance(call, dict):
            continue
        name = str(call.get("name") or "")
        raw_args = call.get("args")
        args = raw_args if isinstance(raw_args, dict) else {}
        path = str(args.get("path") or "")
        if name not in _WRITE_TOOLS or not _is_code_path(path):
            continue
        state["pending"] += 1
        if name == "write_file" and path.endswith(_PYTHON_EXT):
            err = _syntax_error(str(args.get("content") or ""))
            if err:
                state["batch_broken"][_normalize(path, "")] = err
    if state["batch_broken"]:
        logger.info("write_run_split: syntax error in batch write_file: %s", state["batch_broken"])


def on_post_tool_call(**kwargs: Any) -> dict[str, Any]:
    """Contract: 恒返回空 dict（post 层不拦），只维护「未通过检查」表。

    post_tool_call：按写入工具的 lint 结论维护「未通过检查」表。
    """
    state = _state(kwargs.get("session_id"))
    from_batch = state.get("pending", 0) > 0
    if from_batch:
        state["pending"] -= 1
    if str(kwargs.get("tool_name") or "") not in _WRITE_TOOLS:
        return {}
    raw_args = kwargs.get("args")
    args = raw_args if isinstance(raw_args, dict) else {}
    path = str(args.get("path") or "")
    if not _is_code_path(path):
        return {}
    result = kwargs.get("result")
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except (json.JSONDecodeError, TypeError) as e:
            logger.warning("write_run_split: tool result is not JSON (%s); treat as no lint verdict", e)
            result = None
    if not isinstance(result, dict) or result.get("success") is False:
        return {}
    parsed: dict[str, Any] = result
    raw_lint = parsed.get("lint")
    lint = raw_lint if isinstance(raw_lint, dict) else {}
    broken = state.setdefault("broken", {})
    full = _normalize(path, "")
    if lint.get("status") == "error":
        broken[full] = str(lint.get("output") or "语法检查未通过").strip()
        if from_batch:
            state.setdefault("batch_broken", {})[full] = broken[full]
    else:
        broken.pop(full, None)
        state.get("batch_broken", {}).pop(full, None)
    return {}


def on_pre_tool_call(**kwargs: Any) -> Optional[dict[str, Any]]:
    """Contract: 运行类命令命中「未通过检查」的文件 → {"action": "block", ...}；其余一律 None。

    pre_tool_call：执法层。
    """
    if str(kwargs.get("tool_name") or "") != "terminal":
        return None
    session_id = kwargs.get("session_id")
    if _is_cron(session_id):
        return None
    raw_args = kwargs.get("args")
    args = raw_args if isinstance(raw_args, dict) else {}
    if args.get("background"):
        return None
    command = str(args.get("command") or "")
    if not is_run_command(command):
        return None
    state = _state(session_id)
    _wait_for_batch_writes(state)
    named = _names_broken_file(command, state.get("broken", {}), str(kwargs.get("cwd") or ""))
    if named:
        return _block([f"{named}: {state['broken'][named]}"])
    in_batch = [f"{p}: {msg}" for p, msg in state.get("batch_broken", {}).items()]
    if in_batch:
        return _block(in_batch)
    return None


def register(ctx: Any) -> None:
    """注册三个钩子。"""
    ctx.register_hook("pre_tool_batch", on_pre_tool_batch)
    ctx.register_hook("post_tool_call", on_post_tool_call)
    ctx.register_hook("pre_tool_call", on_pre_tool_call)
