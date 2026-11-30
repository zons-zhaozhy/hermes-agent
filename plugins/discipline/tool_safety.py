"""tool-safety plugin — guard against tool misuse patterns.

Detects and blocks:
1. execute_code with batch str.replace across multiple files (silent failure risk)
2. read_file retry loops (same file 3+ times returning empty/error)
3. patch falsification (same file patched 3+ times without verification)
4. execute_code file writes without verification step

ACTIVATION: ON by default. Set TOOL_SAFETY_DISABLE=1 to turn off.
"""

from __future__ import annotations

import json
import logging
import os
import re  # noqa: R1 — dangerous command detection requires regex
import tempfile
from typing import Any, Optional

from plugins._shared_state import get_session_state
from plugins.guards.source_write import _split_compound, comment_waiver
from plugins.guards.terminal_semantics import SCRATCH_PATH_PREFIXES, path_is_scratch

logger = logging.getLogger(__name__)

# ── Session-keyed state helpers ────────────────────────────────────────

_NAMESPACE = "tool_safety"


def _get_read_attempts(sid: str) -> dict[str, int]:
    """Track read_file attempts per path."""
    return get_session_state(sid, _NAMESPACE).setdefault("read_attempts", {})


def _get_patch_attempts(sid: str) -> dict[str, int]:
    """Track patch attempts per path."""
    return get_session_state(sid, _NAMESPACE).setdefault("patch_attempts", {})


def _get_patch_verified(sid: str) -> set[str]:
    """Track paths that have been verified after patch."""
    return get_session_state(sid, _NAMESPACE).setdefault("patch_verified", set())


def _get_recent_tool_calls(sid: str) -> list[dict[str, Any]]:
    """Recent tool calls in this session."""
    return get_session_state(sid, _NAMESPACE).setdefault("recent_calls", [])


# ── Configuration ────────────────────────────────────────────────────

_MAX_READ_RETRIES = 3
_MAX_PATCH_ATTEMPTS = 3

# Directories a package manager, build tool or interpreter recreates on demand:
# deleting one loses nothing, wherever it sits.
_REPRODUCIBLE_DIRS = frozenset({
    "node_modules", "target", "build", "dist", ".venv", "venv", "__pycache__",
    ".cache", ".pytest_cache", ".mypy_cache", ".ruff_cache", "Caches",
})
# Words after which the next word is again a command (wrappers and connectors).
_COMMAND_OPENERS = frozenset({";", "&&", "||", "|", "&", "then", "do", "(", "{", "!"})
_RM_WRAPPERS = frozenset({"sudo", "command", "env", "nohup", "time", "xargs"})
_RM_WAIVER = "rmscope-ok"


def _rm_invocations(command: str) -> list[list[str]]:
    """Token lists that follow each ``rm`` standing in command position.

    Contract:
      Preconditions: command is raw terminal command text.
      Postconditions: ``git rm``/``echo rm`` are not invocations; never raises.
    """
    toks = command.split()
    found = []
    for idx, tok in enumerate(toks):
        if tok != "rm":
            continue
        if idx == 0:
            found.append(toks[idx + 1:])
            continue
        prev = toks[idx - 1].lstrip("({")
        if prev in _COMMAND_OPENERS or prev in _RM_WRAPPERS or prev.endswith("="):
            found.append(toks[idx + 1:])
    return found


def _rm_shape(rest: list[str]) -> tuple[bool, list[str]]:
    """(recursive, operands) of one rm invocation, honouring ``--``.

    Contract:
      Preconditions: rest are the tokens after ``rm`` up to the end of the segment.
      Postconditions: operands exclude flags and the ``--`` separator; never raises.
    """
    recursive = False
    operands: list[str] = []
    only_operands = False
    for tok in rest:
        if only_operands or tok == "--":
            only_operands = True
            if tok != "--":
                operands.append(tok)
            continue
        if tok.startswith("--"):
            recursive = recursive or tok == "--recursive"
        elif tok.startswith("-") and len(tok) > 1:
            flags = tok[1:]
            recursive = recursive or "r" in flags or "R" in flags
        else:
            operands.append(tok)
    return recursive, operands


def _recoverable_rm_target(path: str, scope_roots: list[str]) -> bool:
    """True when deleting *path* recursively loses nothing.

    Contract:
      Preconditions: path is one rm operand as written; scope_roots are real paths.
      Postconditions: True for a non-directory / missing path, anything inside a
        scope root or the scratch dir, or a reproducible directory; never raises.
    """
    raw = os.path.expanduser(path)
    if any(raw.startswith(prefix) for prefix in SCRATCH_PATH_PREFIXES):
        return True
    real = os.path.realpath(raw)
    if not os.path.isdir(real):
        return True
    if any(real == root or real.startswith(root + os.sep) for root in scope_roots):
        return True
    return path_is_scratch(path) or path_is_scratch(real) or os.path.basename(real) in _REPRODUCIBLE_DIRS


def _irreversible_rm_targets(command: str, workdir: Any = None) -> list[str]:
    """Operands whose recursive deletion cannot be undone, in an unwaived segment.

    Contract:
      Preconditions: command is raw terminal command text; workdir is the
        terminal call's working directory (None = current).
      Postconditions: returns operand strings (possibly empty); never raises.
    """
    roots = [
        os.path.realpath(os.getcwd() if not workdir else str(workdir)),
        os.path.realpath(tempfile.gettempdir()),
    ]
    lost: list[str] = []
    for seg in _split_compound(command):
        if comment_waiver(seg, _RM_WAIVER):
            continue
        for rest in _rm_invocations(seg):
            recursive, operands = _rm_shape(rest)
            if not recursive:
                continue
            lost += [op for op in operands if "$" not in op and not _recoverable_rm_target(op, roots)]
    return lost


def _plugin_disabled() -> bool:
    return os.environ.get("TOOL_SAFETY_DISABLE", "").lower() in {
        "1", "true", "yes", "on",
    }


def _is_batch_replace(code: str) -> bool:
    """Detect execute_code with batch str.replace pattern."""
    indicators = (
        r"\.replace\(", r"\.replace\s*\(",
        "for.*in.*files", "for.*in.*paths",
        "read_file.*write_file", r"open.*\.write",
    )
    lower = code.lower()
    count = sum(1 for ind in indicators if re.search(ind, lower))
    return count >= 3  # at least 3 indicators to reduce false positives


def _is_empty_or_error_result(result: Any, status: str = "") -> bool:
    """Check if read_file returned empty content or an error."""
    result_str = str(result).lower() if result else ""
    if status == "error":
        return True
    # 按值判定，禁子串匹配——成功载荷恒带 is_binary/not_found 键（值 False），键名即子串，
    # 旧逻辑把每次成功读取误判为失败致计数永不清零；{"error":…} 失败载荷又不含这些子串而漏判。
    data: Any = result
    if isinstance(result, str):
        try:
            data = json.loads(result)
        except (ValueError, TypeError):
            data = None
    if isinstance(data, dict):
        if data.get("error"):
            return True
        if data.get("is_binary") is True or data.get("not_found") is True:
            return True
        content = data.get("content")
        if content is None:
            return True
        return len(str(content).strip()) < 20
    return len(result_str.strip()) < 20


def _is_verification_tool_call(tool_name: str, args: dict) -> bool:
    """Check if tool call is verifying a previous write."""
    if tool_name == "search_files":
        return True  # grep after write = verification
    if tool_name == "read_file":
        return True  # re-read after patch = verification
    if tool_name == "terminal":
        cmd = str(args.get("command", "")).lower()
        verify_prefixes = ("grep ", "cat ", "head ", "diff ", "git diff")
        return any(cmd.startswith(p) for p in verify_prefixes)
    return False


# ── post_tool_call hook ──────────────────────────────────────────────

def on_post_tool_call(**kwargs) -> None:
    """Track tool usage patterns for safety detection."""
    sid = kwargs.get("session_id", "") or kwargs.get("task_id", "")
    tool_name = kwargs.get("tool_name", "")
    args = kwargs.get("args") or {}
    result = kwargs.get("result", "")
    status = kwargs.get("status", "")

    recent = _get_recent_tool_calls(sid)
    recent.append({
        "tool": tool_name,
        "args": args,
        "status": status,
    })
    if len(recent) > 15:
        recent[:] = recent[-15:]

    # Track read_file attempts
    if tool_name == "read_file":
        path = args.get("path", "")
        if path:
            attempts = _get_read_attempts(sid)
            attempts[path] = attempts.get(path, 0) + 1

            # Reset counter on successful read
            if not _is_empty_or_error_result(result, status):
                attempts[path] = 0

    # Track patch attempts
    if tool_name == "patch":
        path = args.get("path", "")
        if path:
            attempts = _get_patch_attempts(sid)
            attempts[path] = attempts.get(path, 0) + 1

            # Reset counter on successful patch — the guard targets
            # repeated FAILURES (stale old_string), not repeated successes.
            # Without this, 3 successful patches on the same file block
            # the 4th even though nothing went wrong.
            if status != "error" and "success" in str(result).lower():
                attempts[path] = 0

    # Track verification after patch
    if _is_verification_tool_call(tool_name, args):
        # Mark recent patched files as verified
        patch_attempts = _get_patch_attempts(sid)
        for path in list(patch_attempts.keys()):
            _get_patch_verified(sid).add(path)


# ── pre_tool_call hook ────────────────────────────────────────────────

def on_pre_tool_call(**kwargs) -> Optional[dict[str, Any]]:
    """Block unsafe tool usage patterns."""
    if _plugin_disabled():
        return None

    sid = kwargs.get("session_id", "") or kwargs.get("task_id", "")
    tool_name = kwargs.get("tool_name", "")
    args = kwargs.get("args") or {}

    # ── Check 1: execute_code batch str.replace ───────────────────
    if tool_name == "execute_code":
        code = args.get("code", "")
        if _is_batch_replace(code):
            return {
                "action": "block",
                "message": (
                    "[ToolSafety] execute_code 批量 str.replace 检测到。"
                    "str.replace 匹配失败静默跳过，无法确认写入结果。\n"
                    "  修复: 使用 patch 工具逐文件修改（显示 diff），"
                    "或拆分为独立的 patch + search_files 验证。"
                ),
            }

    # ── Check 2: read_file retry loop (hint, never block) ─────────
    # 读是幂等无副作用操作,失败重试无破坏面;硬拦的实测代价(1897 次阻断,
    # TCC 权限/大文件场景指引的 execute_code open() 同样失败)远超收益。
    # 保留检测价值:完全相同的参数连续失败=无进展信号,降级为提示。
    if tool_name == "read_file":
        path = args.get("path", "")
        if path:
            attempts = _get_read_attempts(sid)
            count = attempts.get(path, 0)
            # 达阈值不拦截不提示——插件回调无「放行+提示」通道(modify 只变换参数),
            # 无进展循环由 block_escalation 的失败观测层兜底升级。
            if count >= _MAX_READ_RETRIES:
                logger.warning(
                    "tool-safety: read_file retry loop detected, pass-through "
                    "(path=%s attempts=%d session=%s)", path, count, sid,
                )

    # ── Check 3: patch falsification (3+ attempts, unverified) ──
    if tool_name == "patch":
        path = args.get("path", "")
        if path:
            attempts = _get_patch_attempts(sid)
            count = attempts.get(path, 0)
            if count >= _MAX_PATCH_ATTEMPTS and path not in _get_patch_verified(sid):
                return {
                    "action": "block",
                    "message": (
                        f"[ToolSafety] 对 {path} 已执行 {count} 次 patch。"
                        f"连续 patch 失败可能因 old_string 不匹配（HMR 修改了磁盘文件）。\n"
                        f"  修复: 先 read_file 重读文件获取当前内容，"
                        f"然后切换到 write_file 全量重写。"
                    ),
                }

    # ── Check 4: catastrophic delete commands ─────────────────────
    # 2026-08-28 审计修复：rm -rf 指向根/家目录此前无任何插件拦截
    # 只有命令位的 ``rm`` 才是删除：按「以 - 开头且含 r、f」找选项会把 --format/-sSf
    # 这类普通选项当成删除，再把它后面的词当目标（git log --format='%ad' -- . 被判删根目录）。
    if tool_name == "terminal":
        toks = str(args.get("command", "")).split()
        home = os.path.expanduser("~").rstrip("/")
        for idx, tok in enumerate(toks):
            if tok != "rm":
                continue
            target = next((t for t in toks[idx + 1:] if not t.startswith("-")), "")
            if target.strip("\"'") in ("$HOME", "${HOME}"):
                target = home
            # 无目标 = 不删任何东西；只拦根目录、家目录与当前目录（根目录去尾斜杠后为空，先还原）
            norm = os.path.expanduser(target).rstrip("/") or ("/" if target == "/" else "")
            if norm and (norm in ("/", ".") or norm == home):
                return {
                    "action": "block",
                    "message": (
                        "[ToolSafety] 灾难性删除命令被拦截：rm 指向根目录或家目录。\n"
                        "  修复: 明确列出要删除的具体子路径；确需清空请逐项确认后操作。"
                    ),
                }

        # ── Check 4b: recursive delete of a real directory nothing can restore ──
        # 根/家/当前目录之外的子路径此前不拦。按「删了能否找回」判：工作目录、临时目录、
        # 暂存目录之内的，不存在的，以及包管理器/构建/解释器会重新生成的目录，删了不丢东西；
        # 其余真实存在的目录递归删除即不可逆——除非该段自带写明理由的授权注释。
        lost = _irreversible_rm_targets(str(args.get("command", "")), args.get("workdir"))
        if lost:
            return {
                "action": "block",
                "message": (
                    f"[ToolSafety] 递归删除工作目录与临时目录之外的真实目录被拦截：{lost[0]}\n"
                    "  删了无法找回。修复: 确认它属于本次任务的清理对象后，在该命令段末尾加注释 "
                    "# rmscope-ok: <理由>；否则改为只删工作目录内的内容。"
                ),
            }

    return None

def register(ctx) -> None:
    ctx.register_hook("pre_tool_call", on_pre_tool_call)
    ctx.register_hook("post_tool_call", on_post_tool_call)
    logger.info("tool-safety registered")
