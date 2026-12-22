"""dao-recurring-error-guard plugin — 道生法检查点（心法四：重复即成规）

post_tool_call + pre_llm_call 钩子：
按错误指纹（工具名+错误类别词聚合）计数会话内同类失败。同一指纹
第 3 次出现且尚未见沉淀动作（write_file/patch/skill_manage/commit）时，
pre_llm_call 注入提示：第三次必须成规则/skill/脚本，禁止再手工处理。

设计依据：落实笔记-七心法七功法.md 心法四——"同一问题出现第二次，
第三次必须是规则/skill/plugin，不许再手工处理"（道生法）。

聚合策略（刻意保守，宁可漏报不误报）：
- 只对框架判定 status=error 的工具结果计数（成功/被拦截结果一律不计——
  正文含错误类别词不等于调用失败，status 由 model_tools.py
  _tool_result_observer_fields 统一派生）
- 指纹 = 工具名 + 从错误文本提取的有限类别词（ImportError/SyntaxError/
  Timeout/ConnectionError/401/403/404/500/1064/exit code 非零），
  不做自由文本哈希——与 db-safety/negative-conclusion-guard 的
  finite-set 思路一致
- 沉淀动作一旦出现即清零该会话提醒（规则已产出）

缓存安全：pre_llm_call 注入 context，不改 system prompt/历史/toolset。

ACTIVATION: 需在 config.yaml plugins.enabled 添加 "dao-recurring-error-guard"。
Set DAO_RECURRING_ERROR_GUARD_DISABLE=1 to turn off.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_hermes_home
from plugins._shared_state import get_session_state

logger = logging.getLogger(__name__)

_NAMESPACE = "dao_recurring_error_guard"

# 有限错误类别词表 → 归一化类别（finite set，非自由枚举）
_ERROR_CLASSES = [
    (re.compile(r"ImportError|ModuleNotFoundError", re.IGNORECASE), "ImportError"),
    (re.compile(r"SyntaxError", re.IGNORECASE), "SyntaxError"),
    (re.compile(r"Timeout|timed?\s*out|ReadTimeout", re.IGNORECASE), "Timeout"),
    (re.compile(r"ConnectionError|connection\s+refused|no\s+such\s+host", re.IGNORECASE), "ConnectionError"),
    (re.compile(r"\b401\b|Unauthorized", re.IGNORECASE), "AuthError-401"),
    (re.compile(r"\b403\b|Forbidden", re.IGNORECASE), "Forbidden-403"),
    (re.compile(r"\b404\b|not\s+found", re.IGNORECASE), "NotFound-404"),
    (re.compile(r"\b500\b|Internal\s+Server\s+Error", re.IGNORECASE), "ServerError-500"),
    (re.compile(r"\b1064\b", re.IGNORECASE), "SQL-Syntax-1064"),
    (re.compile(r"AssertionError", re.IGNORECASE), "AssertionError"),
]

# 沉淀动作：规则/skill/脚本已产出 → 清零
# execute_code/browser_exec 的 code 参数可写文件产出沉淀物（2026-10-27
# 反方审查 C3：漏收=代码写文件旁路沉淀判定，计数只增不减）。
_CODIFICATION_TOOLS = {  # tools-ok: 沉淀产出语义（含 terminal/browser_exec 全谱，非 guard 写拦截面）
    "write_file", "patch", "skill_manage", "terminal",
    "execute_code", "browser_exec",
}
_CODIFICATION_TERMINAL = re.compile(
    r"(\bgit\s+commit\b|>.*\.sh\b|hermes\s+(config|skill|cron)\b)", re.IGNORECASE
)

_THRESHOLD = 3

# 跨会话持久层：道生法的"重复"天然跨会话——同一错误明天换会话再现才是
# 真重复。指纹有限（工具×10类），文件不会膨胀。fail-open：读失败=空计数。
_PERSIST_WINDOW = 14 * 86400  # 14 天窗口外的指纹衰减掉


def _persist_path() -> Path:
    return get_hermes_home() / "dao_recurring_error_guard.json"


def _load_persist() -> dict[str, dict[str, int]]:
    """读取跨会话累计计数（fail-open：损坏/缺失 → 空 dict）。

    持久格式：{fingerprint: {"n": 累计次数, "ts": 最后出现时间戳}}。
    Contract:
      Preconditions: 无
      Postconditions: 返回 dict；异常时记日志并返回 {}；窗口外条目已衰减
    """
    try:
        p = _persist_path()
        if not p.exists():
            return {}
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            return {}
        now = time.time()
        out: dict[str, dict[str, int]] = {}
        for k, v in data.items():
            if isinstance(v, dict) and isinstance(v.get("n"), int):
                if now - float(v.get("ts", 0)) <= _PERSIST_WINDOW:
                    out[str(k)] = {"n": v["n"], "ts": int(v.get("ts", 0))}
        return out
    except Exception as e:
        logger.warning("dao-recurring-error-guard persist read failed: %s", e,
                       exc_info=True)
        return {}


def _save_persist(counts: dict[str, dict[str, int]]) -> None:
    """原子写跨会话计数（tmp+rename；失败仅记日志不影响主流程）。"""
    try:
        p = _persist_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(counts), encoding="utf-8")
        tmp.replace(p)
    except Exception as e:
        logger.warning("dao-recurring-error-guard persist write failed: %s", e,
                       exc_info=True)


def _bump_persist_count(key: str) -> None:
    """锁内读改写：跨进程互斥（fcntl.flock 独占锁）+ 原子替换。

    多进程 gateway 并发下，load→+1→save 若非临界区会丢计数
    （后写覆盖前写）。flock 独占锁保证读改写串行化。
    fail-open：任何异常记日志后静默——最坏丢一次计数，不崩不阻塞主流程。

    Contract:
      Preconditions: key 为非空指纹字符串
      Postconditions: 持久文件中 key 的 n 恰好 +1（或异常时不变）
    """
    try:
        import fcntl  # POSIX-only: delayed so the plugin loads on Windows; flock paths are Unix-only by design

        p = _persist_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        lock_path = p.with_suffix(".lock")
        with open(lock_path, "w", encoding="utf-8") as lockf:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
            try:
                # 锁内读（含窗口衰减）
                data: dict[str, dict[str, int]] = {}
                if p.exists():
                    raw = json.loads(p.read_text(encoding="utf-8-sig"))
                    if isinstance(raw, dict):
                        now = time.time()
                        data = {
                            str(k): {"n": v["n"], "ts": int(v.get("ts", 0))}
                            for k, v in raw.items()
                            if isinstance(v, dict) and isinstance(v.get("n"), int)
                            and now - float(v.get("ts", 0)) <= _PERSIST_WINDOW
                        }
                now = int(time.time())
                entry = data.get(key)
                if entry is None or now - entry.get("ts", 0) > _PERSIST_WINDOW:
                    entry = {"n": 0, "ts": now}
                entry["n"] = entry.get("n", 0) + 1
                entry["ts"] = now
                data[key] = entry
                tmp = p.with_suffix(".tmp")
                tmp.write_text(json.dumps(data), encoding="utf-8")
                tmp.replace(p)
            finally:
                fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)
    except Exception as e:
        logger.warning("dao-recurring-error-guard persist bump failed: %s", e,
                       exc_info=True)


def _persist_key(tool: str, cls: str) -> str:
    return f"{tool}×{cls}"

_REMINDER = (
    "[DaoRecurringErrorGuard] 道生法检查点：本会话「{tool}×{cls}」类错误已出现 {n} 次"
    "（14天跨会话累计 {total} 次），且尚未见沉淀动作。\n"
    "  铁律：同一问题出现第二次，第三次必须成规则——写脚本/skill/配置修复类，"
    "禁止再逐个手工处理。\n"
    "  固化模板（经验记忆条目五字段，缺一即丢适用范围——丢范围的规则会被无条件复用）：\n"
    "  1. 适用条件：什么环境/什么前提下本条生效（如「仅 dbchat venv 下」「仅 PG 分层 schema 库」）\n"
    "  2. 症状：错误原文关键行（含文件:行号）——本指纹首例：{sample}\n"
    "  3. 根因：一句话根因（禁只写现象复述）\n"
    "  4. 修复：已验证的修复动作\n"
    "  5. 验证命令：可重跑的自证命令（修复有效性锚点，重跑必须同结果）\n"
    "  现在停下来回答：这个错误的共性根因是什么？按五字段写成什么规则？\n"
    "若本次调用已在沉淀，忽略本条。"
)

# 门禁重复拦截：与错误指纹不同，这里不该要求「写规则」，该要求「换通道」。
_BLOCKED_REMINDER = (
    "[DaoRecurringErrorGuard] 门禁重复拦截：本会话「{tool}」已被护栏拦 {n} 次。\n"
    "  同一做法被拦三次，说明这条路在本环境走不通。读拦截语里的「修复/改用」提示，"
    "换它指定的工具或通道（如 execute_code 改文件→patch）；禁止再用同样参数重试。"
)


def _plugin_disabled() -> bool:
    return os.environ.get("DAO_RECURRING_ERROR_GUARD_DISABLE", "").lower() in {
        "1", "true", "yes", "on",
    }


def classify_error(text: str) -> Optional[str]:
    """从错误文本提取归一化错误类别；无匹配返回 None。

    Contract:
      Preconditions: text 为 str（可为空）
      Postconditions: 返回 _ERROR_CLASSES 中首个命中的类别名，或 None
    """
    if not text:
        return None
    for pattern, cls in _ERROR_CLASSES:
        if pattern.search(text):
            return cls
    return None


def _counts(sid: str) -> dict[str, int]:
    return dict(get_session_state(sid, _NAMESPACE).get("counts", {}))


def _codified(sid: str) -> bool:
    return bool(get_session_state(sid, _NAMESPACE).get("codified", False))


def on_post_tool_call(**kwargs) -> None:
    """错误指纹计数 + 沉淀动作检测。"""
    sid = kwargs.get("session_id", "") or kwargs.get("task_id", "")
    tool_name = str(kwargs.get("tool_name", ""))
    args = kwargs.get("args") or {}
    result = kwargs.get("result") or {}
    status = str(kwargs.get("status", ""))
    if status != "blocked":
        get_session_state(sid, _NAMESPACE)["last_block_tool"] = None

    # 沉淀动作检测
    if tool_name in _CODIFICATION_TOOLS:
        if tool_name == "terminal":
            cmd = str(args.get("command", ""))
            if _CODIFICATION_TERMINAL.search(cmd):
                get_session_state(sid, _NAMESPACE)["codified"] = True
        else:
            get_session_state(sid, _NAMESPACE)["codified"] = True

    # 错误计数：只认框架派生的 status=error。旧实现
    # `status == "error" or err_text` 使成功结果正文也进入错误归类——
    # skill_view 成功返回的 SKILL.md 正文含 TIMEOUT/timed out 字样即被
    # 计入（2026-10-25 实测：14 天账面 skill_view×Timeout 2940 次几乎
    # 全为误报，outcomes.db 同期真超时 1 次）。status 由 model_tools.py
    # _tool_result_observer_fields 从结果统一派生（error/ok/blocked），
    # 插件层不做二次内容嗅探。
    err_text = ""
    if isinstance(result, dict):
        err_text = str(result.get("error") or result.get("output") or "")
    elif result is not None:
        err_text = str(result)
    cls = classify_error(err_text) if status == "error" else None
    if cls is None:
        if status == "blocked":
            # 被门禁拦不是调用错误（不进错误指纹），但同一工具反复被拦是另一种重复：
            # 30 天数据 execute_code 批量 str.replace 被拦 138 次，13/25 会话 ≥3 次，最多 20 次。
            _bump_blocked(sid, tool_name)
        return
    key = f"{tool_name}×{cls}"
    st = get_session_state(sid, _NAMESPACE)
    counts = st.get("counts", {})
    counts[key] = counts.get(key, 0) + 1
    st["counts"] = counts
    # 首例原文留档：固化模板第 2 字段（症状）需要错误原文关键行，不只归一化类别
    samples = st.setdefault("samples", {})
    samples.setdefault(key, err_text.strip().splitlines()[0][:200] if err_text.strip() else "")
    # 跨会话累计：flock 锁内读改写，多进程 gateway 并发安全
    _bump_persist_count(key)


def _bump_blocked(sid: str, tool_name: str) -> None:
    """同一会话同一工具被门禁拦截的次数（与错误指纹分开记）。"""
    st = get_session_state(sid, _NAMESPACE)
    blocked = st.get("blocked", {})
    blocked[tool_name] = blocked.get(tool_name, 0) + 1
    st["blocked"] = blocked
    st["last_block_tool"] = tool_name


def on_pre_llm_call(**kwargs) -> Optional[dict[str, Any]]:
    """达到阈值且未见沉淀 → 注入道生法提醒（含跨会话累计）。"""
    if _plugin_disabled():
        return None
    sid = kwargs.get("session_id", "") or kwargs.get("task_id", "")
    st = get_session_state(sid, _NAMESPACE)
    # 只在刚被拦的那一轮提醒（最近一次工具结果是拦截），不在之后每轮重复
    last_block = st.get("last_block_tool")
    if last_block and st.get("blocked", {}).get(last_block, 0) >= _THRESHOLD:
        return {"context": _BLOCKED_REMINDER.format(tool=last_block, n=st["blocked"][last_block])}
    if _codified(sid):
        return None
    over = {k: v for k, v in _counts(sid).items() if v >= _THRESHOLD}
    if not over:
        return None
    key, n = min(over.items(), key=lambda kv: -kv[1])
    tool, cls = key.split("×", 1)
    total = _load_persist().get(key, {}).get("n", n)
    sample = str(get_session_state(sid, _NAMESPACE).get("samples", {}).get(key, ""))
    return {"context": _REMINDER.format(tool=tool, cls=cls, n=n,
                                        total=total, sample=sample)}


def register(ctx) -> None:
    ctx.register_hook("post_tool_call", on_post_tool_call)
    ctx.register_hook("pre_llm_call", on_pre_llm_call)
    logger.info("dao-recurring-error-guard registered")
