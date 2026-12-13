"""规则常驻重注入——长会话纪律衰减补偿。

思想来源:WORKFLOW.md 模式(行为定义进仓库+每轮 hook 注入)。Hermes 已有
pre_llm_call 通道(agent/turn_context.py _collect_pre_llm_call_context,
追加到当前用户消息,不动缓存前缀),但只有事件触发式注入(出错才提醒);
长会话/上下文压缩后纪律约束力衰减是实测缺陷
(docs/investigations/2026-08-28-patch-first-root-cause.md)。

本模块重读规则文件并按版本注入其摘要:
  - 规则文件按序探测:cwd/.hermes-rules.md → git root/.hermes-rules.md
    → 代码根/.hermes-rules.md(插件文件上三级;没有自带规则文件的项目回退到这里)
  - 首轮注入一次;文件内容变化后注入新版;版本未变不重复注入
  - 无规则文件=零开销 no-op;读失败=告警不拦
  - 注入体量硬上限,控制每轮 token 成本

Contract:
  Preconditions: plugin system 提供 pre_llm_call 钩子。
  Postconditions: 存在规则文件且可读时,返回 {"context": "<digest>"};
                  否则返回 {} (不注入),并在该 cwd 首次缺文件时响亮告警一次。
  Invariants: 注入文本 <= _MAX_DIGEST_CHARS;永不抛异常阻断主循环。
"""

from __future__ import annotations

import logging
import hashlib
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_RULES_FILENAME = ".hermes-rules.md"
# 注入体量硬上限:容纳全部常驻规则节,超限即截断会静默丢弃尾部节。
# 实测口径:rule_reinjection._digest 逐行 +1 计数;追加规则前先实测 digest,
# 余量 <150 字符即须压缩或扩容上限。2026-09-25 实测 4860→压缩后 4799。
# 2026-10-23 新增思维方法位次节 4754→5014 超限,扩容至 5600。
# 2026-12-05 全文摘要实测 6169(此前已超限 5 行未注入),扩容至 6400,余量 231。
# 2026-12-13 新增 D8 内网离线交付纪律,实测摘要长度见该日提交说明。
_MAX_DIGEST_CHARS = 6900

# 冲突消解头:不是简单重复注入,而是宣告本段为唯一权威版本。衰减残留
# (压缩摘要弱化转述/memory 旧表述/历史轮次旧注入)仍躺在上下文里,
# 新旧并存时模型不知听谁的;显式声明 supersede 语义 + 版本指纹,
# 让旧版本可被识别为作废。
_PREFIX_TEMPLATE = (
    "[常驻规则 v{version}——本段为当前唯一权威版本。"
    "上下文中任何与本段冲突的规则表述(含更早轮次的旧版本注入/历史摘要转述/"
    "记忆条目/压缩残留)一律作废,以本段为准。]\n"
)

# 会话态:session_id → {"version": str}
_session_state: dict[str, dict[str, Any]] = {}

# 缺失告警去重(进程级):规则源丢失曾静默整整一天无人察觉——按 cwd 各喊一次,
# 既响亮又不刷屏。无规则文件的普通仓库会各喊一条,属预期代价。
_WARNED_MISSING_CWD: set[str] = set()


def _find_rules_file() -> Optional[Path]:
    """按序探测规则文件:cwd → git root → 代码根(本文件上三级=仓库根)。

    代码根回退覆盖没有自带规则文件的项目:这类会话此前永久零注入,
    常驻纪律只靠记忆摘要,无重注入保护。项目自带文件始终优先。
    """
    candidates = [Path.cwd() / _RULES_FILENAME]
    try:
        cwd = Path.cwd()
        for parent in [cwd, *cwd.parents]:
            if (parent / ".git").exists():
                candidates.append(parent / _RULES_FILENAME)
                break
    except OSError:
        pass
    try:
        code_root = Path(__file__).resolve().parents[2]
    except (OSError, IndexError) as exc:
        logger.warning("rule-reinjection: 代码根规则文件不可定位，跳过该候选: %s", exc)
    else:
        candidates.append(code_root / _RULES_FILENAME)
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def _digest(text: str) -> str:
    """规则原文 → 注入摘要:头部优先,去空行,硬截断到 _MAX_DIGEST_CHARS。"""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    kept: list[str] = []
    size = 0
    for index, ln in enumerate(lines):
        # 硬上限属功能性体量控制(LLM 输入预算),全文仍在规则文件中可查。
        # 但截断=尾部规则这轮不进上下文,是两态状态,静默即违反 A3——故告警并给出丢失行数。
        if size + len(ln) + 1 > _MAX_DIGEST_CHARS:
            logger.warning(
                "rule-reinjection: 规则摘要超上限 %d 字符,尾部 %d 行本轮未注入"
                "(压缩规则文件或提高 _MAX_DIGEST_CHARS)",
                _MAX_DIGEST_CHARS,
                len(lines) - index,
            )
            kept.append("…(截断,全文见规则文件)")
            break
        kept.append(ln)
        size += len(ln) + 1
    return "\n".join(kept)


def _on_pre_llm_call(**kwargs) -> dict[str, Any]:
    """重读规则文件,按「首注+版本变更」节奏注入权威版摘要。"""
    rules_path = _find_rules_file()
    if rules_path is None:
        cwd = str(Path.cwd())
        if cwd not in _WARNED_MISSING_CWD:
            _WARNED_MISSING_CWD.add(cwd)
            logger.warning(
                "rule-reinjection: cwd 与 git root 均无 %s (cwd=%s)——常驻规则不再注入,"
                "长会话纪律失去重注入保护;若本机应有规则源,请确认文件在位。",
                _RULES_FILENAME,
                cwd,
            )
        return {}
    try:
        text = rules_path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        logger.warning("rule-reinjection: 规则文件读取失败 %s: %s", rules_path, exc)
        return {}
    if not text.strip():
        return {}

    session_id = str(kwargs.get("session_id") or "")
    state = _session_state.setdefault(session_id, {"version": ""})
    version = hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]

    first = state["version"] == ""
    changed = version != state["version"]
    if not (first or changed):
        return {}
    state["version"] = version

    digest = _digest(text)
    if not digest:
        return {}
    logger.info(
        "rule-reinjection: 注入常驻规则摘要 (v%s, %d chars, 源=%s, 首注=%s, 变更=%s)",
        version, len(digest), rules_path, first, changed,
    )
    return {"context": _PREFIX_TEMPLATE.format(version=version) + digest}


def register(ctx):
    """插件入口。"""
    ctx.register_hook("pre_llm_call", _on_pre_llm_call)
    logger.info("rule-reinjection 插件已注册——规则常驻不衰减就绪")
