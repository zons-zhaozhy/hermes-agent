"""terminology-guard — 术语一致性守护（治 LLM 用词漂移与自造词）。

三层结构：

  策展层 curated lexicon（~/.hermes/terminology.yaml）
    人工维护的规范名+禁用别名 SSOT。每次注入全部锚定（预算内）。
  情景层 session working lexicon（会话内）
    每轮回复抽取关键用词，首见即锁——把开放集问题在会话内转化为封闭集。
  自造词禁用集 coined terms（会话内）
    judge 判回复含自造词时取回具体词；命中轮不入账本，下轮注入点名，
    之后每轮确定性扫描，再出现即再点名。

  机器不把任何词自动认定为规范词：回复里的词由模型自己选，模型自造的词
  同样会被抽取，自动晋升等于把自造词写成全局规范（曾实测固化出「兜底线」
  「判停双证」等 100 条）。规范词只来自人工登记。

  每轮注入（pre_llm_call）锚定术语表 + 消费上轮标记；transform_llm_output
  做确定性别名检测 + judge 判定，命中不改用户可见文本，下轮注入纠正。
"""

from __future__ import annotations

import json
import logging
import os
import sys
from importlib import import_module as _import_module
from typing import Any, Mapping, Optional

from plugins._llm_judge import llm_judge_json, llm_judge_multi
from plugins._shared_state import get_session_state
from hermes_yaml import safe_load as _yaml_safe_load

logger = logging.getLogger(__name__)

_NAMESPACE = "terminology_guard"
_MAX_JUDGE_CALLS = 40
# 每轮注入预算：中文 ~0.65 token/字符，2000 字符 ≈ 1.3k token/轮；注入经
# api_content sidecar 持久化进该轮 user 消息随历史回放（见 turn_context.py
# _stamp_api_content_sidecar），故稳态轮用轻锚（compact）防线性累积
_INJECT_BUDGET = 2000

# ASCII 别名走整词比对；_ 与 . 保留在词内，代码标识符（ontox_protocols 等）不被拆词误伤
_SPLIT_CHARS = ",;:()[]{}<>\"'`|=+*&^%$#@!?~\n\t/\\-"

# 进程级缓存：mtime 未变不重读盘
_GLOSSARY_CACHE: dict[str, Any] = {"mtime": None, "entries": []}

_INJECT_HEAD = "【术语一致性】本会话术语唯一规范写法（禁用所列变体，含同义词/旧写法/混称）："
_INJECT_HEAD_COMPACT = (
    "【术语一致性】沿用本会话统一的规范写法（变体写法一律改用下列规范词）："
)

# 规范层：system prompt 稳定段（session 级冻结，压缩不灭失）。规范管「怎么写」
# 的态度要求；每轮注入只管「哪些词」的数据。与注入层同源双层。
_CONSISTENCY_RULE = """\
[用词一致性纪律]
同一概念全程用同一写法：首次确立的称谓（含中英文选择、缩写、大小写）沿用到底，
禁同义词互换、禁同物异称；引代码标识符/文件路径/原文引用除外。
若上下文另有术语表/锚定块，其规范写法优先于首次确立称谓。
时态与事实一致：已完成用「已/完成」，进行中用「正在」，计划中用「将/计划」；
同一任务的状态表述前后一致，未获新证据禁翻转。
[输出语体纪律]
禁生造压缩复合词：不把完整词组硬压成含糊缩写（如「题档位」压成「题档」、
「可信下限」单独出现但无「上限/范围」语境）。首次使用的术语必须伴随一句定义
或完整形式；无法自解释的缩写/复合词视为未定义先行词，禁用。行业行话（如
「打桩」指测试替身、直接摆英文术语）首现必须给中文定义。先一句直陈结论，
再展开证据；禁止用比喻/隐语/口语形象词替代字面语义。"""

_JUDGE_SYSTEM = (
    "你是术语一致性审查员。判定下面这段 AI 回复是否存在两类问题："
    "(1) '同一概念混用不同称谓/不同词形'——同义词互换（如'名单筛查'与'名单扫描'"
    "指同一操作）、同一对象中英混称、或同一名词形态不一致；"
    "(2) '生造压缩复合词/未定义先行词/行话未定义'——把完整词组硬压成含糊缩写"
    "（如把'题档位'压成'题档'）、首次出现的术语无定义无完整形式直接使用、用自造词"
    "或行业行话（如'打桩'指测试替身、'fail-open'指降级放行）替代标准说法且读者"
    "无法从字面理解。凡是把机器行为说成只有内部人才懂的动词短语也算——"
    "如'规则接不住 3037 张'（该说'有 3037 张表没有任何一条判断依据能对上'）、"
    "'这个字段挂不上''这条链路断了''缺口没堵住'。这类说法看着像白话，"
    "但听着不知指哪个具体动作，一律判 jargon_coined。"
    "以下不算问题：引用代码标识符、文件路径、引号内的原文引用、对不同事物的合理"
    "区分表述、已在本段定义清楚后继续使用的术语。"
    '只答 JSON：{"naming_drift": bool, "jargon_coined": bool}'
)


def _plugin_disabled() -> bool:
    return os.environ.get("TERMINOLOGY_GUARD_DISABLE") == "1"


def _state(sid: str) -> dict[str, Any]:
    return get_session_state(sid, _NAMESPACE)


def _load_glossary() -> list[dict[str, Any]]:
    """读术语 SSOT；文件 mtime 未变走缓存；任何失败 fail-open 按空表。

    Contract:
      Postconditions: 返回 list[dict]（可能为空）；绝不 raise；
                      条目均含非空 canonical 与非空 aliases 列表
    """
    try:
        from hermes_constants import get_hermes_home

        path = get_hermes_home() / "terminology.yaml"
        mtime = path.stat().st_mtime if path.exists() else None
        if mtime == _GLOSSARY_CACHE["mtime"]:
            return _GLOSSARY_CACHE["entries"]
        entries: list[dict[str, Any]] = []
        if path.exists():
            raw = _yaml_safe_load(path.read_text(encoding="utf-8-sig")) or {}
            # aliases 为空列表合法（纯规范名锚定，无禁用变体）；只拦结构残缺
            entries = [
                e
                for e in (raw.get("terms") or [])
                if isinstance(e, dict)
                and e.get("canonical")
                and isinstance(e.get("aliases"), list)
            ]
        _GLOSSARY_CACHE.update(mtime=mtime, entries=entries)
        return entries
    except Exception as exc:
        logger.warning(
            "terminology-guard: 术语表加载失败，按上次结果/空表处理: %s", exc, exc_info=True
        )
        return _GLOSSARY_CACHE["entries"]


def _tokens(text: str) -> set[str]:
    """小写 + 把标点/空白换成空格后切词；_ 与 . 留在词内护住标识符。

    Contract:
      Postconditions: 返回小写 token 集合，不含空串
    """
    flat = text.lower()
    for ch in _SPLIT_CHARS:
        flat = flat.replace(ch, " ")
    return {tok for tok in flat.split() if tok}


def detect_alias_drift(
    text: str, entries: list[dict[str, Any]]
) -> list[tuple[str, str]]:
    """确定性别名检测：CJK 别名=子串包含；ASCII 别名=整词比对。

    Contract:
      Preconditions: text 为 str（可为空）；entries 为 _load_glossary 产物
      Postconditions: 返回 [(alias, canonical), ...]（保持条目顺序）；绝不 raise
    """
    lowered = text.lower()
    token_set = _tokens(text)
    hits: list[tuple[str, str]] = []
    for entry in entries:
        canonical = str(entry["canonical"])
        for raw_alias in entry.get("aliases") or []:
            alias = str(raw_alias).strip()
            if not alias:
                continue
            low = alias.lower()
            matched = (low in lowered) if not low.isascii() else (low in token_set)
            if matched:
                hits.append((alias, canonical))
    return hits


def _judge_reply_side(text: str):
    """共享回复侧合并判定（reply-certainty-checker 的 judge_reply_side）：同一回复文本进程内只判一次。

    运行时插件模块名 = hermes_plugins.<slug>（连字符转下划线，
    见 hermes_cli/plugins.py _directory_module_name）；依次尝试两个命名空间。
    """
    for modname in ("hermes_plugins.reply_certainty_checker",
                    "plugins.reply_certainty_checker"):
        try:
            mod = sys.modules.get(modname) or _import_module(modname)
            return mod.judge_reply_side(text)
        except Exception as e:
            logger.debug("reply-side merge via %s unavailable: %s", modname, e)
    return None


def _judge_output_quality(text: str) -> Optional[dict[str, Any]]:
    """judge 判开放集称谓混用 + 生造压缩复合词；None=fail-open。

    与 certainty/boundary/宣告配对同文本合并判定（judge_reply_side 的
    naming_drift/jargon_coined 键）；合并通道不可用时回退本插件独立 judge。

    Contract:
      Preconditions: text 为非空 str
      Postconditions: 返回 {naming_drift, jargon_coined} 或 None；绝不 raise
    """
    if len(text) < 20:
        return None
    merged = _judge_reply_side(text)
    if merged is not None:
        return {"naming_drift": merged.get("naming_drift"),
                "jargon_coined": merged.get("jargon_coined")}
    result = llm_judge_multi(
        task="terminology_drift",
        system=_JUDGE_SYSTEM,
        text=text,
        keys=["naming_drift", "jargon_coined"],
    )
    return result


def _format_entry(entry: dict[str, Any]) -> str:
    """单条术语 → 注入行（note 是给人看的编辑注记，不进注入省预算）。

    Contract: Postconditions: 返回非空 str。
    """
    aliases = "/".join(str(a) for a in entry.get("aliases") or [])
    return f"- {entry['canonical']}（禁用：{aliases}）"


def _budgeted_terms(entries: list[dict[str, Any]]) -> list[str]:
    """预算内尽量多放术语行。Contract: Postconditions: 各行总长 ≤ _INJECT_BUDGET。"""
    pieces: list[str] = []
    used = len(_INJECT_HEAD)
    for entry in entries:
        piece = _format_entry(entry)
        if used + len(piece) + 1 > _INJECT_BUDGET:
            break
        pieces.append(piece)
        used += len(piece) + 1
    return pieces


_COINED_SYSTEM = (
    "你是用词审查员。下面这段 AI 回复被判定含有自造词。请逐字摘出其中的自造词："
    "把完整词组硬压成的含糊缩写或压缩复合词、自造的代号、未定义就使用的行业行话"
    "（如'判停双证''兜底线''五锚''打桩'）。不摘：代码标识符、文件路径、引号内的原文、"
    "通用中文词、已在本段定义清楚后继续使用的术语。只回答一个 JSON 对象，值为字符串数组："
    '{"coined_terms": ["自造词1", "自造词2"]}'
)
_COINED_TERMS_CAP = 24


def _standard_names(glossary: list[dict[str, Any]], ledger: list[str]) -> list[str]:
    """不算自造词的名称：术语表的规范名 + 本会话账本里已确立的用词（去重，保持先后）。

    Contract:
      Preconditions: glossary 条目含非空 canonical；ledger 为 list[str]
      Postconditions: 返回 list[str]；无副作用
    """
    names = [str(e.get("canonical")) for e in glossary if e.get("canonical")]
    names.extend(str(term) for term in ledger or [])
    return list(dict.fromkeys(names))


def _extract_coined_terms(text: str, allowed: Any = ()) -> list[str]:
    """取回判定命中的具体自造词；判定不可用 → 空列表。见 _extract_coined_terms_detail。"""
    return _extract_coined_terms_detail(text, allowed)[0]


def _extract_coined_terms_detail(text: str, allowed: Any = ()) -> tuple[list[str], bool]:
    """取回判定命中的具体自造词，并说明「取回的词是否全是标准名称」。

    allowed 是不算自造词的标准名称（见 _standard_names）：取回时告诉判定模型不摘，结果里再过滤一遍。

    Contract:
      Preconditions: text 为非空 str
      Postconditions: 返回 (去重后的自造词 list[str]（≤_COINED_TERMS_CAP，不含 allowed 里的名称）,
                      取回了词但全部是标准名称)；判定不可用或一个词都没取回 → ([], False)；绝不 raise
    """
    system = _COINED_SYSTEM
    allowed_names = [str(name) for name in allowed if name]
    if allowed_names:
        system += (
            "下面这些是术语表或本会话已确立的标准名称，即使没带定义也不要摘："
            + "、".join(allowed_names)
            + "。"
        )
    result = llm_judge_json(
        task="terminology_coined_terms",
        system=system,
        text=text,
        keys=["coined_terms"],
    )
    raw = [str(item).strip() for item in (result.get("coined_terms") or []) if str(item).strip()]
    seen: list[str] = []
    for term in dict.fromkeys(raw):
        if term not in allowed_names:
            seen.append(term)
    return seen[:_COINED_TERMS_CAP], bool(raw) and not seen


def _rescanned_coined_terms(text: str, known: list[str]) -> list[str]:
    """确定性扫描：已记录的自造词在本段回复里再次出现。

    Contract:
      Preconditions: text 为 str；known 为会话已记录的自造词列表
      Postconditions: 返回 known 中在 text 里出现的词（保持顺序）；无副作用
    """
    return [term for term in known if term and term in text]


def _coined_correction_line(terms: list[str]) -> str:
    """自造压缩复合词纠正行（点名具体词；语义独立便于单测）。

    Contract: Postconditions: 返回含「生造压缩复合词」与「完整形式」双要求 str。
    """
    named = "、".join(f"「{t}」" for t in terms)
    return (
        f"你之前的回复存在生造压缩复合词/未定义先行词：{named}。这些不是标准名称，"
        "禁再用；改用读者从字面能懂的标准说法。本轮起：首次使用的术语必须伴随一句定义"
        "或完整形式，禁把完整词组压成读者无法自解释的缩写。"
    )


def _injection_empty(
    entries: list[dict[str, Any]],
    drifts: list[tuple[str, str]],
    open_drift: bool,
    ledger: Optional[list[str]],
    coined_drift: bool,
) -> bool:
    """五态皆空判定（供 build_injection 空态早退，独立成函数降圈复杂度）。

    Contract: Postconditions: 返回 bool，无副作用。
    """
    return not (
        entries or drifts or open_drift or ledger or coined_drift
    )


def _drift_line(
    drifts: list[tuple[str, str]], open_drift: bool
) -> Optional[str]:
    """称谓漂移纠正行（具体对照对优先；无具体对时泛化行）。

    Contract: Postconditions: 无漂移输入返回 None；否则返回非空 str。
    """
    if drifts:
        detail = "；".join(f"「{a}」→ 用「{c}」" for a, c in drifts[:5])
        return f"你上一条回复称谓漂移：{detail}。本轮起统一用规范写法。"
    if open_drift:
        return "你上一条回复存在同一概念混用不同称谓/词形。本轮统一用词，同一概念前后同一写法。"
    return None


def build_injection(
    entries: list[dict[str, Any]],
    drifts: list[tuple[str, str]],
    open_drift: bool,
    ledger: Optional[list[str]] = None,
    coined_drift: bool = False,
    compact: bool = False,
    coined_terms: Optional[list[str]] = None,
) -> Optional[str]:
    """组装注入文本：术语表（预算内）+ 漂移纠正行 + 会话账本行 + 语体纪律行。

    compact=True 为轻锚形态：仅规范词表（无别名映射）——注入块随历史回放
    （api_content sidecar），稳态轮历史里已有全量 alias→canonical 映射，无
    需重复；存在漂移纠偏需求时由调用方传 compact=False 回升全量。

    coined_drift=True 时追加输出语体纠正行（生造压缩复合词/未定义先行词禁令）。

    Contract:
      Preconditions: entries/drifts 为上序产物；open_drift/coined_drift 为 bool；
                      ledger 为账本
      Postconditions: 五态皆空 → None；否则返回非空 str；compact 形态总长
                      不超全量形态的 1/2（轻锚必须真轻）
    """
    if _injection_empty(entries, drifts, open_drift, ledger, coined_drift):
        return None
    if compact and entries and not drifts:
        body = "、".join(e["canonical"] for e in entries)
        lines = [_INJECT_HEAD_COMPACT + body]
    else:
        lines = [_INJECT_HEAD] + _budgeted_terms(entries)
    drift_line = _drift_line(drifts, open_drift)
    if drift_line:
        lines.append(drift_line)
    if coined_drift:
        lines.append(_coined_correction_line(coined_terms or []))
    ledger_text = _ledger_line(ledger or [])
    if ledger_text:
        lines.append(ledger_text)
    return "\n".join(lines)


def _collect_reply(response_text: str, sid: str, st: dict[str, Any]) -> None:
    """别名检测 + 自造词检测 + 会话用词账本记账 → 写会话状态。

    命中自造词的那一轮不入账本：账本会把本轮抽取的词锁成「已确立用词」，
    自造词一旦入账，下一轮就被当作规范写法沿用。

    Contract: Postconditions: 绝不 raise。
    """
    glossary = _load_glossary()
    drifts = detect_alias_drift(response_text, glossary)
    if drifts:
        st["pending_drifts"] = drifts
        logger.info("terminology-guard: 别名漂移已标记（下轮注入纠正）: %s", drifts)
    coined: list[str] = []
    coined_reported = False
    if int(st.get("judge_calls", 0)) < _MAX_JUDGE_CALLS:
        st["judge_calls"] = int(st.get("judge_calls", 0)) + 1
        judged = _judge_output_quality(response_text)
        if judged is not None:
            if judged.get("naming_drift"):
                st.setdefault("pending_flags", []).append("naming_drift")
                st["open_drift"] = True
                logger.info("terminology-guard: 开放集称谓漂移已标记（下轮注入纠正）")
            if judged.get("jargon_coined"):
                # 术语表的规范名、账本里已确立的用词是标准名称：判定模型报了、取回的又全是标准名称，才算误报；
                # 取不到具体词时问题可能仍在，照旧提醒（只是点不出名字）
                coined, all_standard = _extract_coined_terms_detail(
                    response_text, _standard_names(glossary, list(st.get("ledger") or []))
                )
                if not all_standard:
                    coined_reported = True
                    st.setdefault("pending_flags", []).append("jargon_coined")
                    logger.info(
                        "terminology-guard: 生造压缩复合词已标记（下轮注入点名纠正）: %s", coined
                    )
    known: list[str] = list(st.get("coined_terms") or [])
    repeated = _rescanned_coined_terms(response_text, known)
    if repeated:
        logger.warning("terminology-guard: 已点名的自造词再次出现: %s", repeated)
    # 纠正行只点名这一轮回复里真正出现的词：本轮新取回的 + 旧词里本轮又出现的
    offenders = list(dict.fromkeys(coined + repeated))
    if coined_reported or offenders:
        st["coined_drift"] = True
        st["coined_offenders"] = offenders
    if coined:
        for term in coined:
            if term not in known:
                known.append(term)
        st["coined_terms"] = known[-_COINED_TERMS_CAP:]
    if st.get("coined_drift"):
        return
    _update_ledger(response_text, sid, st)


_LEDGER_SYSTEM = (
    "你是会话用词审查员。从下面这段 AI 回复中抽取'本会话确立的关键用词'——"
    "领域术语、组件名、操作名、指标名等会贯穿后续对话的名词。忽略：代词、"
    "通用词（问题/系统/数据/文件）、代码标识符、只出现一次的临时引用。"
    "只回答一个 JSON 对象，含全部键，值为字符串数组："
    '{"key_terms": ["术语1", "术语2"]}'
)
_LEDGER_CAP = 24
_LEDGER_BUDGET = 300


def _update_ledger(response_text: str, sid: str, st: dict[str, Any]) -> None:
    """抽取本轮关键用词 → 并入会话账本（首见即锁，上限截断）→ 毕业检查。

    L2 会话用词账本：开放集漂移的根治件——会话内首次用词即成为契约，
    每轮注入「已确立用词」，把开放集问题在会话内转化为封闭集。
    跨会话出现记录（_consolidate）：词 → 出现过的会话，持久化供人工审阅；

    Contract:
      Preconditions: response_text 为 str；sid 为会话 id；st 为会话状态 dict
      Postconditions: st["ledger"] 为 list[str] 且长度 ≤ _LEDGER_CAP；绝不 raise
    """
    if len(response_text) < 40:
        return
    result = llm_judge_json(
        task="terminology_ledger",
        system=_LEDGER_SYSTEM,
        text=response_text,
        keys=["key_terms"],
    )
    fresh = result.get("key_terms") or []
    if not fresh:
        return
    # 账本只锁开放集新词：术语表已覆盖的词（规范词与别名）不入账——否则
    # 「名单筛查（禁用：名单扫描）」与「已确立用词：名单扫描」会在同一
    # 注入块内自相矛盾。出现记录（_consolidate）消费同一 fresh，一并净化
    covered = {e["canonical"] for e in _load_glossary()}
    for e in _load_glossary():
        covered.update(str(a) for a in e.get("aliases") or [])
    fresh = [t for t in fresh if t not in covered]
    if not fresh:
        return
    ledger: list[str] = list(st.get("ledger") or [])
    for term in fresh:
        if term not in ledger:
            ledger.append(term)
    st["ledger"] = ledger[:_LEDGER_CAP]
    _consolidate(fresh, sid)


# 术语出现记录 terminology_consolidated.json（JSON，机器状态高频读写）；
# candidates 段（词 → {sessions: [sid], last_seen: 日期}）进程重启不丢，
# 仅供人工审阅哪些词值得登记进 terminology.yaml，不参与注入；
# last_seen 超 30 天视为陈旧，不再累计（老化衰减）。
# 存储用 JSON 而非 YAML：此文件是机器维护的高频读写状态（每轮回复记账），
# ruamel pure-Python 解析 333KB 实测 13.7s、dump 4.6s——多会话 flock 排队
# 分钟级冻结；stdlib json 同数据解析 0.007s（1953 倍）。YAML round-trip
# 能力（注释/引号保留）对机器状态无意义。
_CONSOLIDATED_FILE = "terminology_consolidated.json"
# candidates 有界化：超限时按（会话数, last_seen）淘汰最不活跃者。
# 无上限时实测增长到 18484 条/2.2MB，单次全量解析 8.27s，
# 注入钩子（每次 API 调用）被拖到 30s 超时。
_CANDIDATES_MAX = 2000
_CANDIDATE_STALE_DAYS = 30

# 进程内解析缓存（mtime+size 键）：记账路径读文件，全量解析秒级时必须缓存；
_RAW_CACHE: dict[str, Any] = {"key": None, "raw": None}


def _consolidated_path() -> Any:
    from hermes_constants import get_hermes_home

    return get_hermes_home() / _CONSOLIDATED_FILE


def _load_consolidated_raw(cached: bool = False) -> dict[str, Any]:
    """读术语出现记录 raw（terms 段不再写入, candidates=出现计数）；文件不
    存在则建骨架。IO/解析异常向上抛，由调用方 fail-open。

    cached=True 走进程内缓存（mtime+size 键）：注入路径每 API 调用都读，
    全量解析秒级，必须缓存；记账路径（_consolidate）要读最新，禁用缓存。

    Contract:
      Postconditions: 返回 dict 含 terms/candidates 键；cached=True 命中缓存
                      时返回共享对象，调用方不得原地修改
    """
    path = _consolidated_path()
    legacy = path.with_name("terminology_consolidated.yaml")
    if not path.exists():
        if legacy.exists():
            # 旧 YAML 一次性迁移：ruamel 慢解析只付最后一次；迁移后旧文件
            # 改名 .migrated 留证（未运行新代码的旧进程仍写旧名，其记账
            # 自然失效，候选计数由 admission 重新积累）。
            raw_legacy = _yaml_safe_load(legacy.read_text(encoding="utf-8-sig")) or {}
            if not isinstance(raw_legacy, dict):
                raw_legacy = {}
            raw_legacy.setdefault("terms", [])
            raw_legacy.setdefault("candidates", {})
            _save_consolidated_raw(raw_legacy)
            os.replace(legacy, legacy.with_name(legacy.name + ".migrated"))
            return raw_legacy
        _write_skeleton(path)
    stat = path.stat()
    key: tuple[int, int] = (stat.st_mtime_ns, stat.st_size)
    if cached and _RAW_CACHE["key"] == key and _RAW_CACHE["raw"] is not None:
        return _RAW_CACHE["raw"]
    text = path.read_text(encoding="utf-8-sig")
    try:
        raw: dict[str, Any] = json.loads(text) or {}
    except Exception as exc:
        # 损坏自愈：撕裂/半写文件会使所有进程读路径永久失败（记账 fail-open
        # → 淘汰永不执行 → 膨胀与损坏互锁）。改名留证后重建骨架，terms 丢失
        # 由 admission 重新积累，代价远低于注入钩子反复解析损坏文件直至超时。
        import time as _time_mod

        corrupt = path.with_name(
            f"{path.name}.corrupt-{_time_mod.strftime('%Y%m%d-%H%M%S')}"
        )
        os.replace(path, corrupt)
        _write_skeleton(path)
        logger.warning(
            "terminology-guard: 固化词典损坏已隔离重建 (%s → %s): %s",
            path.name, corrupt.name, exc, exc_info=True,
        )
        raw = {}
    if "terms" not in raw:
        raw["terms"] = []
    if "candidates" not in raw:
        raw["candidates"] = {}
    if cached:
        _RAW_CACHE.update(key=key, raw=raw)
    return raw


def _write_skeleton(path: Any) -> None:
    """重建固化词典骨架（损坏自愈路径专用，与文件不存在时同构）。"""
    path.write_text(
        json.dumps(
            {
                "_doc": (
                    "术语出现记录（terminology-guard，自动维护，仅供人工审阅）。"
                    "candidates 段记录每个词出现于哪些会话（sessions/last_seen）；"
                    "机器不据此认定任何词为规范词，本文件不参与注入。"
                    "规范词由人工登记在 terminology.yaml。删文件=清空出现记录。"
                ),
                "terms": [],
                "candidates": {},
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )


def _save_consolidated_raw(raw: dict[str, Any]) -> None:
    """固化词典整体落盘（临时文件+原子替换：多会话并发写不撕裂）。

    Contract: Postconditions: 文件与 raw 一致且任意时刻可完整解析；异常上抛。"""
    path = _consolidated_path()
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    os.replace(tmp, path)


def _evict_candidates(candidates: dict[str, Any]) -> dict[str, Any]:
    """candidates 超限淘汰：按（会话数, last_seen）升序丢最不活跃者。

    Contract:
      Preconditions: candidates 值为 {sessions: list, last_seen: str} 形态
      Postconditions: 返回条目数 ≤ _CANDIDATES_MAX 的新 dict；入参不变
    """
    if len(candidates) <= _CANDIDATES_MAX:
        return candidates

    def _rank(item: tuple[str, Any]) -> tuple[int, str]:
        rec = item[1] if isinstance(item[1], dict) else {}
        return (len(rec.get("sessions") or []), str(rec.get("last_seen") or ""))

    ranked = sorted(candidates.items(), key=_rank, reverse=True)
    return dict(ranked[:_CANDIDATES_MAX])


def _is_stale(last_seen: str, today: str) -> bool:
    """候选老化判定：last_seen 距 today 超 _CANDIDATE_STALE_DAYS 天。

    Contract:
      Preconditions: 两参均为 YYYY-MM-DD
      Postconditions: 超期返回 True；解析失败按未老化（保守，不丢计数）
    """
    from datetime import date

    try:
        delta = date.fromisoformat(today) - date.fromisoformat(last_seen)
    except ValueError:
        return False
    return abs(delta.days) > _CANDIDATE_STALE_DAYS


def _consolidate(fresh: list[str], sid: str) -> None:
    """跨会话出现记录：词 → 会话集合累积（持久化），供人工审阅。

    这里只记账，不把任何词自动认定为规范词：回复里的词由模型自己选，模型
    自造的词同样会被抽取，自动晋升等于把自造词写成全局规范。规范词只来自
    人工登记的 terminology.yaml。

    Contract:
      Preconditions: fresh 为本轮抽取词列表；sid 为会话 id
      Postconditions: 出现记录落盘；任何异常仅记日志，绝不 raise
    """
    if not sid:
        return
    try:
        import time as _time

        today = _time.strftime("%Y-%m-%d")
        # 跨进程互斥：多会话并发对同一文件做读改写，无锁会交错撕裂
        # （实测产生孤儿半行使全文件不可解析）。锁文件独立于数据文件。
        lock_path = _consolidated_path().with_name(
            _consolidated_path().name + ".lock"
        )
        import fcntl  # POSIX-only: delayed so the plugin loads on Windows; flock paths are Unix-only by design

        with open(lock_path, "a", encoding="utf-8") as _lk:
            fcntl.flock(_lk, fcntl.LOCK_EX)
            raw = _load_consolidated_raw()
            candidates: dict[str, Any] = raw.get("candidates") or {}
            for term in fresh:
                rec = candidates.get(term) or {}
                last_seen = str(rec.get("last_seen") or "")
                if last_seen and _is_stale(last_seen, today):
                    continue
                sessions = [s for s in (rec.get("sessions") or []) if s != sid]
                sessions.append(sid)
                if len(sessions) > 8:
                    # 出现记录只需保留最近几个会话；无界累积是膨胀主因之一
                    # （实测 27,570 行 sessions 归属行）。
                    sessions = sessions[-8:]
                rec["sessions"] = sessions
                rec["last_seen"] = today
                candidates[term] = rec
            raw["candidates"] = _evict_candidates(candidates)
            _save_consolidated_raw(raw)
    except Exception as exc:
        logger.warning(
            "terminology-guard: 固化词典写入失败（fail-open）: %s", exc, exc_info=True
        )


def _coined_ban_line(terms: list[str]) -> str:
    """已判定的自造词 → 常驻禁用行。

    Contract: Postconditions: terms 非空时返回非空 str。
    """
    return (
        "本会话已判定的自造词（非标准名称，禁再用，改用字面能懂的标准说法）："
        + "、".join(f"「{t}」" for t in terms)
    )


def _join_lines(*parts: Optional[str]) -> Optional[str]:
    """按顺序拼接非空注入行。

    Contract: Postconditions: 全空 → None；否则返回换行连接的 str。
    """
    lines = [p for p in parts if p]
    return "\n".join(lines) if lines else None


def _ledger_line(ledger: list[str]) -> Optional[str]:
    """账本 → 注入行（300 字符预算；空账本 → None）。

    Contract:
      Postconditions: 返回 None 或非空 str；行长 ≤ _LEDGER_BUDGET + 表头
    """
    if not ledger:
        return None
    head = "本会话已确立用词（首次使用即锁，后文同一概念一律沿用该写法，禁同义改写）："
    used = len(head)
    kept: list[str] = []
    for term in ledger:
        if used + len(term) + 3 > _LEDGER_BUDGET + len(head):
            break
        kept.append(term)
        used += len(term) + 3
    if not kept:
        return None
    return head + "、".join(kept)


# 子代理/批处理无术语锚定消费面（无用户可见长会话），规范段跳过
_EXCLUDED_PLATFORMS = {"subagent", "batch"}


def _consistency_section(session_info: Mapping[str, Any]) -> str:
    """渲染用词一致性规范段（subagent/batch 无术语需求，返回空被 core 跳过）。

    Contract:
      Postconditions: 主会话返回 _CONSISTENCY_RULE 原文；排除平台返回 ""
    """
    if str(session_info.get("platform") or "") in _EXCLUDED_PLATFORMS:
        return ""
    return _CONSISTENCY_RULE


def register(ctx: Any) -> None:
    """注册 transform_llm_output（检测+记账）与 pre_llm_call（每轮注入）。

    Contract:
      Postconditions: 两钩子已注册；钩子内部异常不外泄（fail-open）
    """

    def check_reply(
        response_text: str, session_id: Optional[str] = None, **kwargs: Any
    ) -> Optional[str]:
        """检测 → 记状态供下轮注入；用户可见回复零改动。

        Contract:
          Postconditions: 恒返回 None；异常不外泄
        """
        if _plugin_disabled():
            return None
        try:
            sid = session_id or ""
            _collect_reply(response_text or "", sid, _state(sid))
            return None
        except Exception as exc:  # fail-open
            logger.warning("terminology-guard check failed: %s", exc, exc_info=True)
            return None

    def inject_terminology(**kwargs: Any) -> Optional[dict[str, Any]]:
        """每轮注入术语表锚定 + 消费上轮漂移标记。

        Contract:
          Postconditions: 返回 None 或 {"context": str}；漂移标记注入一次即消费
        """
        if _plugin_disabled():
            return None
        try:
            sid = kwargs.get("session_id") or ""
            st = _state(sid)
            drifts = st.pop("pending_drifts", []) or []
            open_drift = bool(st.pop("open_drift", False))
            coined_drift = bool(st.pop("coined_drift", False))
            ledger = st.get("ledger") or []
            # 阶梯注入：首轮全量（教别名→规范映射），稳态轻锚（历史已含全量
            # 块，仅重锚规范词表）；检测到漂移时回升全量纠偏
            compact = not (
                kwargs.get("is_first_turn") or drifts or open_drift or coined_drift
            )
            # 纠正行只点名本轮真正出现的自造词（coined_offenders）；没命中时的禁用清单仍列全部已记录的词
            text = build_injection(
                _load_glossary(),
                drifts,
                open_drift,
                ledger,
                coined_drift=coined_drift,
                compact=compact,
                coined_terms=(st.pop("coined_offenders", None) or st.get("coined_terms") or [])
                if coined_drift
                else [],
            )
            if st.get("coined_terms") and not coined_drift:
                text = _join_lines(text, _coined_ban_line(st["coined_terms"]))
            return {"context": text} if text else None
        except Exception as exc:  # fail-open
            logger.warning("terminology-guard inject failed: %s", exc, exc_info=True)
            return None

    ctx.register_hook("transform_llm_output", check_reply)
    ctx.register_hook("pre_llm_call", inject_terminology)
    ctx.register_system_prompt_section("terminology_consistency", _consistency_section)
    logger.info("terminology-guard: 注入层 + 规范层（system prompt 稳定段）双注册")
