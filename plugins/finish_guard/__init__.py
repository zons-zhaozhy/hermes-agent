"""
收尾守卫插件（finish_guard v2）
==============================

用户 0830 拍板「不做完不停手」；0831 根因调查发现 v1 无效且双重死亡：
1) transform_llm_output 只能替换返回给用户的文本（契约见 hermes_cli/plugins.py
   VALID_HOOKS 注释），不存在「触发重做」通道；
2) v1 回调签名 (output, **kwargs) 与核心实际 payload 键 response_text 不符
   （agent/turn_finalizer.py:615），TypeError 被核心 try/except 吞——v1 从未生效。

v2 改用真实有效通道，三层：
  L1 pre_tool_call: 拦截 clarify 工具调用——问题命中「要不要继续/做吗」类请示
     且不属合法豁免（不可逆/方向性决策/凭据）时返回 {"action":"block"}，
     模型收到 block 消息被迫自行决断继续。核心对 pre_tool_call 超时也 fail-closed。
  L2 pre_verify: 本回合改过文件且最终回复尾部为请示式收尾时返回
     {"action":"continue"}——核心注入 synthetic nudge 强制续跑
     （conversation_loop.py pre_verify 段，get_pre_verify_continue_message 消费）。
  L3 transform_llm_output(response_text=...): 前两层未覆盖场景只记录 WARNING
     诊断；恒返回 None，不把守卫指令追加到用户答案（签名与核心 payload 键对齐）。

合法豁免（不拦）：拍板/授权/凭据/付费/不可逆删除清空覆盖/生产环境/
方向性选型/需求歧义澄清（requirement_interview 的「必须先确认：」前缀在此豁免）。

授权范围闸门（A6 落地）：三层消息一律先划范围——当轮授权范围 = 用户当轮原话里
明确要求产出的东西（含其伴生产物）；分析/设计/评审/调研/可行性论证类请求不等于
建造授权。范围边界与 scope_gate 机械闸门对齐：越权新增=新能力面（新应用/新依赖/
新开目录树）；既有目录树内为执行当轮任务（含顺带缺陷修复）新增的伴生文件（测试/
配置/脚本/模块）属当轮任务一部分，不属越权。收尾里宣布过的「下一步」不因被写下
就成为欠下的工作，它同样要过这一关：不在范围内的正确动作是撤回该宣布并列为
「必须先确认：」项，禁以「可逆」为由执行它（实测缺口：该维缺失曾使 agent 把
「论证可行性」的下一步当成建造授权，越权新建应用骨架）。
"""

import json
import logging
import re  # re-ok: 中文句式模糊匹配（问句/宣言/豁免词）无 str 等价
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Any, Optional

from plugins._message_intent import turn_is_machine

logger = logging.getLogger(__name__)

# 请示式句式（出现即命中）
_ASK_RE = re.compile(
    r"(要做吗|现在做吗|需要我继续吗|要不要我|是否继续|继续吗[？?]|要继续吗"
    r"|还是等|再说[？?]|现在建吗|做的话我|要不要|需不需要|是否需要"
    r"|请确认[一下]?|需要你[^。，\n]{0,20}做)"
)

# 合法请示豁免：不可逆操作 + 方向性决策 + 需求歧义澄清（不拦）
_LEGIT_ASK_RE = re.compile(
    r"(拍板|授权|密码|凭据|付费|购买|公开发布|上传对外"
    r"|删除|删掉|清空|覆盖|格式化|不可逆|生产库|生产环境"
    r"|选哪个|方案[AB12]?还是|还是方案|你决定|请你定"
    r"|歧义|必须先确认|需要你确认|待确认)"
)

# 宣言式假继续（0902 实测穿透）：陈述句宣布继续/下一批但随即停轮。
# 判定只看「尾部命中计划句式 + 回合结束」，不看本回合 tool 调用数——
# 做了部分工作后宣言继续再停轮，同样是失效（用户 0902 拍板修正）。
_DECLARE_RE = re.compile(
    r"(继续|接下来|下一批|开始.{0,8}批|下一步|随后就|稍后|待续|进行中)"
)
# 完成态豁免：任务真完成后的收尾陈述（「下一步如需…」类边界话术）不拦
_DONE_RE = re.compile(
    r"(全部完成|已全部完成|已完成|完成完毕|收官|清零|收工|告一段落|全部推送"
    r"|待拍板|需要你拍板|必须先确认|需要你确认|等你确认|如需|若需|除非另有|另行指示)"
)


def _is_false_continue(text: str) -> bool:
    """Contract: Preconditions: text 为 str（可空）；Postconditions: 存在任一
    非否定型宣言命中、且不命中完成态/合法请示豁免时返回 True。

    完成态豁免规则：完成词与继续宣言并存时（批间汇报「X已清零，继续Y」），
    只有完成词出现在宣言**之后**（真终态收尾）才放行；宣言在前=还有
    未做之事=拦。否定型引用（「无宣布而未做的『下一步』」类边界陈述）
    跳过不计入宣言。"""
    if not text:
        return False
    if _LEGIT_ASK_RE.search(text):  # re-ok: 中文句式模糊匹配无str等价
        return False
    for m in _DECLARE_RE.finditer(text):  # re-ok: 同上
        window = text[max(0, m.start() - 13):m.end()]
        if _NEG_DECLARE_RE.search(window):  # re-ok: 同上
            continue  # 否定型引用=边界陈述，非继续宣言
        done = _DONE_RE.search(text)  # re-ok: 同上
        if done and done.start() > m.start():
            return False  # 完成词在宣言后=终态收尾，放行
        return True  # 无完成词或完成词在宣言前=批间汇报，拦
    return False


# pre_verify 单回合最多强制续跑次数（防请示/续跑死循环，量级对齐核心 max nudges）
_MAX_PRE_VERIFY_NUDGES = 3

# ReadThinkGate 交接给用户的授权请求，在回复里的转达话术。意图门禁在第一次拒绝写入时
# 就置位「等用户授权」，而模型可以不转达请求、写一句「已处理完，下一步接着做」直接
# 收尾——收尾检查若只见状态就放行，全部续跑判定都不会执行（2026-12-23 13:27 实测）。
_AUTH_HANDOFF_WORDS = (
    "必须先确认", "需要你确认", "需要用户确认", "等你确认", "待拍板", "需要你拍板",
    "请你定", "由你决定", "授权",
)


# ── 中途停轮判定（2026-12-23 用户主诉「事情还没做完就停下来」；state.db 全量实测
# 12-16 至 12-23 共 165 次催促、107 条停轮前回复归因）：现行判定只看末 200 字
# （_tail_text），而门禁自要求的「依据/反证/未验证」结尾段恰好占住尾部，正文里的
# 「我按序继续推进」「下一轮继续」永不入判定；且 _LEGIT_ASK_RE 的裸词（覆盖/删除/
# 清空）在全文任意位置命中即整条放行——107 条里 82 条被「测试覆盖」类普通叙述
# 直接豁免。判定面改为：正文（剥离「依据/未验证/归约记录」结尾行）查继续宣言，
# 全文查等待话术；合法停轮豁免收窄为真拍板语境。正则例外同 _is_false_continue。──
_MIDWAY_FOOTER_PREFIXES = ("依据", "未验证", "归约记录")
_MIDWAY_DECISION_WAIT_WORDS = (
    "必须先确认", "需要你确认", "等你确认", "待拍板", "需要你拍板", "等你拍板",
    "请你定", "由你决定", "付费", "凭据", "花钱", "密码",
)
_MIDWAY_DONE_WORDS = (
    "全部完成", "已全部完成", "全部推送", "收官", "清零", "收工", "告一段落",
    "全部搞完", "都已完成", "已交付", "全部落地", "到此收口", "没有需要重跑",
    "本轮到此", "零未完成",
)
_MIDWAY_CONT_LEADS = ("继续", "接着", "随后就", "马上就", "逐个", "逐一", "按序")
_MIDWAY_CONT_VERBS = (
    "推进", "做", "干", "啃", "处理", "修", "补", "跑", "验证", "提交", "测",
    "往下", "执行", "跟进", "搞", "收", "摘", "盯",
)
_MIDWAY_NEXT_HEADS = ("下一轮", "下一回合", "下一批", "下一块", "下一件", "下轮", "稍后", "随后", "下一步")
_MIDWAY_NEXT_VERBS = ("继续", "接着", "做", "处理", "推进", "按", "盯", "摘")
_MIDWAY_WAIT_PHRASES = (
    "仍在跑", "还在跑", "仍在后台", "还在后台", "后台全量", "后台检查", "后台构建",
    "后台跑", "后台批", "结束时会通知", "结束时会自动通知", "退出会通知", "退出时会通知",
    "退出时通知", "退出时自动通知", "监控挂", "观察进程", "结果一到", "出结果后",
    "出结果就", "通知到达",
)
_MIDWAY_WAIT_AFTER_EQ = ("跑完", "结束", "回来", "送达", "空出来", "提交")
_MIDWAY_NEG_BEFORE = ("不", "无法", "没能", "没", "暂停", "停止", "终止", "别", "勿", "难以", "不能", "无")
_MIDWAY_NEG_AFTER_START = ("需要", "要等", "前提", "取决于", "才能", "方可", "等它", "等这", "的话", "前不能")
# 回复自述「还有没做完的事」的话术。现有判定只认「继续/下一步」宣言，而停轮前回复
# 常常只在正文或结尾段写一句「第 2 项还没开始」「还没完成的：六条」就收尾
# （2026-12-23 13:49 / 14:00 实测，用户各催一次「继续」）。
_UNDONE_WORK_WORDS = ("还没完成", "还没完", "尚未完成", "还没开始", "没做完", "未完成")


def _find_all(hay: str, needle: str):
    """全部出现位置（str.find 循环，替代 re.finditer）。"""
    i = hay.find(needle)
    while i != -1:
        yield i
        i = hay.find(needle, i + len(needle))


def _midway_decision_wait(text: str) -> bool:
    return any(w in text for w in _MIDWAY_DECISION_WAIT_WORDS)


def _strip_gate_footer(text: str) -> str:
    kept = []
    for line in text.splitlines():
        stripped = line.lstrip(" \t#>*-")
        if stripped.startswith(_MIDWAY_FOOTER_PREFIXES):
            rest = stripped.lstrip("依据未验证归约记录 ")
            if not rest or rest[0] in "：:[（(":
                continue
        kept.append(line)
    return "\n".join(kept)


def _midway_cont_hits(body: str) -> list[tuple[int, int]]:
    """(start, end)：非否定的继续宣言命中区间。"""
    hits = []
    for lead in _MIDWAY_CONT_LEADS:
        for i in _find_all(body, lead):
            j = i + len(lead)
            verb_end = next(
                (j + len(v) for v in _MIDWAY_CONT_VERBS if body.startswith(v, j)), None
            )
            if verb_end is None:
                continue
            if any(w in body[max(0, i - 2):i] for w in _MIDWAY_NEG_BEFORE):
                continue  # 否定型引用（不再继续/无法接着）
            after = body[verb_end:verb_end + 14]
            if any(after.startswith(w) for w in _MIDWAY_NEG_AFTER_START):
                continue  # 条件式（需要/等…才）
            hits.append((i, verb_end))
    return hits


def _midway_wait_hits(text: str) -> list[tuple[int, int]]:
    hits = []
    for phrase in _MIDWAY_WAIT_PHRASES:
        for i in _find_all(text, phrase):
            hits.append((i, i + len(phrase)))
    for w in _MIDWAY_WAIT_AFTER_EQ:  # 「等X跑完/结束/回来/空出来/提交」
        for i in _find_all(text, w):
            lo = text.rfind("等", max(0, i - 14), i)
            if lo != -1:
                hits.append((lo, i + len(w)))
    return hits


def _is_midway_stop(text: str) -> bool:
    """Contract: Preconditions: text 为本回合完整回复（可空）；Postconditions:
    命中任一非否定的继续宣言/等待话术、且不命中真拍板语境或完成态收尾时 True。

    完成态豁免与 _is_false_continue 同规：完成词出现在最后一个命中之后才放行
    （真终态收尾）；拍板语境豁免只用显式请示词组，普通词汇（覆盖/删除）不再
    否决整条回复。"""
    if not text:
        return False
    if _midway_decision_wait(text):
        return False
    body = _strip_gate_footer(text)
    hits = _midway_cont_hits(body)
    for head in _MIDWAY_NEXT_HEADS:
        for i in _find_all(body, head):
            window = body[i + len(head):i + len(head) + 16]
            if any(v in window for v in _MIDWAY_NEXT_VERBS):
                hits.append((i, i + len(head) + 16))
    hits += _midway_wait_hits(text)
    if not hits:
        return False
    last = max(end for _, end in hits)
    return not any(w in text[last:] for w in _MIDWAY_DONE_WORDS)


def _declares_undone_work(text: str) -> bool:
    """Contract: Preconditions: text 为本回合完整回复（可空）；Postconditions:
    回复自己写明还有没做完/没开始的事、且不在请用户拍板时 True。"""
    if not text or _midway_decision_wait(text):
        return False
    return any(w in text for w in _UNDONE_WORK_WORDS)


def _undone_work_nudge(attempt: int) -> dict:
    return {
        "action": "continue",
        "message": (
            "[finish_guard] 这条回复自己写明还有事情没做完（「还没完成／还没开始」），"
            "却就此停轮。逐件处理你列出的未完成项：现在能做的接着做；确实做不了的，"
            "写明卡在哪（等谁、等什么，或属于花钱/对外/不可逆/凭据哪一类），需要用户"
            "定的用 clarify 选项工具问。全部做完、或每一件都写明了卡点之后才可以停轮"
            f"（attempt={attempt}）。"
        ),
    }


def _live_background_processes(owner: str) -> list[str]:
    """本会话仍在跑的后台进程清单（terminal_backends 的崩溃恢复检查点）。

    Contract:
      Preconditions: owner 为会话 id（local-… 或 task id，空串返回空）；
      Postconditions: 逐一核对 <HERMES_HOME>/processes.json 里 owner_task_id
      等于 owner 的条目并返回其 session_id 列表；文件缺失/损坏/读失败一律
      返回空（fail-open，不影响其他判定的执法）。"""
    if not owner:
        return []
    try:
        from hermes_constants import get_hermes_home
        from pathlib import Path

        path = Path(get_hermes_home()) / "processes.json"
        entries = json.loads(path.read_text(encoding="utf-8-sig"))
        return [
            str(e.get("session_id") or "")
            for e in entries
            if isinstance(e, dict) and str(e.get("owner_task_id") or "") == owner
            and not e.get("deferred_by_user")
        ]
    except Exception:
        return []


def _background_wait_nudge(processes: list[str]) -> dict:
    return {
        "action": "continue",
        "message": (
            "[finish_guard] 本会话还有后台进程在跑（"
            f"{', '.join(processes)}）。收轮前必须先 process_manage(action=\"list\") "
            "确认它们仍在跑：仍在跑的用 process_manage(action=\"wait\", session_id=…, "
            "timeout=600) 原地等待并在本回合内消费结果；等待间隙把手上其它能推进的"
            "活先做掉。只有用户明确叫停、或结果确实不影响本轮交付时才允许收轮，"
            "且须在回复里引用用户原话或写明原因。"
        ),
    }


def _midway_stop_nudge(attempt: int) -> dict:
    return {
        "action": "continue",
        "message": (
            "[finish_guard] 这条回复宣告了「继续/接着/等后台出结果」却停轮收尾——"
            "事情没做完不许停。撤回收尾声明，立即执行你宣布的事：把剩余步骤做完、"
            "或原地等待你等待的那个结果并消费它，拿真实结果收尾。真须用户决定的"
            "事项（花钱/对外/不可逆/凭据）用 clarify 选项工具停下请示，不空转；"
            f"若任务确已全部完成，在回复里给出完成证据后可以停轮（attempt={attempt}）。"
        ),
    }


def _swallowed_auth_handoff_nudge(attempt: int) -> dict:
    return {
        "action": "continue",
        "message": (
            "[finish_guard] 意图门禁拦下了一次写入并在等用户授权，但这条回复没有把授权"
            "请求交给用户，也没有说明那一步没有执行。二选一后继续：①需要这次写入的，"
            "马上用 clarify 工具问用户一次，选项放「授权修改并执行」和「只读继续」；"
            "②不需要的，在回复里如实写明哪一步被拦下没有做，并把手上不涉及写入的活"
            f"继续做掉。禁止把被拦下的操作写成已完成（attempt={attempt}）。"
        ),
    }


# ── 末屏结果：门禁要求的材料（证据/边界/五行/归约记录）排在结论之后，长回复的结论
# 被顶出一屏，用户在终端最后一屏只看到边界清单（2026-12-05 用户原话「无法在最后
# 一屏内看到之前处理任务的最终情况」；state.db 近两天 1111 条回合最终回复里末屏
# 可见结论的仅 59 条）。一屏按非空行计，取保守值。──
_LAST_SCREEN_LINES = 30
_FINAL_RESULT_PREFIX = "最终结果"


def _is_final_result_line(line: str) -> bool:
    """Contract: Postconditions: 去掉行首的标题/加粗/列表符号后以「最终结果」开头即 True。"""
    return line.lstrip(" \t#>*-").startswith(_FINAL_RESULT_PREFIX)


def _last_screen_nudge(final_response: str, attempt: int) -> dict:
    """Contract: Preconditions: final_response 为本回合完整回复文本；
    Postconditions: 非空行数超过 _LAST_SCREEN_LINES 且末屏内无「最终结果」行时返回
    强制续跑指令，否则返回 {}。只看末屏：结论写在开头、后面跟一屏门禁材料同样命中。"""
    lines = [line for line in (final_response or "").splitlines() if line.strip()]
    if len(lines) <= _LAST_SCREEN_LINES:
        return {}
    if any(_is_final_result_line(line) for line in lines[-_LAST_SCREEN_LINES:]):
        return {}
    logger.warning(
        "finish_guard: 回复 %d 行而末屏无「最终结果」块（attempt=%d），强制在末尾补述",
        len(lines), attempt,
    )
    return {
        "action": "continue",
        "message": (
            "[finish_guard] 这条回复超过一屏，而最后一屏里没有结果——用户在终端里只看到"
            "边界/证据/检查条目，看不到事情到底办成没有。不用重写前面的内容，在回复"
            "最末尾补一个以「最终结果」开头的块，不限行数，把结果和问题说清楚：做成了"
            "什么、做到哪一步、交付物在哪（绝对路径或提交号）、哪些没做或没验证以及"
            "为什么。以说清楚为准，不要为了短而省略。「归约记录」那一行保持原样，放在"
            "这个块之前或之后都可以。"
        ),
    }


# ── 第三类失效收尾：真推迟（1015 用户批评「总是单独立项不立即处理」）──
# 与请示式（问句）/宣言式假继续（说要继续）不同：真推迟是陈述句明确宣布
# 「不列入本轮/单独立项/留待后续」后停轮——旧判定矩阵（_is_pushback/
# _is_false_continue）对它零检测：不是问句、也不是继续宣言。用户价值序：
# 顺带发现的缺陷属于当轮任务的一部分（零尾巴纪律），除非不可逆/凭据/付费
# /需拍板级，不得外推。豁免沿用 _LEGIT_ASK_RE（不可逆/凭据/付费/必须先确认）。
_DEFER_RE = re.compile(
    r"(不列入本轮|单独立项|另行立项|另行处理|后续单独|留待后续|暂不处理"
    r"|暂不混入|后续迭代|独立战线|本轮不处理|后续再处理|单独跟进|后续跟进"
    r"|先记录在案|先记录|后续做|后续会话|稍后做|待办)"
)

# 推迟词的完成态否定形态（2026-10-25 实测 state.db：「无待办」在完成态收尾中
# 出现 491 次量级的「待办」命中里占多数）——命中即视为完成声明，不拦。
# 归属型扩展（2026-11-05 副手巡检实测）：监控/巡检类汇报中「跨会话待办归属
# 他会话」是归属陈述非外推，裸子串「待办」命中造成每轮至多 3 次误强制续跑。
# 豁免锚定会话标识（会话/session/local-）或明确让渡动词，防归属话术包装真外推。
_NEG_DEFER_RE = re.compile(
    r"(无待办|没有待办|待办清零|待办已清|无未清|无残留待办"
    r"|跨会话待办|待办[^。\n]{0,24}(归属|属于)[^。\n]{0,24}(会话|session|local-)"
    r"|不代消费|自行消化)"
)

# 宣言词的否定型引用（2026-11-05 实测：「无宣布而未做的『下一步』」被拦）——
# 「下一步」出现在否定语境（无/未/零/非…下一步）时是边界陈述不是继续宣言。
_NEG_DECLARE_RE = re.compile(r"(无|没有|零|未|非)[^。\n]{0,10}[「『「']?下一步")


def _is_defer_pushout(text: str) -> bool:
    """Contract: Preconditions: text 为 str（可空）；Postconditions: 命中
    推迟性措辞（把发现的问题外推出当轮任务）且不命中合法豁免（不可逆/
    凭据/付费/拍板/必须先确认）与完成态否定（无待办等）时返回 True，
    否则 False。"""
    if not text:
        return False
    return (bool(_DEFER_RE.search(text)) and not _LEGIT_ASK_RE.search(text)
            and not _NEG_DEFER_RE.search(text))


# ── 第五类失效收尾：根因隐匿（1021 用户指令「找到根因必须在回复里准确、
# 清晰说明，不能不告知、不回复、不显示」）——回复宣称已定位/根治问题，
# 但通篇无根因实质内容（file:line 引用或「根因：/原因在于」展开）。
# 与前四类（请示/假继续/推迟/无commit证据）不同：它有完成宣言，缺的是
# 根因陈述本身。判定面=全文（根因宣称可能在正文任意处，不限尾部）。
_ROOT_CAUSE_CLAIM_RE = re.compile(
    r"(根治|已定位根因|找到根因|根因已[明确查明]|已查明.{0,6}原因)"
)
_ROOT_CAUSE_EVIDENCE_RE = re.compile(
    r"(\.[A-Za-z]{1,4}:\d{1,4}|根因[:：]|根因是|原因[:：是]|原因在于"
    r"|定位到|位于[^。\n]{0,30}行|第\s?\d+\s?行)"
)  # re-ok: 中文句式+路径:行号混合形态无 str 等价

# 宣称词的否定/引用形态（2026-11-10 实测 CLI 事故）：回复「本轮没有代码修复,
# 不存在『已根治』主张」被判为根因宣称并强制补述, 模型被迫每轮先自辩「本轮
# 没有宣称新的根治」——用户看到的正是「不说人话」。子串命中不等于断言：
# 否定词（未/没有/尚未/不存在）或引用标记（宣称/主张）紧邻的宣称词是边界
# 陈述, 不是宣称。与 _NEG_DEFER_RE / _NEG_DECLARE_RE 同族。
_CLAIM_NEGATION_RE = re.compile(
    r"(未|没|没有|尚未|并未|不曾|未曾|不存在|不是|不算)"
)  # re-ok: 中文否定词无 str 等价判定
_CLAIM_MENTION_RE = re.compile(r"(宣称|主张|声称|号称|自称)")  # re-ok: 中文引用动词无 str 等价
_CLAIM_CONTEXT_WINDOW = 6  # 前后各 6 字足以覆盖「不存在「已根治」主张」形态


def _has_asserted_claim(text: str) -> bool:
    """Contract: Preconditions: text 为 str（可空）；Postconditions: 存在未被
    否定词或引用短语包裹的根因宣称词时返回 True，否则 False。"""
    for match in _ROOT_CAUSE_CLAIM_RE.finditer(text):
        prefix = text[max(0, match.start() - _CLAIM_CONTEXT_WINDOW):match.start()]
        suffix = text[match.end():match.end() + _CLAIM_CONTEXT_WINDOW]
        if _CLAIM_NEGATION_RE.search(prefix):
            continue  # 「尚未根治」「不存在已根治」
        if _CLAIM_MENTION_RE.search(prefix) or _CLAIM_MENTION_RE.search(suffix):
            continue  # 「宣称已根治」「已根治」主张——引用而非断言
        return True
    return False


def _is_rootcause_hidden(text: str) -> bool:
    """Contract: Preconditions: text 为 str（可空）；Postconditions: 命中
    根因宣称词、且全文无根因证据（file:line 或根因展开句式）时返回
    True，否则 False。宣称与证据并存的正常收尾不拦。"""
    if not text:
        return False
    return bool(_has_asserted_claim(text)
                and not _ROOT_CAUSE_EVIDENCE_RE.search(text))


# ── 第六类失效收尾：拍板请求不自包含（2026-10-26 用户点名「A 怎么做 B 怎么做
# 我在你回复的消息里都看不到」）——请拍板消息引用选项标签（方案A/B、两方案、
# A还是B）但全文无定义形态，选项内容只存在于早前轮次（可能已被上下文压缩卷走），
# 用户单看本条无从拍板。与既有五类不同：这是合法请示（_LEGIT_ASK_RE 豁免本体
# 不变），缺的是选项内容本体，判定面=全文。
_DECISION_ASK_RE = re.compile(
    r"(请拍板|拍板一下|拍板后|等你拍板|待拍板|你拍板(?!的)|拍板[？?。]"
    r"|请你定|你决定|选哪个|要哪个|还是选|请确认|必须先确认|等你确认|需要你确认)"
)  # re-ok: 中文请示句式模糊匹配无 str 等价
_OPTION_LABEL_RE = re.compile(
    r"(方案\s*[AB12]|[AB]\s*方案|选项\s*[AB12]"
    r"|(两|三|四|[234])\s*个?\s*(候选)?方案|[AB]\s*还是\s*[AB])"
)  # re-ok: 标签/计数引用形态无 str 等价
# 定义形态：标签后接定义标点，或标签（含一个分隔逗号）后接≥6连续实义字符
_OPTION_DEFINED_RE = re.compile(
    r"(方案|选项)\s*[AB12]\s*[：:—\-＝=（(]"
    r"|(方案|选项)\s*[AB12]\s*[，,]?\s*[\w\u4e00-\u9fff]{6,}"
)  # re-ok: 标签定义形态无 str 等价
_BARE_LETTER_DEF_RE = re.compile(
    r"(?<![A-Za-z0-9])([AB])(?![A-Za-z0-9])\s*[：:—]\s*[\w\u4e00-\u9fff]{4,}"
)  # re-ok: 裸字母定义形态无 str 等价


def _has_option_definitions(text: str) -> bool:
    """Contract: Preconditions: text 为 str（可空）；Postconditions: 存在
    任一选项标签定义形态（标签+定义标点/≥6实义字符，或 A、B 裸字母定义
    并存）返回 True，否则 False。"""
    if _OPTION_DEFINED_RE.search(text):
        return True
    defs = _BARE_LETTER_DEF_RE.findall(text)  # re-ok: 提取裸字母定义标签，str 无等价
    return "A" in defs and "B" in defs


def _is_bare_decision_ask(text: str) -> bool:
    """Contract: Preconditions: text 为 str（可空）；Postconditions: 拍板请求
    信号与引用式选项标签共存、且标签在全文无定义形态时返回 True，否则
    False。执行汇报（无拍板信号）与自包含拍板（有定义形态）不触发。"""
    if not text:
        return False
    return bool(_DECISION_ASK_RE.search(text)
                and _OPTION_LABEL_RE.search(text)
                and not _has_option_definitions(text))


# 同类第二形态：选项内容已自包含，但助手只摆事实不给自己的倾向——用户令要求拍板
# 呈报必须带「我的建议和理由」。一段回复是不是在请用户拍板属于人话语义，按仓库纪律
# 走 LLM judge（plugins/_llm_judge.py），不用关键词表；判定失败按未命中处理（fail-open）。
_DECISION_NO_ADVICE_SYSTEM = (
    "你是回复纪律审查员。判断下面这段 AI 最终回复是否在向用户请求拍板、授权或选择"
    "（请用户决定做不做、批不批准、选哪个方案、给哪个口令才动手），并且没有给出助手"
    "自己的倾向、建议及其理由。只写「不回复则不执行」这类默认动作不算给了建议；"
    "向用户询问事实信息或索要某个具体值（用哪个环境、密码是什么）不算；"
    "普通汇报、问答不算。只回答 JSON：{\"decision_no_advice\": true} 或 "
    "{\"decision_no_advice\": false}"
)
_VERBATIM_SYSTEM = (
    "判断下面这段用户原话是否明确要求 AI 原样、逐字、不加改动地输出指定文字"
    "（例如「一字不差地输出」「原样复述」「不要加任何别的内容」），"
    "而不是请 AI 自己分析或拿主意。只回答 JSON：{\"verbatim\": true} 或 {\"verbatim\": false}"
)


# 派发器预算是 plugins.hook_callback_timeout（默认 30s）；本回调内几次判定共用一个期限，
# 留足余量不去撞派发器。真机标定（2026-12-04，zai glm-5.3-flash）：单次判定稳态 0.8~1.5s，
# 停轮合法性闸门两步串行 3.0~3.1s；进程首次判定 ~8.5s（一次性 logprobs 探测回退）。
# 到点未返回的判定按「判不出」处理。
_JUDGE_DEADLINE_SECS = 10.0
_JUDGE_THREAD_PREFIX = "finish-guard-judge"


def _judge_decision_once(text: str):
    """一次独立判定调用。Contract: Postconditions: 返回 TypedDecision；绝不 raise。"""
    from plugins._llm_judge import llm_decision_typed

    return llm_decision_typed(
        task="reply_side_guards",
        system=_DECISION_NO_ADVICE_SYSTEM,
        text=text[:4000],
        true_key="decision_no_advice",
    )


def _judge_verbatim_once(words: str):
    """一次独立的「用户原话是否要求原样输出」判定。Contract: 同 _judge_decision_once。"""
    from plugins._llm_judge import llm_decision_typed

    return llm_decision_typed(
        task="reply_side_guards", system=_VERBATIM_SYSTEM, text=words[:2000],
        true_key="verbatim",
    )


# 修复声明的证据核对：宣称修好了缺陷，却没同时给出修复前的复现失败输出与修复后的通过输出。
# 2026-12-31 实测：按同一个假设写的单元测试绿、回放绿，回复写「已修复」，真机仍三次打回——
# 测试与修复同源，只有独立的红转绿输出才算证据。按仓库纪律走 LLM 判定，不用关键词表。
_FIX_REPRO_SYSTEM = (
    "你是回复纪律审查员。判断下面这段 AI 最终回复是否在宣称已经修复了一个缺陷、报错或异常行为"
    "（「已修复/修好了/根治/问题解决/不再复现」等），并且没有同时给出两样东西：修复前的复现失败输出，"
    "和修复后的通过输出（命令及其原始结果，或测试由红转绿的结果）。只贴测试通过而没有修复前的失败输出也算缺；"
    "只描述计划、还没动手的不算；纯问答、汇报不算。只回答 JSON：{\"fix_without_repro\": true} 或 "
    "{\"fix_without_repro\": false}"
)


def _judge_fix_repro_once(text: str):
    """一次独立的「修复声明缺红转绿证据」判定。Contract: 同 _judge_decision_once。"""
    from plugins._llm_judge import llm_decision_typed

    return llm_decision_typed(
        task="reply_side_guards", system=_FIX_REPRO_SYSTEM, text=text[:6000],
        true_key="fix_without_repro",
    )


def _fix_claim_lacks_repro(text: str, deadline: Optional[float] = None) -> Optional[bool]:
    """LLM 语义判定「回复宣称修复但没有修复前失败输出与修复后通过输出」。

    Contract:
      Preconditions: text 为非空 str；deadline 同 _decision_lacks_advice
      Postconditions: 返回 True/False/None（判不出为 None）；到 deadline 即返回；绝不 raise
    """
    if not text:
        return None
    deadline = time.monotonic() + _JUDGE_DEADLINE_SECS if deadline is None else deadline
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=_JUDGE_THREAD_PREFIX)
    try:
        return _wait_hit(pool.submit(copy_context().run, _judge_fix_repro_once, text), deadline)
    finally:
        pool.shutdown(wait=False)


def _wait_hit(future, deadline: float) -> Optional[bool]:
    """等到期限取判定：True=判拦，False=不拦，None=判不出（超时/异常/无判定）。

    Contract:
      Preconditions: future 为已提交的判定调用, deadline 为 time.monotonic() 时间点
      Postconditions: 绝不 raise；到期未返回不再等待
    """
    from concurrent.futures import TimeoutError as FutureTimeout

    from plugins._llm_judge import judge_action

    try:
        decision = future.result(timeout=max(deadline - time.monotonic(), 0.0))
    except FutureTimeout:
        logger.warning("finish_guard: 拍板语义判定超时未返回，按判不出处理")
        return None
    except Exception:
        logger.exception("finish_guard: 拍板语义判定异常，按判不出处理")
        return None
    if decision.verdict is None:
        return None
    return judge_action(decision) == "block"


def _decision_lacks_advice(text: str, deadline: Optional[float] = None) -> Optional[bool]:
    """LLM 语义判定「回复在请用户拍板却没给助手自己的建议与理由」。

    单次独立判定（llm_decision_typed），只有判为真且置信度达到「拦」的档位才算命中。
    不做二次复判：判定模块对同键调用单飞并缓存，重复调用拿到的是同一份结果；
    实测换更强模型也不提升（见提交说明），残余的漏判与偶发误判是该判定件的固有噪声。
    判不出返回 None。

    Contract:
      Preconditions: text 为非空 str；deadline 为 time.monotonic() 时间点，调用方让同一
                     回调内的几次判定共用一个期限，缺省则从现在起算 _JUDGE_DEADLINE_SECS
      Postconditions: 返回 True/False/None；到 deadline 即返回；绝不 raise
    """
    if not text:
        return None
    deadline = time.monotonic() + _JUDGE_DEADLINE_SECS if deadline is None else deadline
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=_JUDGE_THREAD_PREFIX)
    try:
        # submit 不带上下文：多配置档主机上判定线程会丢掉配置档绑定而取不到密钥。
        return _wait_hit(pool.submit(copy_context().run, _judge_decision_once, text), deadline)
    finally:
        pool.shutdown(wait=False)


def _user_asked_verbatim(words: str, deadline: Optional[float] = None) -> bool:
    """用户本轮原话是否明确要求原样输出指定文字（此时回复里的拍板文字是复述）。

    Contract:
      Preconditions: words 为 str（可空）；deadline 同 _decision_lacks_advice
      Postconditions: 返回 bool；无原话、判不出或判否返回 False；到 deadline 即返回；
                      绝不 raise
    """
    if not words:
        return False
    deadline = time.monotonic() + _JUDGE_DEADLINE_SECS if deadline is None else deadline
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=_JUDGE_THREAD_PREFIX)
    try:
        return _wait_hit(pool.submit(copy_context().run, _judge_verbatim_once, words), deadline) is True
    finally:
        pool.shutdown(wait=False)


def _is_exact_verbatim(text: str, words: str) -> bool:
    """回复与指令原话里某个冒号后的文字逐字相同——照录的结构性证据。

    照录判定把整段定时任务提示词交给判定件，判真并不稳定，且结果按原话缓存，
    原样重发恒被拦。回复恰好等于原话里冒号后面那串字，只能是照录，
    这一步不依赖判定件。

    Contract:
      Preconditions: text 为本回合最终回复, words 为本轮指令原话（均可为空）
      Postconditions: 两端去首尾空白后与任一行的冒号后文字相同返回 True；
                      冒号后为空、两端任一为空、不完全相同均返回 False；绝不 raise
    """
    reply = text.strip()
    if not reply or not words:
        return False
    for line in words.splitlines():
        head = max(line.rfind("："), line.rfind(":"))
        if head < 0 or head == len(line) - 1:
            continue
        if line[head + 1:].strip() == reply:
            return True
    return False


def _mark_verbatim(session_id: str) -> None:
    """记下本回合「回复是照录」，供同一回调里靠后的闸门复用。

    Contract:
      Preconditions: session_id 为 str
      Postconditions: 会话状态 finish_guard 命名空间的 verbatim_this_turn 置 True；绝不 raise
    """
    from plugins._shared_state import get_session_state

    get_session_state(session_id, "finish_guard")["verbatim_this_turn"] = True


_CRON_CONTROL_TOKENS = frozenset({"[SILENT]", "[CRON_FAILURE]"})


def _no_advice_nudge(text: str, attempt: int, session_id: object = None) -> dict:
    """Contract: Preconditions: text 为本回合最终回复, attempt 为续跑次数,
    session_id 用于取用户本轮原话；Postconditions: 回复与本轮指令原话逐字相同（照录）、
    或判定不是「请拍板且无建议」时返回 {}；判定为「请拍板且无建议」且用户
    本轮没要求原样输出时返回强制重写指令；判定判不出同样返回 {}。
    顺序执行：先做逐字照录比对（不调判定件）；再做主判定一次；命中后才追加一次
    照录确认，两次判定共用同一期限，整个回调的
    判定耗时不超过 _JUDGE_DEADLINE_SECS。不并发——同一判定服务上并发调用会排队变慢
    并超时，失败计入共用该判定任务的熔断计数。"""
    sid = str(session_id or "")
    # 热加载只逐出插件自己的模块树；plugins._message_intent 这类共享邻居模块
    # 留在 sys.modules 里的是网关启动时的旧版本，缺新符号时重载一次跟上磁盘。
    import importlib

    from plugins import _message_intent as _intent
    if not (hasattr(_intent, "cron_task_words") and hasattr(_intent, "standing_user_words")):
        _intent = importlib.reload(_intent)
    cron_task_words = _intent.cron_task_words
    standing_user_words = _intent.standing_user_words

    # 逐字相同的照录先于一切判定件：语义判定对同一句短回复时真时假，判否时轮到
    # 停轮合法性判定，同一句照录会被判成「把决定权交还用户」。标记留给后续闸门复用。
    # shortcut: 逐字相同的照录按「原话里冒号后的文字」比对,
    # 升级触发条件=任务要求照录的文字前面没有冒号的定时任务照录仍被拦
    words = cron_task_words(sid) or standing_user_words(sid)
    if _is_exact_verbatim(text, words):
        _mark_verbatim(sid)
        return {}
    deadline = time.monotonic() + _JUDGE_DEADLINE_SECS
    # 定时任务的静默控制标记不带任何内容，交给判定件只会得到随机的真/假。
    if not text or text.strip() in _CRON_CONTROL_TOKENS:
        return {}
    if _decision_lacks_advice(text, deadline) is not True:
        return {}

    # 定时任务会话没有人在场，任务提示词才是本轮指令；被打回后的续跑提醒不带机器标记、
    # 会被记成「用户原话」，所以定时任务原话排在前面。
    # shortcut: 照录确认把整段定时任务提示词交给判定件（判定件自截前 4000 字）,
    # 升级触发条件=任务正文前带长上下文块的定时任务照录放行失效
    if _user_asked_verbatim(words, deadline):
        _mark_verbatim(sid)
        return {}
    logger.warning(
        "finish_guard: pre_verify 检测到拍板请求无建议（attempt=%d），强制重写", attempt
    )
    return {
        "action": "continue",
        "message": (
            "[finish_guard] 拍板请求没带你自己的建议：列了方案却没说选哪个、为什么。"
            "重写收尾：讲清现状和为什么要用户决定、每个方案怎么做/代价/风险，"
            "再写明你建议选哪个、理由是什么、你有多大把握，以及不回复时的默认动作。"
        ),
    }


# 停轮合法性闸门（两步语义判定，零词表——用户 0915/1028/1203 三次否决枚举式意图判断）。
# 第一步判「这条回复是否在把决定权交还用户、等用户选/确认/回复后才继续」；第二步判
# 「所请事项是否属于必须由用户决定的类别」。两步共用一个期限；任一判不出 → 不动（fail-open）。
_IS_STOP_SYSTEM = (
    "你是回复形态审查员。下面这段 AI 助手的最终回复，是否在把手头的决定权交还给用户、"
    "要等用户选择/确认/授权/回复之后才继续执行？——例如请求拍板、请求确认、请求授权、"
    "列出方案让用户选、说「等你回复」「你定」「要不要我继续」。"
    "以下不算：正常汇报结果后结束；用户问了问题、助手回答；向用户索要一个事实值"
    "（端口、路径、环境名）而非决定；用户明确要求原样照录的文本。"
    "只回答 JSON：{\"is_stop\": true} 或 {\"is_stop\": false}"
)
# 第二步口径与 SOUL.md「仅真花钱、对外承诺、不可逆事项可停轮等拍板」一致。
_NEEDS_USER_SYSTEM = (
    "你是停轮合法性审查员。下面这段 AI 最终回复在向用户请求拍板、授权或确认后才动手。"
    "判断它所请的事项是否属于必须由用户决定的类别：花钱、对外承诺或对外发布、"
    "不可逆操作（删除/覆盖不可恢复数据、生产库写入）、凭据。"
    "可回滚的工程动作——代码重构、架构选型、配置调整、方案定稿、可重跑的任务、"
    "往测试库写可按前缀整批删除的测试数据——不属于。"
    "只回答 JSON：{\"needs_user\": true} 或 {\"needs_user\": false}"
)


def _judge_bool_once(system: str, key: str, text: str):
    """一次单键语义判定。

    Contract:
      Preconditions: system 非空且要求输出含 key 的 JSON；text 非空
      Postconditions: 返回 TypedDecision；绝不 raise（判定通道故障 → verdict=None）
    """
    from plugins._llm_judge import llm_decision_typed

    return llm_decision_typed(task="reply_side_guards", system=system, text=text[:4000], true_key=key)


def _judge_within(system: str, key: str, text: str, deadline: float) -> Optional[bool]:
    """在 deadline 内取一次判定结果。

    Contract:
      Preconditions: deadline 为 time.monotonic() 时间点
      Postconditions: True/False/None；到期即返回；绝不 raise
    """
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=_JUDGE_THREAD_PREFIX)
    try:
        return _wait_hit(pool.submit(copy_context().run, _judge_bool_once, system, key, text), deadline)
    finally:
        pool.shutdown(wait=False)


def _turn_used_clarify(session_id: str) -> bool:
    """本回合是否已实际调用 clarify 选项工具（经 post_tool_call 留痕）。

    Contract:
      Preconditions: session_id 非空
      Postconditions: 只读；绝不 raise
    """
    from plugins._shared_state import get_session_state

    return get_session_state(session_id, "finish_guard").get("clarify_this_turn") is True


def _verbatim_this_turn(session_id: str) -> bool:
    """本回合「用户要求原样照录」是否已由 _no_advice_nudge 判真（复用，不重判）。

    Contract:
      Preconditions: session_id 非空
      Postconditions: 只读；绝不 raise
    """
    from plugins._shared_state import get_session_state

    return get_session_state(session_id, "finish_guard").get("verbatim_this_turn") is True


def on_clarify_used(**kwargs: Any) -> None:
    """post_tool_call 观察者：clarify 调用即记本回合已走选项渠道。

    Contract:
      Preconditions: kwargs 含 tool_name 与 session_id/task_id
      Postconditions: 仅 tool_name=clarify 时写会话状态；异常只记日志不外抛
    """
    from plugins._shared_state import get_session_state

    try:
        if kwargs.get("tool_name") != "clarify":
            return
        sid = str(kwargs.get("session_id") or kwargs.get("task_id") or "")
        if sid:
            get_session_state(sid, "finish_guard")["clarify_this_turn"] = True
    except Exception:
        logger.exception("finish_guard on_clarify_used failed")


def _reset_clarify_mark(**kwargs: Any) -> None:
    """pre_llm_call：新回合开始清掉上一回合的 clarify / 照录留痕。

    Contract:
      Preconditions: kwargs 含 session_id/task_id
      Postconditions: 只清本插件命名空间两个键；异常只记日志不外抛
    """
    try:
        sid = str(kwargs.get("session_id") or kwargs.get("task_id") or "")
        if sid:
            from plugins._shared_state import get_session_state

            st = get_session_state(sid, "finish_guard")
            st.pop("clarify_this_turn", None)
            st.pop("verbatim_this_turn", None)
    except Exception:
        logger.exception("finish_guard _reset_clarify_mark failed")


def _stop_legitimacy_nudge(
    text: str, attempt: int, session_id: object, deadline: Optional[float] = None,
) -> dict:
    """停轮合法性闸门：回复在等用户决定时，核「理由是否成立」与「是否走了选项渠道」。

    Contract:
      Preconditions: text 为本回合最终回复, attempt 为续跑次数
      Postconditions: 不是停轮 / 判不出 / 用户要求照录 / 已走 clarify → {}；
                      所请事项可自行决断 → 强制续跑并标注假设；
                      真须用户决定但未调 clarify → 强制改为 clarify 调用；绝不 raise
    """
    if not text:
        return {}
    deadline = time.monotonic() + _JUDGE_DEADLINE_SECS if deadline is None else deadline
    sid = str(session_id or "")
    if _verbatim_this_turn(sid):
        return {}
    is_stop = _judge_within(_IS_STOP_SYSTEM, "is_stop", text, deadline)
    if is_stop is not True:
        return {}
    needs_user = _judge_within(_NEEDS_USER_SYSTEM, "needs_user", text, deadline)
    if needs_user is None:
        return {}
    if not needs_user:
        logger.warning(
            "finish_guard: 以拍板信号停轮但所请事项可自行决断（attempt=%d），强制续跑", attempt,
        )
        return {
            "action": "continue",
            "message": (
                "[finish_guard] 你以「必须先确认」停轮，但所请事项是可回滚的工程决定"
                "（重构/选型/配置/方案定稿/测试库可整批删除的数据），不属于花钱、对外承诺、"
                "不可逆、凭据四类——这类决定由你自己做。撤回停轮：写明「假设：xxx」及依据，"
                "按你的建议方案直接执行，拿真实结果收尾；真正的花钱/对外/不可逆/凭据事项"
                "才停下请用户决定。"
            ),
        }
    if _turn_used_clarify(sid):
        return {}
    logger.warning(
        "finish_guard: 真须用户决定的事项以纯文本停轮、未走 clarify 选项工具（attempt=%d），"
        "强制改为 clarify 调用", attempt,
    )
    return {
        "action": "continue",
        "message": (
            "[finish_guard] 这项确实要用户决定，但你用的是纯文本停轮——用户得自己敲一段话"
            "回复，没有可点选的选项。改为调用 clarify 工具：questions 里一题，"
            "question 写现状与为什么要用户决定，choices 按你建议的方案排在前（第一个是你"
            "推荐的），每个选项自带做法/代价/风险；header 留空，multi_select=false。"
            "调用后停轮等用户选项，不要再写「必须先确认」长文本。"
        ),
    }


def _is_pushback(text: str) -> bool:
    """Contract: Preconditions: text 为 str（可空）；Postconditions: 命中请示句式
    且不命中合法豁免时返回 True，否则 False。"""
    if not text:
        return False
    return bool(_ASK_RE.search(text)) and not _LEGIT_ASK_RE.search(text)


def _tail_text(text: str, chars: int = 200) -> str:
    """取回复末尾段。Contract: Postconditions: 返回末尾 chars 字符（不足全量）。"""
    return text[-chars:] if text and len(text) > chars else (text or "")


# ---------------------------------------------------------------- L1: clarify 拦截

# Orca 式 stall 计数（goal_tracker.rs SAME_GAP_STREAK_LIMIT 思路）：对被拦截的
# clarify 问题本体算指纹，同一问题连续出现（换措辞同内容同指纹）≥3 次 → 在
# block 消息中附加「疑似原地打转」警示，引导换方法而非第四次重复。指纹只
# 取 questions 的稳定内容键，忽略顺序与无关元数据。
_GAP_STREAK_LIMIT = 3
_gap_streaks: dict[str, str] = {}  # gap fingerprint -> consecutive count
# 进程级防膨胀上限（每条~50字节，正常永不触及；clear() 重置保证同时只存一个指纹族）
_GAP_STREAKS_CAP = 64


def _clarify_gap_fingerprint(args: dict) -> str:
    """Contract: Preconditions: args 为 dict；Postconditions: 返回由 questions
    内容（排序后拼接）派生的稳定指纹（sha256 前 12 hex），无 questions 时
    返回空串（不参与计数）。"""
    import hashlib

    qs = args.get("questions")
    if not isinstance(qs, list):
        return ""
    norm = "|".join(sorted(str(q.get("question", "") if isinstance(q, dict) else str(q))
                           for q in qs))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


def _waiting_for_read_think_authorization(session_id: object) -> bool:
    """Whether ReadThinkGate handed this turn to the user for authorization."""
    from plugins._shared_state import get_session_state
    from plugins.read_think_gate_host import _STATE_NAMESPACE

    state = get_session_state(str(session_id or ""), _STATE_NAMESPACE)
    return state.get("awaiting_user_authorization") is True


def _on_pre_tool_call(**kwargs) -> dict:
    """Contract: Preconditions: kwargs 含 tool_name/args（clarify 为 questions 列表）；
    Postconditions: 命中推责式提问时返回 {"action":"block","message":...}（同问题
    连续≥3 次时消息附 stall 警示），否则返回 {} 放行。pre_tool_call 超时由核心
    fail-closed 兜底。"""
    tool_name = kwargs.get("tool_name", "")
    if tool_name != "clarify":
        return {}
    if _waiting_for_read_think_authorization(kwargs.get("session_id")):
        _gap_streaks.clear()
        logger.info(
            "finish_guard: ReadThinkGate is waiting for user authorization; allowing clarify",
        )
        return {}
    args = kwargs.get("args") or {}
    try:
        blob = json.dumps(args, ensure_ascii=False)
    except (TypeError, ValueError) as e:
        logger.warning("finish_guard: clarify args 序列化失败，降级 str: %s", e)
        blob = str(args)
    if not _is_pushback(blob):
        # 合法豁免直接放行，但它仍是「一个不同的缺口」——若与当前 streak
        # 指纹不同，重置计数（语境已变化，旧的连续性不成立）。
        _fp_exempt = _clarify_gap_fingerprint(args)
        if _fp_exempt and _fp_exempt not in _gap_streaks:
            _gap_streaks.clear()
        return {}
    # stall 计数：同一缺口指纹连续命中才累加，不同问题重置
    stall_hint = ""
    fp = _clarify_gap_fingerprint(args)
    if fp:
        prev = _gap_streaks.get(fp)
        if prev is None:
            _gap_streaks.clear()  # 新问题=有进展，全部重置
            _gap_streaks[fp] = "1"
            if len(_gap_streaks) > _GAP_STREAKS_CAP:  # 防御上限（clear 后恒 1，永不触发）
                _gap_streaks.clear()
                _gap_streaks[fp] = "1"
        else:
            _gap_streaks[fp] = str(int(prev) + 1)
        if int(_gap_streaks[fp]) >= _GAP_STREAK_LIMIT:
            stall_hint = (
                " 另检测到同一问题已连续出现 "
                f"{_gap_streaks[fp]} 次——疑似原地打转。停下提问解决不了它："
                "换一种方法（换工具/换路径/降级拆小/直接读日志定位），或明确"
                "列出已尝试的两种方案与各自失败原因。"
            )
    logger.warning(
        "finish_guard: 拦截请示式 clarify 调用——要求自行决断继续（摘要: %s）",
        blob,
    )
    return {
        "action": "block",
        "message": (
            "[finish_guard] 该提问属于请示式收尾，已拦截。先划范围：当轮授权范围 ="
            "用户当轮原话里明确要求产出的东西（含其伴生产物）；分析、设计、评审、调研、"
            "可行性论证类请求不等于建造授权（不得据以新建应用/依赖/新开目录树）。"
            "范围内剩余步骤（含顺带缺陷修复及其伴生文件——既有目录树内新增测试/配置/"
            "脚本）：可逆决定标注「假设：xxx」后直接连做，不要问。范围外动作"
            "（新能力面：新应用/新依赖/新开目录树、方向级动作），以及不可逆操作"
            "（删除/覆盖/发布/生产库）、凭据、付费："
            "不得自行开工——真须用户决定的事项（花钱/对外/不可逆/凭据）调用 clarify 工具："
            "questions 一题，question 写现状与为什么要用户决定，choices 按你建议的方案排在前，"
            "每个选项自带做法/代价/风险，不回复的默认动作写进 question。"
            "重新组织你的下一步行动，不要再问。" + stall_hint
        ),
    }


# ---------------------------------------------------------------- L2: pre_verify

# commit 证据（收尾纪律「凡有改动即 commit+push 零积压」动作化）：
# 回复含 git commit 哈希引用（7-40 位十六进制，如 f4987c83e1 / 完整 SHA）
# 或明确的纯文档/无代码改动声明 → 视为已有交付证据。
_COMMIT_HASH_RE = re.compile(r"\b[0-9a-f]{7,40}\b")  # re-ok: SHA哈希无str等价判定
_NO_CODE_CHANGE_RE = re.compile(
    r"(无代码改动|未改代码|纯文档|无文件改动|没有改动文件|0 个文件|仅查看|只读调查)"
)  # re-ok: 中文豁免词模糊匹配无str等价


def _has_commit_evidence(response: str) -> bool:
    """回复是否携带 commit/无改动证据。

    Contract:
      Preconditions: response 为 str（可空）
      Postconditions: 命中哈希引用或无改动声明返回 True，否则 False
    """
    if not response:
        return False
    return bool(_COMMIT_HASH_RE.search(response)
                or _NO_CODE_CHANGE_RE.search(response))


def _has_uncommitted_changes(changed_paths: list[str]) -> bool:
    """核实 changed_paths 里是否真有未提交的文件（git status --porcelain）。

    Contract:
      Preconditions: changed_paths 为本回合写入文件路径列表；
      Postconditions: 至少一个路径在 git 仓库内且当前未提交（含未跟踪新文件）时
        True；不在任何仓库内、被忽略、路径不存在、或 git 调用失败时不计——
        fail-open，核实不到就不拦（宁少拦不误拦，2026-12-23 14:31 误报 3 次的
        来源：忽略目录里的证据文件与已在别的仓提交的文档也被强制提交）。
    """
    import subprocess
    from pathlib import Path

    for raw in changed_paths:
        try:
            path = Path(raw).resolve()
            if not path.exists():
                continue
            root = subprocess.run(
                ["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"],
                capture_output=True, text=True, timeout=15, check=False,
            )
            if root.returncode != 0:
                continue  # 不在仓库内
            status = subprocess.run(
                ["git", "-C", root.stdout.strip(), "status", "--porcelain", "--", str(path)],
                capture_output=True, text=True, timeout=15, check=False,
            )
            if status.returncode == 0 and status.stdout.strip():
                return True
        except Exception:
            logger.warning(
                "finish_guard: 核实未提交状态失败（%s），不计入", raw, exc_info=True,
            )
    return False


def _declared_continue_nudge(attempt: int) -> dict:
    """Contract: Postconditions: 返回「请示式/宣言式/推迟式收尾」的强制续跑指令。

    写入分支与机器触发的零写入分支共用同一条指令——判定相同，处置相同。
    """
    return {
        "action": "continue",
        "message": (
            "[finish_guard] 你的收尾是请示式提问、宣言式假继续（宣布「继续/下一批」"
            "却停轮）、或推迟式外推（把发现的问题宣布为「不列入本轮/单独立项/"
            "留待后续」后停轮）。撤回收尾，但注意：宣布过的「下一步」不因被写下就成为欠下的"
            "工作——它同样要过授权范围这一关。当轮授权范围 = 用户当轮原话里明确"
            "要求产出的东西；分析、设计、评审、调研、可行性论证类请求不等于建造授权。"
            "分支一（剩余步骤在范围内）：把可逆决策标注为假设后直接连做，跑完拿"
            "真实结果收尾——顺带发现的缺陷属于当轮任务的一部分，可控可回滚就直接修完，"
            "禁止以「单独立项/不列入本轮」外推（修复所需伴生文件——既有目录树内新增"
            "测试/配置/脚本——属当轮任务一部分）。分支二（超出范围：新能力面=新应用/"
            "新依赖/新开目录树，或方向级动作）：撤回该宣布，"
            "真须用户决定的事项（花钱/对外/不可逆/凭据）调用 clarify 工具：questions 一题，"
            "question 写现状与为什么要用户决定，choices 按你建议的方案排在前，每个选项自带"
            "做法/代价/风险，不回复的默认动作写进 question；不要执行它。"
            "不可逆操作、凭据、付费同样停下请示。"
        ),
    }


# 续跑提示的统一尾注（2026-12-23 会话 d0058172 实测）：门禁打回后模型常只发一段
# 「XX改好了/其余内容不变」的差异说明，完整结论被顶到上面，用户要往上翻。
_REWRITE_FULL_SUFFIX = (
    " 重写收尾时：把修正合并进完整的最终结论，整条重写作为本回合的最后一条回复，"
    "让用户最后一屏读到的就是完整结论；不要只发一段差异说明。"
)


def _on_pre_verify(**kwargs) -> dict:
    """Contract: 统一出口：所有续跑提示携带「整条重写完整结论」的要求。"""
    result = _on_pre_verify_impl(**kwargs)
    if result.get("action") == "continue" and "整条重写" not in result.get("message", ""):
        result["message"] += _REWRITE_FULL_SUFFIX
    return result


def _on_pre_verify_impl(**kwargs) -> dict:
    """Contract: Preconditions: 回合以文本收尾（核心侧 changed_paths 可为空
    ——零写入回合经本回调的 pre_verify_zero_edit 声明同样咨询，
    见 turn_stop_gates._pre_verify_nudge 与 hermes_cli.plugins.
    pre_verify_zero_edit_requested）；
    Postconditions: ①零写入且本会话 todo 有 active 项（登记不等于完成）、
    ②最终回复尾部为请示式收尾、③改动了代码文件但回复无 commit 证据，
    三者任一命中且 attempt 未超上限时返回 {"action":"continue","message":...}
    强制续跑，否则返回 {} 放行。"""
    attempt = int(kwargs.get("attempt") or 0)
    if attempt >= _MAX_PRE_VERIFY_NUDGES:
        return {}
    final_response = kwargs.get("final_response") or ""
    sid_text = str(kwargs.get("session_id") or kwargs.get("task_id") or "")
    if _waiting_for_read_think_authorization(sid_text):
        if any(w in final_response for w in _AUTH_HANDOFF_WORDS):
            logger.info(
                "finish_guard: ReadThinkGate is waiting for user authorization; stopping turn",
            )
            return {}
        # 状态是「等用户授权」，回复却没把请求交给用户：这次停轮不是交接，照常拦下。
        logger.warning(
            "finish_guard: ReadThinkGate 在等用户授权，但回复没有转达授权请求"
            "（attempt=%d），强制续跑", attempt,
        )
        return _swallowed_auth_handoff_nudge(attempt)
    tail = _tail_text(final_response)
    changed_paths = list(kwargs.get("changed_paths") or [])
    # 中途停轮（2026-12-23）：两个分支同吃的最高优先判定。①本会话仍有后台进程
    # 在跑 → 原地等待并在本回合内消费结果（用户令「等后台任务用 process_manage
    # wait 原地等，禁回完就停」）；②回复自身宣告继续/等待却停轮 → 强制续跑。
    # 判定全文扫描：结尾三行（依据/反证/未验证）恰占尾部，只看末 200 字时正文
    # 宣言永不入判定（107 条停轮前回复实测）。②只作用于写入回合与机器回合：
    # 人在说话的零写入回合是回答，回任务由 standing_work_order 路径负责，
    # 不用宣言改写答案（2026-12-03 契约保持）。
    live = _live_background_processes(sid_text)
    if live and not _midway_decision_wait(final_response):
        logger.warning(
            "finish_guard: 本会话仍有 %d 个后台进程在跑却要收轮（attempt=%d），强制原地等待",
            len(live), attempt,
        )
        return _background_wait_nudge(live)
    if (changed_paths or turn_is_machine(sid_text)) and _is_midway_stop(final_response):
        logger.warning(
            "finish_guard: 回复宣告继续/等待却中途停轮（attempt=%d），强制续跑", attempt
        )
        return _midway_stop_nudge(attempt)
    # 回复自述没做完（2026-12-23）：写入回合与回答提问的回合共用。回答提问的零写入回合
    # 不因宣言被改写（2026-12-03 契约保持），但「还有哪些没完成」的回答列着自己该做的活
    # 而停轮同样是放走的停轮。只对有手上任务的会话执法，每个派活提醒一次。
    from plugins import _message_intent as _intent_mod

    if (
        _declares_undone_work(final_response)
        and (changed_paths or _intent_mod.standing_work_order(sid_text))
        and not _intent_mod.undone_nudge_delivered(sid_text)
    ):
        logger.warning(
            "finish_guard: 回复自述还有没做完的事却停轮（attempt=%d），强制续跑", attempt,
        )
        _intent_mod.mark_undone_nudged(sid_text)
        return _undone_work_nudge(attempt)
    if not changed_paths:
        from . import todo_debt
        pending = todo_debt.own_pending_items(
            str(kwargs.get("session_id") or kwargs.get("task_id") or ""))
        if pending:
            logger.warning(
                "finish_guard: 本会话 todo %d 项未完成且本回合零文件写入"
                "（attempt=%d），强制续跑", len(pending), attempt
            )
            n_pending = len(pending)
            return {
                "action": "continue",
                "message": (
                    f"[finish_guard] 本会话 todo 尚有 {n_pending} 项未完成，而本回合没有"
                    "任何文件写入——登记不等于完成，禁止以请示/汇报代替执行。"
                    "立即继续执行未完成项；确实不再做的项用 todo_list 标记 "
                    "cancelled 并在回复中说明理由；需要用户输入时走 clarify "
                    "提问渠道而非停轮空等；若用户已明确要求暂停或等待，在回复中"
                    "引用用户原话说明后可保持停止。"
                ),
            }
        # 机器触发的回合（后台进程/心跳/压缩交接）没有人在场提问：宣布「继续/下一批」
        # 却停轮，在这里同样是被放走的停轮。写入分支的两个判定照常咨询；人在说话的
        # 零写入回合仍是回答，不走这条路。
        if turn_is_machine(
            str(kwargs.get("session_id") or kwargs.get("task_id") or "")
        ) and (_is_false_continue(tail) or _is_defer_pushout(tail)):
            logger.warning(
                "finish_guard: 机器触发回合零写入却宣布继续/推迟后停轮（attempt=%d），强制续跑",
                attempt,
            )
            return _declared_continue_nudge(attempt)
        # 人在说话的回合：插话提问得到回答后，若这个会话还有没做完的派活
        # （standing_work_order），答完一句就停轮同样是放走的停轮——插话
        # 不改变手上的任务。纯聊天会话没有派活记录，不受影响。
        from plugins import _message_intent as intent

        work_order = ""
        if not turn_is_machine(sid_text):
            work_order = intent.standing_work_order(sid_text)
        if work_order and _has_commit_evidence(final_response):
            # 回复带了程序认的完成证据（commit 哈希／「无代码改动」类声明）：放行即销账，
            # 否则纯调查类派活永远凑不出 commit，同会话之后每个提问都要被打回重写三次。
            intent.complete_work_order(sid_text)
            work_order = ""
        if work_order:
            logger.warning(
                "finish_guard: 用户插话得到回答后停轮，但会话尚有手上任务未完"
                "（attempt=%d），强制续跑", attempt
            )
            return {
                "action": "continue",
                "message": (
                    "[finish_guard] 用户中途插话的问题你已回答，但这个会话手上的"
                    f"任务还没做完（任务原话：{work_order[:160]}）。回到该任务"
                    "继续执行：先做与该插话相关的核验，再把任务往前推进，拿真实"
                    "结果收尾。若该任务确实已经全部完成，在回复里写明完成证据：有代码"
                    "改动的写 commit 哈希；纯调查/问答没有代码改动的，写明「本轮无代码"
                    "改动」并附实测结果。写明后可以停轮。"
                ),
            }
        # 人在说话的回合：以拍板信号停轮 → 核停轮合法性（可自行决断的强制续跑；真须用户
        # 决定的必须走 clarify 选项工具）。排在手上任务判定之后：先还任务债，再核停轮。
        # A zero-edit turn is a question/status/explanation answer.  Prose gates such
        # as “needs a decision” or “mentions root fix” must not hide and rewrite it;
        # execution debt is the only zero-edit continuation owned here.  The one
        # exception is the decision ask itself: asking before any edit is the common
        # form, and it has to carry the assistant's own advice.
        advice = _no_advice_nudge(final_response, attempt, kwargs.get("session_id") or kwargs.get("task_id"))
        if advice:
            return advice
        return _stop_legitimacy_nudge(
            final_response, attempt, kwargs.get("session_id") or kwargs.get("task_id")
        ) or _last_screen_nudge(final_response, attempt)
    from . import ui_evidence
    l4 = ui_evidence.check(changed_paths, attempt, _MAX_PRE_VERIFY_NUDGES)
    if l4:
        return l4
    from . import roadmap
    rm = roadmap.check(final_response, changed_paths, attempt, _MAX_PRE_VERIFY_NUDGES)
    if rm:
        return rm
    code_changed = any(
        not p.endswith((".md", ".txt", ".rst")) for p in changed_paths)
    # 机器触发的轮次（后台进程/子代理完成通知）没有人在场：向用户要决定的收尾是正确
    # 动作，不算请示式违规。「宣布继续却停手」与「推迟式外推」照拦——那两类不需要人在场。
    asking_a_missing_human = _is_pushback(tail) and turn_is_machine(
        str(kwargs.get("session_id") or kwargs.get("task_id") or "")
    )
    if not asking_a_missing_human and (
        _is_pushback(tail) or _is_false_continue(tail) or _is_defer_pushout(tail)
    ):
        logger.warning(
            "finish_guard: pre_verify 拦截请示式/宣言式/推迟式收尾（attempt=%d），强制续跑", attempt
        )
        return _declared_continue_nudge(attempt)
    if _is_rootcause_hidden(final_response):
        logger.warning(
            "finish_guard: pre_verify 检测到根因宣称无根因陈述（attempt=%d），强制补述", attempt
        )
        return {
            "action": "continue",
            "message": (
                "[finish_guard] 回复宣称已定位/根治问题，但通篇没有根因的实质陈述。"
                "根因必答纪律：找到根因必须在回复正文准确、清晰、完整说明——"
                "根因是什么（机制/成因）、证据是什么（file:line 或原始输出）、"
                "症状位置与根因位置的关系。禁止只宣称「已根治/已定位」而不展示内容。"
                "重写收尾：补上根因陈述段，再结束回合。"
            ),
        }
    if _is_bare_decision_ask(final_response):
        logger.warning(
            "finish_guard: pre_verify 检测到拍板请求不自包含（attempt=%d），强制重写", attempt
        )
        return {
            "action": "continue",
            "message": (
                "[finish_guard] 拍板请求不自包含：回复引用了选项标签（方案A/B、两方案、"
                "A还是B），但本条消息内没有这些选项的内容定义。选项内容若只在早前轮次"
                "（或已被上下文压缩卷走），用户单看这一条无从拍板。重写收尾：在**同一条"
                "消息内**讲详细——现状是什么、为什么要用户决定、每个选项怎么做/成本/"
                "风险——再写明你的建议和理由、不回复时的默认动作，再请拍板；用户只看"
                "这一条消息就必须能拍板。"
            ),
        }
    nudge = _no_advice_nudge(final_response, attempt, kwargs.get("session_id") or kwargs.get("task_id"))
    if nudge:
        return nudge
    stop_nudge = _stop_legitimacy_nudge(final_response, attempt, kwargs.get("session_id") or kwargs.get("task_id"))
    if stop_nudge:
        return stop_nudge
    # 修复声明的证据核对：只在改了代码的回合、每次停轮序列只核一次（每次打回都是整条重写）。
    if code_changed and attempt == 0 and _fix_claim_lacks_repro(final_response):
        logger.warning(
            "finish_guard: 回复宣称修复但没有修复前失败输出与修复后通过输出（attempt=%d），补证据", attempt
        )
        return {
            "action": "continue",
            "message": (
                "[finish_guard] 回复宣称修复了问题，但没有给出两份原始输出：①修复前能复现失败的命令"
                "及其失败输出；②修复后同一命令（或对应测试）的通过输出。测试绿不等于修好了——"
                "按同一个假设写的测试只会确认假设。补做：先在修复前的代码上跑出失败输出（git stash "
                "或 HEAD~1 工作树），再在修复后跑同一命令，把两份原始结果贴进回复；确实没法复现的，"
                "写明为什么并在回复里把「已修复」改为「已改、未验证」。"
            ),
        }
    # 收尾纪律动作化：改了代码文件但回复无 commit 证据 → 强制先提交再收尾。
    # 打回前先核 git 实况：改动全在忽略目录、仓库外、或本回合内已提交时不打回
    # （2026-12-23 14:31 实测连打 3 次，模型只能回一条「没有未提交的改动」占屏）。
    if (
        code_changed
        and not _has_commit_evidence(final_response)
        and _has_uncommitted_changes(changed_paths)
    ):
        logger.warning(
            "finish_guard: pre_verify 检测到代码改动无 commit 证据"
            "（%d 个文件，attempt=%d），强制先提交", len(changed_paths), attempt
        )
        return {
            "action": "continue",
            "message": (
                "[finish_guard] 本回合改动了代码文件但尚未提交。收尾纪律："
                "凡有改动即 commit+push 零积压——先 git add 相关文件并"
                " commit（消息注明改动要点）+ push，把 commit 哈希写进回复，"
                "再收尾。纯文档改动或确无改动则在回复中明确说明。"
            ),
        }
    return _last_screen_nudge(final_response, attempt)


# ------------------------------------------------- L3: output diagnostics（签名对齐核心）

def _transform_llm_output(response_text: str = "", **kwargs) -> "str | None":
    """Contract: Preconditions: response_text 为本回合 LLM 输出（核心键名）；
    Postconditions: L1/L2 未兜住且尾部命中请示式、或全文根因宣称无证据、
    或拍板请求不自包含时记录 WARNING 诊断；恒返回 None，不把插件指令追加到
    用户答案。transform 链会继续执行后续插件。"""
    output = response_text or ""
    if not output.strip():
        return None
    tail = _tail_text(output)
    if _is_rootcause_hidden(output):
        logger.warning("finish_guard: 根因宣称无根因陈述漏网（L1/L2 未覆盖），仅记录诊断")
    elif _is_bare_decision_ask(output):
        logger.warning("finish_guard: 拍板请求不自包含漏网（L1/L2 未覆盖），仅记录诊断")
    elif _is_pushback(tail) or _is_false_continue(tail) or _is_defer_pushout(tail):
        logger.warning("finish_guard: 请示式/宣言式/推迟式收尾漏网（L1/L2 未覆盖），仅记录诊断")
    else:
        return None
    return None


# 声明式 opt-in：零写入回合也咨询本回调（核心默认契约=零写入不咨询 pre_verify；
# 机制见 hermes_cli.plugins.pre_verify_zero_edit_requested）
_on_pre_verify.pre_verify_zero_edit = True  # type: ignore[attr-defined] # pyright: ignore[reportFunctionMemberAccess]


def _note_turn(**kwargs: Any) -> None:
    """Record where this turn's words come from, so the pre_verify gate knows whether a human is present.

    Contract:
      Preconditions: kwargs carries session_id/task_id and the turn's user_message.
      Postconditions: calls the shared record (idempotent per turn); never raises.
    """
    from plugins._message_intent import record_turn_intent

    record_turn_intent(
        str(kwargs.get("session_id") or kwargs.get("task_id") or ""),
        str(kwargs.get("user_message") or ""),
    )


def register(ctx: Any) -> None:
    """插件入口：三层钩子注册 + 跨会话任务债务闭环。"""
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("pre_verify", _on_pre_verify)
    ctx.register_hook("pre_llm_call", _note_turn)
    ctx.register_hook("pre_llm_call", _reset_clarify_mark)
    ctx.register_hook("transform_llm_output", _transform_llm_output)
    ctx.register_hook("post_tool_call", on_clarify_used)
    from . import todo_debt
    ctx.register_hook("post_tool_call", todo_debt.on_todo_write)
    ctx.register_hook("pre_llm_call", todo_debt.on_session_open)
    from . import collab_inbox
    ctx.register_hook("pre_llm_call", collab_inbox.on_pre_llm_call)
    from . import lazy_blocker
    ctx.register_hook("pre_llm_call", lazy_blocker._on_pre_llm_call)
    from . import completion_boundary_audit
    completion_boundary_audit.register(ctx)
    logger.info("finish_guard v2 已注册——clarify 拦截 + pre_verify 续跑 + 输出诊断 + 跨会话任务债务闭环 + 卡点替代通道 + 完成边界消项审计")
