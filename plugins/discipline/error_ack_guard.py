"""error_ack_guard —— 工具调用失败后「没补救、没交代」的回合不许收尾。

近 7 天调用账本实测：2500 次失败调用里 986 次事后没有任何补救，分布在 493 个回合，
其中 289 个回合的最终回复对失败只字未提——后续结论建在没做成的步骤上，用户看不出来。

既有守卫只拦「同一条命令原样重发」（error_discipline / no_guessing），没有任何一处检查
「收尾时这些失败有没有下文」。本守卫补这一环：

  记账  post_tool_call 记下每次调用是否失败（守卫拦截不算失败，另有提醒通道）。
  补救  同回合里之后有一次成功的调用，且它是改对后重发（同名工具、参数相近）或换通道
        重查（参数里带着失败调用的同一个目标）——这次失败就算有了下文。
  收尾  模型停轮时（pre_verify），仍未了结的失败交给语义判定：最终回复是否逐条交代。
        没交代就打回续跑一次，让它补救或写明原因与影响。

只在交互式会话生效；定时任务与子代理的收尾形态由各自的输出契约约束，不在此续跑。

Contract:
  Preconditions: post_tool_call 载荷含 tool_name / args / result / status / turn_id；
    pre_verify 载荷含 final_response / attempt / platform（零写入回合经
    pre_verify_zero_edit 声明同样被咨询）。
  Postconditions: 存在未了结失败、回复未交代、续跑次数未到顶、同一批失败未打过回时返回
    {"action": "continue", "message": ...}；其余一律返回 {}。永不 raise。
"""

from __future__ import annotations

import difflib
import json
import logging
import time
from typing import Any, Optional

from plugins._llm_judge import llm_judge_bool
from plugins._shared_state import get_session_state
from plugins.discipline.error_discipline import is_no_match_exit

logger = logging.getLogger("hermes.plugins.error_ack_guard")

_NAMESPACE = "error_ack_guard"
_NUDGE_HEAD = "[报错认领]"

_MAX_ATTEMPT = 2  # 收尾续跑次数到顶后放行，不与其它收尾检查抢回合
_SIMILARITY = 0.7  # 改对后重发：去掉通用参数后与失败调用的参数相似度下限
_MIN_KEY_LEN = 8  # 太短的目标串（如单个列名）到处都能匹配，不作为「同一个目标」
_MAX_RECORDS = 80  # 每回合最多回看的调用数
_MAX_AGE_SECONDS = 1800.0  # 拿不到回合号时，超过这个时长的旧失败不带到后面
_MAX_LISTED = 6  # 打回消息里最多列几条，其余合并计数
_MAX_NUDGED_SETS = 8
_ARGS_CHARS = 4000
_EXCERPT_CHARS = 160
_REPLY_CHARS = 2400
_REPLY_HEAD_CHARS = 1700
_REPLY_TAIL_CHARS = 700
_JUDGE_TIMEOUT_SECONDS = 2.5  # 收尾回调整体预算 5 秒；判定超时按「判不出」退回认领词，不拖住收尾

_EXCLUDED_PLATFORMS = frozenset({"cron", "subagent", "batch", "kanban"})
# 每次调用都一样的通用参数不参与「改对后重发」的相似度比较：两条毫不相干的命令只要工作目录
# 相同、目录够长，相似度就会越过下限。
_GENERIC_ARG_NAMES = (
    "workdir", "timeout", "cwd", "background", "notify", "heartbeat", "persist_on_release",
    "pty", "session", "session_id",
)
# 只有指向「同一个目标」的参数才算换通道重查。
_KEY_ARG_NAMES = ("path", "file_path", "pattern", "url", "query", "name", "goal", "image_url")
# 语义判定不可用时的退路：回复里出现过这些词，视为已认领。
_ACK_WORDS = (
    "报错", "失败", "出错", "没成功", "未成功", "不成功", "被拦", "拦截", "超时", "未验证",
    "没做成", "跑不起来", "不可用", "error", "Error", "ERROR", "Exception", "Traceback",
)

_JUDGE_SYSTEM = (
    "你是回复完整性判定器。输入是一份清单（助手本回合中调用失败、之后也没有再补救的工具调用）"
    "和助手的最终回复。请判定：回复是否对清单里的每一次失败都有交代。「有交代」指写明了这次"
    "失败的原因、或它对结论的影响（哪一步因此没做成、哪一项因此未验证）、或已声明改用别的"
    "办法及其结果。「没交代」指回复读起来像那次调用没发生过，或从未发生失败。回复不必逐字"
    "复述错误信息，但每一条失败都要能在回复里找到对应的说明；只要有一条完全找不到，就判没"
    "交代。只回答 JSON：{\"decision\": true/false}，true=每一次失败都有交代，"
    "false=至少一次失败没有交代。"
)


def _result_object(result: Any) -> Optional[dict[str, Any]]:
    """把工具结果解析成对象；解析不出对象形状时返回 None。

    Contract:
      Preconditions: result 为任意形态（字典、JSON 文本、带 <result> 外壳的 JSON 文本、纯文本）。
      Postconditions: 字典原样返回；JSON 对象文本解析后返回；其余返回 None。
    """
    if isinstance(result, dict):
        return result
    if not isinstance(result, str):
        return None
    body = result.strip()
    if body.startswith("<result>") and body.endswith("</result>"):
        body = body[8:-9].strip()
    if not (body.startswith("{") and body.endswith("}")):
        return None
    try:
        parsed = json.loads(body)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _call_failed(tool_name: str, args: Any, result: Any, status: str) -> bool:
    """这次调用是否失败。

    失败 = 执行器报告出错（status error/failed）或结果自带非空 error。守卫拦截
    （status blocked）不算：它不是做错了事，另有提醒通道。grep/rg 的「无匹配」不算失败。

    Contract:
      Preconditions: 四个参数取自 post_tool_call 载荷，均可为空。
      Postconditions: 返回布尔值；无副作用。
    """
    if status == "blocked":
        return False
    data = _result_object(result)
    failed = status in ("error", "failed") or (data is not None and bool(data.get("error")))
    if not (failed and tool_name == "terminal" and isinstance(args, dict) and data is not None):
        return failed
    code = data.get("exit_code")
    if not isinstance(code, int) or isinstance(code, bool):
        return True
    if code == 130:
        return False  # 用户中断（退出码 130）不是做事失败
    if is_no_match_exit(str(args.get("command", "")), code):
        return False
    return not (code == 1 and "not an error" in str(data.get("exit_code_meaning", "")).lower())


def _norm_args(args: Any) -> str:
    """去掉通用参数后的参数文本，用于「改对后重发」的相似度比较。

    Contract:
      Postconditions: 返回不超过 _ARGS_CHARS 的字符串；参数不可序列化时退回 repr。
    """
    if isinstance(args, dict):
        args = {name: value for name, value in args.items() if name not in _GENERIC_ARG_NAMES}
    try:
        text = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError) as exc:
        logger.warning("error_ack_guard: 参数不可序列化，相似度比较退回 repr: %s", exc)
        text = repr(args)
    return text[:_ARGS_CHARS]


def _key_values(args: Any) -> list[str]:
    """失败调用里指向具体目标的参数值，用于识别「换通道重查了同一个目标」。

    Contract:
      Postconditions: 返回字符串列表（白名单参数名、长度不小于 _MIN_KEY_LEN、不含换行）。
    """
    if not isinstance(args, dict):
        return []
    return [
        value for name, value in args.items()
        if name in _KEY_ARG_NAMES and isinstance(value, str) and len(value) >= _MIN_KEY_LEN
        and "\n" not in value
    ]


def _excerpt(tool_name: str, result: Any, error_message: Any) -> str:
    """失败摘要：错误原文，或终端的退出码加最后一行输出。

    Contract:
      Preconditions: result / error_message 取自 post_tool_call 载荷。
      Postconditions: 返回不超过 _EXCERPT_CHARS 的单行文本。
    """
    data = _result_object(result)
    detail = ""
    if data is not None:
        if data.get("error"):
            detail = str(data["error"])
        elif tool_name == "terminal":
            # 提醒说明（守卫贴在结果末尾的「（…）」行）不是报错本身，摘要跳过它。
            lines = [
                line.strip() for line in str(data.get("output", "")).splitlines()
                if line.strip() and not line.strip().startswith("（")
            ]
            detail = f"退出码 {data.get('exit_code')}" + (f"：{lines[-1]}" if lines else "")
        else:
            detail = str(error_message or "")
    else:
        detail = str(error_message or (result.strip() if isinstance(result, str) else ""))
    return " ".join(detail.split())[:_EXCERPT_CHARS]


def _recovered(fail: dict[str, Any], later_ok: list[dict[str, Any]]) -> bool:
    """失败之后是否有成功的调用改对后重发，或换通道查了同一个目标。

    Contract:
      Preconditions: fail 为失败调用记录；later_ok 为它之后同回合的成功调用记录。
      Postconditions: 返回布尔值；无副作用。
    """
    for call in later_ok:
        if call["tool"] == fail["tool"] and difflib.SequenceMatcher(
            None, fail["norm"], call["norm"]
        ).ratio() >= _SIMILARITY:
            return True
        if any(key in call["norm"] for key in fail["keys"]):
            return True
    return False


def _open_failures(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """本回合里仍未了结的失败调用（按发生顺序）。

    Contract:
      Preconditions: calls 为按发生顺序排列的调用记录。
      Postconditions: 返回失败且其后无补救的记录列表；无副作用。
    """
    opened: list[dict[str, Any]] = []
    for index, call in enumerate(calls):
        if call["fail"] and not _recovered(call, [later for later in calls[index + 1:] if not later["fail"]]):
            opened.append(call)
    return opened


def on_post_tool_call(**kwargs: Any) -> None:
    """记下这次调用；换回合或记录过旧时先清账。

    Contract:
      Preconditions: 载荷含 session_id / tool_name / args / result / status，turn_id 可缺。
      Postconditions: 会话状态里追加一条调用记录，条数不超过 _MAX_RECORDS。
    """
    sid = str(kwargs.get("session_id") or kwargs.get("task_id") or "__default__")
    state = get_session_state(sid, _NAMESPACE)
    turn_id = str(kwargs.get("turn_id") or "")
    now = time.monotonic()
    stale = not turn_id and now - float(state.get("updated") or 0.0) > _MAX_AGE_SECONDS
    if stale or (turn_id and state.get("turn_id") != turn_id):
        state.clear()
    tool_name = str(kwargs.get("tool_name") or "")
    args = kwargs.get("args") or {}
    failed = _call_failed(tool_name, args, kwargs.get("result"), str(kwargs.get("status") or ""))
    seq = int(state.get("next_seq") or 0) + 1
    calls = state.setdefault("calls", [])
    calls.append({
        "seq": seq, "tool": tool_name, "norm": _norm_args(args), "keys": _key_values(args),
        "fail": failed,
        "excerpt": _excerpt(tool_name, kwargs.get("result"), kwargs.get("error_message")) if failed else "",
    })
    if len(calls) > _MAX_RECORDS:
        del calls[: len(calls) - _MAX_RECORDS]
    state["next_seq"] = seq
    state["turn_id"] = turn_id or str(state.get("turn_id") or "")
    state["updated"] = now


def _listing(items: list[tuple[str, str]]) -> str:
    """打回消息里的失败清单，超过 _MAX_LISTED 条时其余合并计数。

    Contract:
      Preconditions: items 为（工具名，失败摘要）列表。
      Postconditions: 返回多行文本。
    """
    rows = [f"{number}. {tool}：{excerpt}" for number, (tool, excerpt) in enumerate(items[:_MAX_LISTED], 1)]
    if len(items) > _MAX_LISTED:
        rows.append(f"…另有 {len(items) - _MAX_LISTED} 条同类失败")
    return "\n".join(rows)


def _clip(reply: str) -> str:
    """把回复裁到判定器可接受的长度，保留开头与结尾。

    Contract:
      Postconditions: 长度不超过 _REPLY_CHARS 时原样返回；否则开头与结尾保留、中段省略。
    """
    if len(reply) <= _REPLY_CHARS:
        return reply
    return reply[:_REPLY_HEAD_CHARS] + "\n…（中段省略）…\n" + reply[-_REPLY_TAIL_CHARS:]


def _judge_accounted(items: list[tuple[str, str]], reply: str) -> Optional[bool]:
    """语义判定回复是否对每次失败都有交代；判定器不可用时返回 None。

    Contract:
      Preconditions: items 非空；reply 为最终回复文本。
      Postconditions: 返回 True/False/None；判定器任何异常都记日志并返回 None，不向上抛。
    """
    text = (
        "【失败后没有补救的工具调用】\n" + _listing(items) + "\n\n【助手最终回复】\n" + _clip(reply)
    )
    try:
        return llm_judge_bool(
            task="判定助手最终回复是否交代了工具调用失败", system=_JUDGE_SYSTEM, text=text,
            timeout=_JUDGE_TIMEOUT_SECONDS,
        )
    except Exception:  # 判定器故障不能挡住收尾，退回认领词判断
        logger.warning("error_ack_guard: 语义判定异常，改用认领词判断", exc_info=True)
        return None


def _accounted(items: list[tuple[str, str]], reply: str) -> bool:
    """回复是否已认领这批失败。

    Contract:
      Postconditions: 语义判定有结论时以其为准；不可用时回复含任一认领词即为已认领。
    """
    verdict = _judge_accounted(items, reply)
    if verdict is None:
        return any(word in reply for word in _ACK_WORDS)
    return verdict


def _nudge(items: list[tuple[str, str]]) -> str:
    """打回消息：点名失败，要求补救或交代。

    Contract:
      Preconditions: items 非空。
      Postconditions: 返回以 _NUDGE_HEAD 开头的文本。
    """
    return (
        f"{_NUDGE_HEAD} 本回合有 {len(items)} 次工具调用失败后没有补救，最终回复里也没有交代：\n"
        f"{_listing(items)}\n"
        "先处理再收尾，每一条都要有下文：①能重跑的，改对后重跑并看结果；②跑不了的，写明原因"
        "和它对结论的影响（哪一步因此没做成、哪一项因此未验证）；③与本回合结论无关的，用一句话"
        "说明为什么无关。不要当作没发生过，也不要用一句「已验证」带过。"
    )


def _on_pre_verify(**kwargs: Any) -> dict[str, str]:
    """收尾检查：有未了结的失败且回复没交代，就把回复打回。

    Contract:
      Preconditions: 载荷含 final_response / attempt / platform / session_id。
      Postconditions: 满足「未了结失败非空、未交代、续跑次数未到顶、同一批失败未打过回」时
        返回 {"action": "continue", "message": ...}；其余返回 {}。
    """
    if str(kwargs.get("platform") or "") in _EXCLUDED_PLATFORMS:
        return {}
    attempt = int(kwargs.get("attempt") or 0)
    if attempt >= _MAX_ATTEMPT:
        return {}
    final_response = str(kwargs.get("final_response") or "")
    if not final_response.strip():
        return {}
    sid = str(kwargs.get("session_id") or "__default__")
    state = get_session_state(sid, _NAMESPACE)
    opened = _open_failures(list(state.get("calls") or []))
    if not opened:
        return {}
    fingerprint = tuple(call["seq"] for call in opened)
    nudged = state.setdefault("nudged", [])
    if fingerprint in nudged:
        return {}
    items = [(str(call["tool"]), str(call["excerpt"])) for call in opened]
    if _accounted(items, final_response):
        return {}
    nudged.append(fingerprint)
    del nudged[:-_MAX_NUDGED_SETS]
    logger.warning(
        "error_ack_guard: 收尾时 %d 次工具调用失败无补救无交代，打回续跑（attempt=%d）：%s",
        len(items), attempt, _listing(items),
    )
    return {"action": "continue", "message": _nudge(items)}


# 声明式 opt-in：零写入回合也咨询本回调（核心默认契约=零写入不咨询 pre_verify）。
_on_pre_verify.pre_verify_zero_edit = True  # type: ignore[attr-defined] # pyright: ignore[reportFunctionMemberAccess] # ty: ignore[missing-attribute]


def register(ctx: Any) -> None:
    """注册记账与收尾两个钩子。

    Contract:
      Preconditions: ctx 提供 register_hook(name, fn)。
      Postconditions: post_tool_call 与 pre_verify 各注册一个回调。
    """
    ctx.register_hook("post_tool_call", on_post_tool_call)
    ctx.register_hook("pre_verify", _on_pre_verify)
    logger.info("error_ack_guard registered——工具调用失败无补救无交代禁收尾")
