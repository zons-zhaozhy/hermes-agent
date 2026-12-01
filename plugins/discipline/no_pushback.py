"""no-pushback — 推责式询问的语义拦截（判定模型通道）。

推责式询问指：把本可由助手自行决策执行的可控可回滚动作，以问句形式退回用户。
真须用户拍板的事项（花钱、对外承诺、不可逆删除、凭据）以确认句式呈报不算；
引用、转述、教学示例、否定语境里的问句不算。措辞形态与语境不可穷举，按仓库
纪律（plugins/_llm_judge 模块注释）一律走 LLM 语义判定，禁用关键词/正则匹配。

两层拦截（判定通道均为 reply_side_guards，判定不可用时 fail-open 放行并记日志）：
  Layer 1 (transform_llm_output): 判定回复含推责式询问 → 追加纠正指令，模型同轮改写。
  Layer 2 (pre_tool_call): 判定 clarify 问题为推责式 → 拦截该调用并给出文案。
"""

import logging

from plugins._llm_judge import llm_judge_bool

logger = logging.getLogger(__name__)

_TASK = "reply_side_guards"  # 复用已配置的回复侧判定通道（config.yaml auxiliary.reply_side_guards）
_TAIL_CHARS = 4000  # 推责问句通常在末段；_llm_judge 内部同样按 4000 截断

_JUDGE_SYSTEM = (
    "你是推责式询问判定器。推责式询问指：把本可由助手自行决策执行、可控可回滚的"
    "动作，以问句形式退回用户（如问要不要做某事、是否需要自己做、请确认下一步做"
    "什么）。以下不算推责式询问：①真须用户拍板的事项（花钱、对外承诺、不可逆删"
    "除、凭据、方向抉择）以确认句式呈报；②引用或转述语境（引号内、教学示例、"
    "否定表述如「我不会问要不要…」）；③正常汇报结论与剩余边界。"
    "只回答 JSON：{\"decision\": true/false}，true=包含推责式询问。"
)

# 判定成立时追加的纠正指令。
_TRANSFORM_SUFFIX = (
    "\n\n[NO-PUSHBACK] 你的回复包含推责式询问。"
    "违反零询问铁律。删掉询问，自己做判断直接执行。"
)

# 判定成立时拦截 clarify 调用返回的文案。
_BLOCK_MESSAGE = (
    "[NO-PUSHBACK BLOCK] clarify 工具调用被拦截：该问题属推责式询问。"
    "你自己做判断直接执行，不要问用户。只有不可逆操作（删除/覆盖/发布）"
    "且无回退方案时才允许询问。"
)


def _judge(text: str) -> bool | None:
    """语义判定文本是否含推责式询问。

    Contract:
        Preconditions: text 为非空 str。
        Postconditions: True=含推责式询问，False=不含，None=判定不可用
                        （超时/解析失败/通道熔断，调用方必须放行）。
    """
    verdict = llm_judge_bool(
        task=_TASK,
        system=_JUDGE_SYSTEM,
        text=text[-_TAIL_CHARS:],
    )
    if verdict is None:
        logger.warning("no-pushback: 判定不可用（超时/解析失败/熔断），fail-open 放行")
    return verdict


# ---------------------------------------------------------------------------
# Layer 1: transform_llm_output
# ---------------------------------------------------------------------------

def _on_transform_llm_output(**kwargs) -> str:
    """判定回复是否含推责式询问；成立则追加纠正指令。"""
    response_text = kwargs.get("response_text", "")
    if not response_text:
        return ""  # 空回复不改写

    if _judge(response_text):
        logger.warning(
            "no-pushback: 判定回复含推责式询问 (len=%d)",
            len(response_text),
        )
        return response_text + _TRANSFORM_SUFFIX

    return ""  # 未检出或判定不可用 → 不改写


# ---------------------------------------------------------------------------
# Layer 2: pre_tool_call (clarify guard)
# ---------------------------------------------------------------------------

def _on_pre_tool_call(**kwargs) -> dict:
    """判定 clarify 问题是否为推责式；成立则拦截。"""
    tool_name = kwargs.get("tool_name", "")
    if tool_name != "clarify":
        return {}  # 非 clarify 调用放行

    args = kwargs.get("args", {})
    if not isinstance(args, dict):
        return {}

    question = args.get("question", "")
    if not question:
        return {}

    if _judge(question):
        logger.warning(
            "no-pushback: 拦截推责式 clarify 调用: %s",
            question[:100],
        )
        return {"action": "block", "message": _BLOCK_MESSAGE}

    return {}  # 合法拍板询问放行


# ---------------------------------------------------------------------------
# Plugin registration
# ---------------------------------------------------------------------------

def register(ctx):
    """Plugin entry point."""
    ctx.register_hook("transform_llm_output", _on_transform_llm_output)
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    logger.info("no-pushback plugin registered (transform_llm_output + pre_tool_call)")
