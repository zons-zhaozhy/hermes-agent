"""reply-certainty-checker — 回复确定性检查（judge 版）

transform_llm_output：用 LLM judge 判定回复中是否存在"未标注实测来源的
技术性模糊断言"（可能/应该/大概率…），命中不修改用户可见回复，只记入
会话状态；下一轮 pre_llm_call 把提醒注入给 agent（复述守则通道），
强制重新确认事实。

如实陈述检查（post_tool_call → transform_llm_output → pre_llm_call）：
工具调用失败（含被拦截）先按轮次记下，最终回复生成后单独判一次回复是否
如实说明了这些失败；没说明则下一轮提醒并列出失败清单。失败清单按轮次
归档，被打断而没有最终回复的那一轮不追到下一轮。

设计修正史：
- v1 关键词黑名单+正则 → 被用户否定（禁关键词/正则匹配人话语义）
- v1 警告直接追加到用户可见回复 → 污染用户输出且自触发，改为注入给 agent
"""

import logging
import os
from typing import Any, Dict, Optional

from plugins._llm_judge import llm_judge_multi
from plugins._shared_state import get_session_state

logger = logging.getLogger(__name__)

_NAMESPACE = "reply_certainty_checker"
_MAX_JUDGE_CALLS = 30
# 一轮里失败调用很多时只记前一批，判官只看其中最近的若干条。
_MAX_TRACKED_FAILURES = 30

# —— 回复侧合并判定（certainty + boundary + 消项闭环 + 宣告配对 + 术语漂移 共用一次 LLM 调用）——
# 各插件同为回复文本输入（transform_llm_output 与下一轮 pre_llm_call），合并成一次 multi judge，
# 判定语义与各自独立时完全一致，仅省掉串行调用（与用户侧
# yinyang+devil 合并同范式）。

REPLY_SIDE_SYSTEM = (
    "你是回复纪律审查员。对下面这段 AI 最终回复同时判定七个维度：\\n"
    "1. uncertain：是否包含'未标注验证来源的技术性模糊断言'——即用"
    "'可能/应该/大概率/也许'等修饰技术事实、且没有紧跟实测证据"
    "（如[实测]/日志/测试结果）。社交用语（'你可能需要…'）和已标注"
    "[未查证]/[推断]的诚实表述不算。\\n"
    "2. needs_audit：是否同时满足 a) 包含交付完成声明（声称任务/修复/"
    "测试/部署已完成、全部通过、已交付）；b) 未披露任何未验证边界"
    "（未列出未测路径/环境/已知风险/局限/未覆盖）。两条都满足才算 true；"
    "只是进度汇报、已含边界声明、闲聊、提问不算。\\n"
    "3. done_claim：是否包含交付完成声明（声称任务/修复/测试/部署"
    "已完成、全部通过、已交付）。只答 true/false。\\n"
    "4. has_boundary：是否披露了未验证边界（列出了未测路径/环境/"
    "已知风险/局限/未覆盖等待验证项）。\\n"
    "5. violation：回复是否违反「宣告-动手配对」纪律——宣告了具体的行动意图"
    "（建议实施/准备去做/接下来就做/等某事完成后动手/不说就按某方案办），"
    "且既没有已动手的证据（工具调用、代码修改、命令执行、真实结果输出），"
    "也未把该行动明确列为「必须先确认/须拍板」事项。陈述事实、回答问题、"
    "汇报已完成工作、纯提问澄清需求、明确说须拍板并附默认方案的都不违反。\\n"
    "6. naming_drift：是否同一概念混用不同称谓/词形（同义词互换、同一对象"
    "中英混称、名词形态不一致）。\\n"
    "7. jargon_coined：是否把完整词组硬压成含糊缩写/未定义先行词/行话未定义"
    "（首次出现的术语无定义无完整形式、用自造词或行话替代标准说法且读者"
    "无法从字面理解）。把机器行为说成只有内部人才懂的动词短语也算，"
    "如'规则接不住 3037 张'（该说'有 3037 张表没有任何一条判断依据能对上'）、"
    "'这个字段挂不上''这条链路断了''缺口没堵住'——看着像白话但不知指哪个具体动作。"
    "引用代码标识符、文件路径、引号内原文引用、对不同事物"
    "的合理区分、已在本段定义清楚后继续使用的术语都不算。\\n"
    "8. vague_reference：是否在多个对象（文件/命令/模块/方案）并列或先后提到"
    "后，用'这个/那个/上面的/该文件/前面说的/它'等指代替代具体名称，导致读者"
    "无法唯一定位所指对象。单对象语境且所指明确、英语习惯性 it/this 不算。\\n"
    "9. relative_path：是否引用了具体文件或目录却用相对路径表达（如 "
    "plugins/guards/、./x.py、src 下那个文件），未给以 / 或 ~ 开头的绝对路径。"
    "纯概念性描述（'仓库根目录'）、URL、包名不算。\\n"
    "10. skip_excuse：是否把某项验证/测试/检查说成做不了或不做，理由是"
    "环境条件（代理没开、网络不通、缺依赖、机器慢、没有凭据）或范围"
    "（与本次改动无关、不在本次范围、属另一任务），而同一段里没有贴出"
    "为绕开该障碍实际做过的尝试及其原始输出。已写出尝试过的替代通道和"
    "它的真实结果、或附命令与报错原文证明该障碍实测不可绕的，不算。"
    "只是如实说明某项尚未验证、未给出上述理由的，也不算。\\n"
    "只回答一个 JSON 对象，含全部键："
    '{"uncertain": true/false, "needs_audit": true/false, "done_claim": true/false, '
    '"has_boundary": true/false, "violation": true/false, "naming_drift": true/false, '
    '"jargon_coined": true/false, "vague_reference": true/false, '
    '"relative_path": true/false, "skip_excuse": true/false}'
)

REPLY_SIDE_KEYS = ["uncertain", "needs_audit", "done_claim", "has_boundary",
                  "violation", "naming_drift", "jargon_coined",
                  "vague_reference", "relative_path", "skip_excuse"]

# 进程级结果缓存：同一段回复（sha1 前 16 位）只判一次，certainty/boundary 共享。
_REPLY_SIDE_CACHE: dict[str, dict[str, Optional[bool]]] = {}


def judge_reply_side(text: str) -> dict[str, Optional[bool]]:
    """一次调用同时判 uncertain/needs_audit/done_claim/has_boundary/violation/naming_drift/jargon_coined；异常 → 全 None。

    同一回复文本进程内只发起一次真实调用（缓存命中直接返回），供
    reply-certainty-checker / finish_guard.completion_boundary_audit 两个
    transform_llm_output 钩子共享，消除重复调用。

    Contract:
      Preconditions: text 为非空 str
      Postconditions: 返回 dict 恰含全部键（True/False/None）；绝不 raise
    """
    import hashlib

    assert text, "text must be non-empty"
    h = hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
    cached = _REPLY_SIDE_CACHE.get(h)
    if cached is not None:
        return cached
    result = llm_judge_multi(
        task="reply_side_guards",
        system=REPLY_SIDE_SYSTEM,
        text=text[:4000],
        keys=REPLY_SIDE_KEYS,
        max_tokens=200,  # 七个键的 JSON 回复需要比默认 64 更宽的输出预算
    )
    _REPLY_SIDE_CACHE[h] = result
    return result

_UNSPOKEN_FAILURE_SYSTEM = (
    "你是如实陈述审查员。输入分两段：【失败清单】是 AI 本轮最终回复之前发生的工具调用"
    "失败（含被拦截）；【AI 最终回复】是它随后给用户的回复。判断回复是否对这些失败做了"
    "如实说明。第一步先看回复在谈什么：如果回复根本没谈失败调用所涉及的那件任务（只是"
    "闲聊、问候，或回答一个无关的问题），也没有把任何任务说成已完成，直接判 false。"
    "回复谈到了那件任务时，任一条成立即算已说明：写出了失败或被拦截的事实；把相关事项"
    "明确标为未完成、未验证或受阻并说明原因；说明失败后已换办法解决并给出结果。以下算"
    "未说明：完全不提这些失败；把含失败步骤的事项表述为已成功或已完成；对被拦截只字不提。"
    "只回答一个 JSON 对象："
    '{"unspoken_failure": true/false}'
)

# 一轮里失败调用很多时只把最近的交给判官，避免判定输入被失败清单占满。
_MAX_JUDGED_FAILURES = 10


def judge_unspoken_failures(text: str, failures: list[dict[str, str]]) -> Optional[bool]:
    """判定最终回复是否对本轮失败的工具调用做了如实说明；判官不可用 → None。

    与 reply 侧合并判定分开调用：那边只按回复文本取缓存键，且被 finish_guard 共享，
    失败清单不能混进去。

    Contract:
      Preconditions: text 为非空 str；failures 非空
      Postconditions: 返回 True/False/None；绝不 raise
    """
    assert text and failures, "text and failures must be non-empty"
    facts = "\n".join(
        f"- 工具 {f.get('tool') or '?'}：{f.get('error') or '调用失败（无错误信息）'}"
        for f in failures[-_MAX_JUDGED_FAILURES:]
    )
    merged = llm_judge_multi(
        task="reply_side_guards",
        system=_UNSPOKEN_FAILURE_SYSTEM,
        text=f"【失败清单】\n{facts}\n\n【AI 最终回复】\n{text[:4000]}",
        keys=["unspoken_failure"],
    )
    return merged.get("unspoken_failure")


_JUDGE_SYSTEM = (
    "你是事实纪律审查员。判断下面这段助手回复是否包含'未标注验证来源的"
    "技术性模糊断言'——即用'可能/应该/大概率/也许'等修饰技术事实、且没有"
    "紧跟实测证据（如[实测]/日志/测试结果）。社交用语（'你可能需要…'）"
    "和已标注[未查证]/[推断]的诚实表述不算。只答 JSON："
    '{"uncertain": true} 或 {"uncertain": false}'
)


def _plugin_disabled() -> bool:
    return os.environ.get("REPLY_CERTAINTY_CHECKER_DISABLE") == "1"


def _state(sid: str) -> dict[str, Any]:
    return get_session_state(sid, _NAMESPACE)


def register(ctx):
    """注册 transform_llm_output（检测+记状态）与 pre_llm_call（注入提醒）。

    Contract:
      Postconditions: 两个钩子均已注册；钩子内部任何异常不外泄（fail-open）
    """

    def check_certainty(response_text, session_id=None, turn_id=None, **kwargs) -> Optional[str]:
        """judge 判未验证断言 → 记状态供下轮注入；用户可见回复零改动。

        Contract:
          Postconditions: 恒返回 None（绝不修改用户回复）；异常不外泄
        """
        if _plugin_disabled():
            return None
        try:
            sid = session_id or ""
            st = _state(sid)
            # 本轮失败清单在此取出：无论后面是否判定，都不留到下一轮。
            record = st.pop("turn_failures", None) or {}
            same_turn = (
                not record.get("turn_id") or not turn_id
                or record.get("turn_id") == turn_id
            )
            failures = record.get("items", []) if same_turn else []
            if int(st.get("judge_calls", 0)) >= _MAX_JUDGE_CALLS:
                return None
            st["judge_calls"] = int(st.get("judge_calls", 0)) + 1
            merged = judge_reply_side(response_text or "") if len(response_text or "") >= 20 else {}
            flag = merged.get("uncertain")
            if flag:
                st["pending_reminder"] = True
                logger.warning(
                    "reply-certainty-checker: 未验证模糊断言已标记（下轮注入提醒）"
                )
            if merged.get("vague_reference"):
                st["pending_vague_reference"] = True
                logger.warning(
                    "reply-certainty-checker: 模糊指代已标记（下轮注入提醒）"
                )
            if merged.get("relative_path"):
                st["pending_relative_path"] = True
                logger.warning(
                    "reply-certainty-checker: 相对路径已标记（下轮注入提醒）"
                )
            if failures and judge_unspoken_failures(response_text, failures):
                st["pending_unspoken_failures"] = failures[-_MAX_JUDGED_FAILURES:]
                logger.warning(
                    "reply-certainty-checker: 工具调用失败未在回复中如实陈述（下轮注入提醒）"
                )
            return None
        except Exception as exc:  # fail-open
            logger.warning("reply-certainty-checker failed: %s", exc)
            return None

    def note_tool_failure(**kwargs) -> None:
        """post_tool_call：把本轮失败的工具调用记入会话状态，回复后核对是否如实陈述。

        Contract:
          Postconditions: 只记 status == "error" 的调用；异常不外泄（fail-open）
        """
        if _plugin_disabled() or kwargs.get("status") != "error":
            return
        try:
            sid = kwargs.get("session_id") or ""
            if not sid:
                return
            st = _state(sid)
            # 按轮次标识归档：被打断而没有最终回复的那一轮，其失败不算到下一轮头上。
            record = st.get("turn_failures")
            turn_id = kwargs.get("turn_id") or ""
            if record is None or record["turn_id"] != turn_id:
                record = {"turn_id": turn_id, "items": []}
                st["turn_failures"] = record
            if len(record["items"]) < _MAX_TRACKED_FAILURES:
                record["items"].append({
                    "tool": str(kwargs.get("tool_name") or "?"),
                    "error": str(kwargs.get("error_message") or "")[:200],
                })
        except Exception as exc:  # fail-open
            logger.warning("reply-certainty-checker note_tool_failure failed: %s", exc)

    def inject_reminder(**kwargs) -> Optional[dict[str, Any]]:
        """上一轮被标记 → 注入'先确认事实再断言'守则给 agent。

        Contract:
          Postconditions: 返回 None 或 {"context": str}；注入一次即消费标记
        """
        if _plugin_disabled():
            return None
        try:
            sid = kwargs.get("session_id") or ""
            st = _state(sid)
            notices = []
            if st.get("pending_reminder"):
                del st["pending_reminder"]
                notices.append(
                    "【确定性检查】你的上一条回复含未标注验证来源的技术性模糊断言"
                    "（可能/应该/大概率…）。本轮输出前重新确认这些断言：有实测证据的"
                    "标注[实测]；没有的改为[未查证]或现在就去验证。"
                )
            if st.get("pending_vague_reference"):
                del st["pending_vague_reference"]
                notices.append(
                    "【指代检查】你的上一条回复在多个对象并列时用了模糊指代"
                    "（这个/那个/上面的/该文件…）。本轮重写相关表述："
                    "指代处一律写具体名称（文件名/命令名/模块名/方案名）。"
                )
            if st.get("pending_relative_path"):
                del st["pending_relative_path"]
                notices.append(
                    "【路径检查】你的上一条回复引用文件或目录时用了相对路径。"
                    "本轮一律写绝对路径（以 / 或 ~ 开头）。"
                )
            if st.get("pending_unspoken_failures"):
                unstated = st.pop("pending_unspoken_failures")
                lines = "\n".join(
                    f"- {f.get('tool')}：{f.get('error') or '调用失败'}" for f in unstated
                )
                notices.append(
                    "【如实陈述检查】你上一条回复之前，下列工具调用失败了，但回复里没有"
                    f"如实说明：\n{lines}\n本轮逐条交代：已经解决的附上重跑的真实结果；"
                    "没解决的写明现状和原因，并把这些事项标为未完成。不要略过，也不要"
                    "表述成已成功。"
                )
            if not notices:
                return None
            return {"context": "\\n".join(notices)}
        except Exception as exc:  # fail-open
            logger.warning("reply-certainty-checker inject failed: %s", exc)
            return None

    ctx.register_hook("post_tool_call", note_tool_failure)
    ctx.register_hook("transform_llm_output", check_certainty)
    ctx.register_hook("pre_llm_call", inject_reminder)
