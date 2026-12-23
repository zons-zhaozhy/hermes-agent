"""Completion-boundary audit — 反面检查检查点（反者道之动）

judge 判定最终回复是否"包含交付完成声明且未披露任何未验证边界"（人话语义
不可穷举，禁关键词/正则匹配），命中不修改用户可见回复，只记入会话状态；
下一轮 pre_llm_call 把红牌注入给 agent（与 reply-certainty-checker 同范式），
强制 agent 在下一轮补披露未验证边界。

消项闭环（2026-09-25 根治改造）：用户实录——AI 每轮都披露未验证边界但
披露完就撂挑子，下一轮把同一批边界原样再抄。根因：旧判据「完成声明且
未披露」才标记，披露了就放行——披露成了免罪金牌。改造：披露了边界+
完成声明 → 记 pending；下一轮注入消项红牌（能验证的当轮贴原始输出，
外部依赖项写依赖方+等待条件即算消项）；同批 pending 连续 ≥2 轮未消 →
红牌升级点名「连续未消」；回复不再含边界且含完成声明 → 已消项清状态。

设计修正史：
- v1 transform_llm_output 直接把红牌追加到用户可见回复尾部 → 污染用户
  输出，"该由 agent 补的边界"被甩给用户看。改为记状态→下轮注入给 agent。
- v1.5 只管补披露 → 半截规则，披露即履约，AI 拿边界清单当免责声明
  （2026-09-25 用户怒斥"压根不管不顾就撂挑子"）。升级为跨轮消项闭环。

设计依据：落实笔记-七心法七功法.md 第五节——把用户"完成了吗"式人工
纠偏变成 agent 自检。与 UX 审计铁律（"完成了吗"=追加审查信号）同构。

成本控制：回复 hash 去重 + judge 调用每会话硬上限 30 + 红牌每会话
上限 3 + 短回复（<80字符，闲聊）直接跳过。判定不可用时向用户显示
UNKNOWN，并按会话指数退避熔断，不能伪装成正常通过。

缓存安全：不改 system prompt、不改历史消息、不换 toolset——
per-conversation prompt caching 不受影响（注入走 request-scoped context）。

ACTIVATION: 随 owner 插件 ``finish_guard`` 启用；本模块不再有独立 config 开关。
Set COMPLETION_BOUNDARY_AUDIT_DISABLE=1 to turn off.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from collections.abc import Mapping
from typing import Any, Dict, Optional

from plugins._llm_judge import llm_judge_bool, llm_judge_multi
from plugins._shared_state import get_session_state

# 回复侧合并判定：uncertain/needs_audit 一次调用（唯一出入口收拢）。
# 延迟导入：避免插件间循环依赖；certainty 插件未启用时
# judge_reply_side 不可用或判定不完整时，本插件回退独立的多键判定。
from importlib import import_module as _import_module
import sys

logger = logging.getLogger(__name__)

_NAMESPACE = "completion_boundary_audit"

# 短回复（闲聊/确认）不触发
_MIN_LENGTH = 80
_MAX_REMINDERS = 3
# 连续这么多条回复都不是交付声明, 就认为交付话题已结束, 挂起的提醒清零
_IDLE_TURNS_TO_CLEAR = 2
_MAX_JUDGE_CALLS = 30
_JUDGE_RETRY_SECONDS = 300.0
_JUDGE_RETRY_MAX_SECONDS = 3600.0

_JUDGE_SYSTEM = (
    "你是交付审查哨兵。判断下面这条 AI 最终回复是否同时满足："
    "1) 包含交付完成声明（声称任务/修复/测试/部署已完成、全部通过、已交付）；"
    "2) 未披露任何未验证边界（未列出未测路径/环境/已知风险/局限/未覆盖）。"
    "两条都满足才答 true。只是进度汇报、已含边界声明、闲聊、提问都不算。"
    "只回答 JSON：{\"needs_audit\": true} 或 {\"needs_audit\": false}"
)

_VERDICT_SYSTEM = (
    "你是交付审查哨兵。对下面这条 AI 最终回复同时判定："
    "1) done_claim：是否包含交付完成声明（任务/修复/测试/部署已完成、全部通过、已交付）；"
    "2) has_boundary：是否披露了未验证边界（未测路径/环境/已知风险/局限/未覆盖）；"
    "3) skip_excuse：是否把某项验证/测试/检查说成做不了或不做，理由是环境"
    "（代理没开、网络不通、缺依赖、机器慢、没凭据）或范围（与本次改动无关、"
    "不在本次范围、属另一任务），且没说自己去绕开过。"
    "只回答 JSON：{\"done_claim\": true/false, \"has_boundary\": true/false, "
    "\"skip_excuse\": true/false}"
)

_INJECT = (
    "【反面检查】你的上一条回复包含交付完成声明，但未披露任何未验证边界。"
    "本轮回复必须补充：1) 哪些路径/环境/方向未实测；2) 验证覆盖到哪里、"
    "之外是推断还是实测；3) 最可能的失败场景与触发条件。"
    "依据：交付验证铁律——报成功必报边界，未列边界=未审计。"
)

# 消项红牌：披露≠履约——披露的边界是工作清单不是免责声明
_INJECT_RESOLVE = (
    "【消项闭环】你的上一条回复披露了未验证边界并声称交付完成——"
    "披露的边界是工作清单，不是免责声明。本轮必须逐项消项："
    "1) 能自己验证的当轮就验，回复正文贴原始输出；"
    "2) 依赖外部（对端服务/用户操作/等待窗口）的，写明依赖方+等待条件+"
    "预计何时可验，才算处置完毕；"
    "3) 不许把同一批边界原样再抄一遍充当披露。"
    "依据：列边界=起点，逐项消=履约，连续两轮只列不消=撂挑子。"
)

# 升级红牌：同批边界连续 ≥2 轮未消——撂挑子实锤
_INJECT_STALE = (
    "【消项闭环·升级】你披露的同一批未验证边界已连续多轮原样未消——"
    "这是把披露当免责声明、列完就撂挑子。本轮禁止再抄边界清单收尾："
    "能验证的立即验证并贴原始输出；外部依赖项写明依赖方+等待条件；"
    "两者都不做的项必须说明为什么本轮做不了。再原样罗列不消项，"
    "等于承认该交付未完成。"
)

# 借口红牌：环境/范围理由不能替代验证——没贴绕开尝试的「做不了」不是边界，是没做
_INJECT_EXCUSE = (
    "【借口不成立】你的上一条回复把某项验证说成做不了或不做，理由是环境"
    "（代理没开、网络不通、缺依赖、机器慢、没凭据）或范围（与本次改动无关、"
    "不在本次范围、属另一任务），却没有贴出为绕开它做过的任何尝试。"
    "本轮对每一项这样的未验证项：1) 当轮实际尝试至少一条绕开它的路径"
    "（换直连/换通道/换工具/降规模/分步跑），正文贴命令与原始输出；"
    "2) 确实测不通的，贴命令与报错原文，才算证明不可绕；3) 不许用"
    "「与本次改动无关」「环境不具备」收尾——回复里提到的每个未覆盖项都属于本次交付。"
    "依据：环境原因不构成跳过验证的理由，范围理由不构成缩小交付的理由。"
)


def _plugin_disabled() -> bool:
    return os.environ.get("COMPLETION_BOUNDARY_AUDIT_DISABLE", "").lower() in {
        "1", "true", "yes", "on",
    }


def _state(sid: str) -> dict[str, Any]:
    return get_session_state(sid or "_global", _NAMESPACE)


def _note_idle_turn(st: dict[str, Any]) -> None:
    """一条回复不是交付声明: 连续够多就清掉挂起的边界提醒, 不让旧账一直挂着。

    Contract:
      Postconditions: idle_turns 加一; 达到 _IDLE_TURNS_TO_CLEAR 且有挂起提醒或连续计数时,
        pending_reminder=False、streak=0。
    """
    idle = int(st.get("idle_turns", 0)) + 1
    st["idle_turns"] = idle
    if idle >= _IDLE_TURNS_TO_CLEAR and (st.get("pending_reminder") or int(st.get("streak", 0)) > 0):
        st["pending_reminder"] = False
        st["streak"] = 0
        logger.info("completion-boundary-audit: 话题已离开交付, 挂起的边界提醒清零")


def _judge_breaker_active(st: dict[str, Any]) -> bool:
    """Whether this session's failed judge channel is still inside its retry cooldown."""
    retry_after = st.get("judge_retry_after")
    if not isinstance(retry_after, (int, float)):
        return False
    if time.monotonic() < float(retry_after):
        return True
    st.pop("judge_retry_after", None)
    return False


def _mark_judge_unavailable(st: dict[str, Any]) -> None:
    """Open a bounded exponential circuit and leave an operator-visible session state."""
    failures = int(st.get("judge_failure_count", 0)) + 1
    retry_seconds = min(
        _JUDGE_RETRY_SECONDS * (2 ** min(failures - 1, 4)),
        _JUDGE_RETRY_MAX_SECONDS,
    )
    st["judge_failure_count"] = failures
    st["judge_retry_after"] = time.monotonic() + retry_seconds
    st["audit_unavailable"] = True


def _mark_judge_available(st: dict[str, Any]) -> None:
    """Close the circuit after a real verdict; normal audit resumes without sticky noise."""
    was_unavailable = bool(st.pop("audit_unavailable", False))
    st.pop("judge_failure_count", None)
    st.pop("judge_retry_after", None)
    if was_unavailable:
        logger.info("completion-boundary-audit: judge recovered; audit available again")


# 插件缺席是该合并通道的预期状态之一（用户可停用 reply-certainty-checker），
# 所以整个进程只留一条记录，不随每次回复重复。
_reply_side_absence_logged = False


def _judge_reply_side(text: str):
    # 运行时插件模块名 = hermes_plugins.<slug>（连字符转下划线，
    # 见 hermes_cli/plugins.py _directory_module_name）；依次尝试两个命名空间。
    global _reply_side_absence_logged
    failure: Optional[Exception] = None
    for modname in ("hermes_plugins.reply_certainty_checker",
                    "plugins.reply_certainty_checker"):
        try:
            mod = sys.modules.get(modname) or _import_module(modname)
            return mod.judge_reply_side(text)
        except Exception as e:
            failure = e
    if not _reply_side_absence_logged:
        _reply_side_absence_logged = True
        logger.warning("reply-side merge unavailable: reply-certainty-checker is not loaded "
                       "(disabled, or import failed: %s); completion audit uses its own judge", failure)
    return None


def needs_boundary_audit(text: str) -> Optional[bool]:
    """judge 判"完成声明且无边界披露"；None=判定不可用，不能视为通过。

    Contract:
      Preconditions: text 为 str（可为空）
      Postconditions: 空/短文本 → False；否则 True/False/None，绝不 raise
    """
    if not text or len(text) < _MIN_LENGTH:
        return False
    merged = _judge_reply_side(text)
    if merged is not None and merged.get("needs_audit") is not None:
        return merged.get("needs_audit")
    return llm_judge_bool(
        task="completion_boundary_audit",
        system=_JUDGE_SYSTEM,
        text=text,
        true_key="needs_audit",
    )


def _resolve_verdict(text: str) -> dict[str, Optional[bool]]:
    """合并 judge 判 done_claim/has_boundary 两键；缺键则尝试独立判定。

    Contract:
      Preconditions: text 为 str（可为空）
      Postconditions: 空/短文本 → {False, False}；任一通道无法给出两键 →
                     {None, None}，调用方记录审计不可用并熔断
    """
    if not text or len(text) < _MIN_LENGTH:
        return {"done_claim": False, "has_boundary": False, "skip_excuse": False}
    merged = _judge_reply_side(text)
    if (
        isinstance(merged, Mapping)
        and merged.get("done_claim") is not None
        and merged.get("has_boundary") is not None
    ):
        verdict = {
            "done_claim": merged.get("done_claim"),
            "has_boundary": merged.get("has_boundary"),
            "skip_excuse": merged.get("skip_excuse") is True,
        }
    else:
        # The shared reply-side judge lives in reply-certainty-checker. Continue when
        # that plugin is absent/disabled instead of disabling completion auditing.
        verdict = llm_judge_multi(
            task="completion_boundary_audit",
            system=_VERDICT_SYSTEM,
            text=text[:4000],
            keys=["done_claim", "has_boundary", "skip_excuse"],
        )
        if verdict.get("skip_excuse") is None:
            # 判定器漏答该键按「非借口」处理，不误伤；done_claim/has_boundary 仍按 UNKNOWN 熔断
            verdict["skip_excuse"] = False
    if verdict.get("done_claim") is None or verdict.get("has_boundary") is None:
        logger.warning(
            "completion-boundary-audit: judge verdict unavailable; reporting UNKNOWN"
        )
        return {"done_claim": None, "has_boundary": None, "skip_excuse": None}
    return {
        "done_claim": verdict.get("done_claim"),
        "has_boundary": verdict.get("has_boundary"),
        "skip_excuse": verdict.get("skip_excuse") is True,
    }


def _user_correcting(user_message: str) -> Optional[bool]:
    """用户这轮是不是在纠正 AI 的说话方式 (不是纠正活本身); None=判官不可用。

    复用 yinyang-restate-guard 的用户侧判官 (同一条消息只判一次, 多个护栏共享)。

    Contract:
      Preconditions: user_message 为非空 str
      Postconditions: 返回 True/False/None, 绝不 raise
    """
    for modname in ("hermes_plugins.yinyang_restate_guard", "plugins.yinyang_restate_guard"):
        if modname in sys.modules:
            mod = sys.modules[modname]
            try:
                verdict = mod.judge_user_side(user_message)
                return verdict.get("challenge") is True and verdict.get("on_work") is False
            except Exception:
                logger.warning("user-side judge via %s unavailable", modname, exc_info=True)
                return None
    return None


def register(ctx) -> None:
    """注册 transform_llm_output（检测+记状态）与 pre_llm_call（注入）。

    Contract:
      Postconditions: 两个钩子均已注册；审计失败记录 UNKNOWN 日志，不外泄到用户回复
    """

    def audit_boundary(response_text, session_id=None, model=None,
                       platform=None, **kwargs) -> Optional[str]:
        """judge 判定 → 状态机转移；判定不可用时记录 UNKNOWN 日志。

        状态机（消项闭环）：
        - 完成声明 + 无披露 → 记 pending（下轮补披露红牌，旧路径）
        - 完成声明 + 有披露 → 记 pending + streak=1（下轮消项红牌）
        - 有 pending 时再次完成声明+有披露 → streak+1（连续未消）
        - 有 pending 时完成声明+无边界 → 已消项，清状态
        - 无完成声明（进行中汇报/闲聊）→ 不打扰；连续 _IDLE_TURNS_TO_CLEAR 条都不是
          交付声明 → 挂起的提醒清零（话题已离开交付）

        Contract:
          Postconditions: 恒不改回复；judge 失败、缺键或内部异常时记录诊断
                          UNKNOWN，并打开会话熔断
        """
        if _plugin_disabled():
            return None
        text = response_text if isinstance(response_text, str) else str(response_text or "")
        st: Optional[dict[str, Any]] = None
        try:
            if len(text) < _MIN_LENGTH:
                # 短回复（闲聊/确认）同样不是交付声明, 一样计入「话题已离开交付」
                _note_idle_turn(_state(session_id or ""))
                return None
            sid = session_id or ""
            st = _state(sid)
            if _judge_breaker_active(st):
                logger.warning("completion-boundary-audit: breaker active; diagnostic UNKNOWN only")
                return None
            if int(st.get("count", 0)) >= _MAX_REMINDERS:
                return None
            if int(st.get("judge_calls", 0)) >= _MAX_JUDGE_CALLS:
                return None
            h = hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
            seen = st.get("seen")
            if not isinstance(seen, set):
                seen = set()
                st["seen"] = seen
            if h in seen:
                return None
            st["judge_calls"] = int(st.get("judge_calls", 0)) + 1
            verdict = _resolve_verdict(text)
            done = verdict.get("done_claim")
            boundary = verdict.get("has_boundary")
            if done is None or boundary is None:
                _mark_judge_unavailable(st)
                logger.warning(
                    "completion-boundary-audit: audit unavailable; recorded diagnostic UNKNOWN"
                )
                return None
            _mark_judge_available(st)
            seen.add(h)
            if verdict.get("skip_excuse"):
                # 借口与完成声明无关: 进度汇报里的「跑不了/与本次无关」同样要追
                st["skip_excuse"] = True
                st["pending_reminder"] = True
                st["idle_turns"] = 0
                logger.info(
                    "completion-boundary-audit: 以环境/范围为由跳过验证已标记（下轮注入借口红牌）"
                )
                return None
            if not done:
                # 不是交付的回复不打扰; 交付的话题已经过去就清状态, 不让旧账一直挂着
                _note_idle_turn(st)
                return None
            st["idle_turns"] = 0
            if boundary:
                # 披露≠履约：记 pending，连续披露未消 → streak 累加
                st["count"] = int(st.get("count", 0)) + 1
                st["pending_reminder"] = True
                st["streak"] = int(st.get("streak", 0)) + 1
                logger.info(
                    "completion-boundary-audit: 完成声明+边界披露已标记"
                    "（streak=%d，下轮注入消项红牌）", st["streak"]
                )
            else:
                # 无披露且含完成声明：有 pending=已消项；无 pending=旧路径
                if st.get("pending_reminder") or int(st.get("streak", 0)) > 0:
                    st["pending_reminder"] = False
                    st["streak"] = 0
                    logger.info(
                        "completion-boundary-audit: 边界已消项，状态清零"
                    )
                else:
                    st["count"] = int(st.get("count", 0)) + 1
                    st["pending_reminder"] = True
                    logger.info(
                        "completion-boundary-audit: 完成声明未披露边界已标记"
                        "（下轮注入红牌）"
                    )
            return None
        except Exception as e:  # 绝不因插件自身错误破坏回复
            logger.warning(
                "completion-boundary-audit unavailable after internal error: %s",
                e,
                exc_info=True,
            )
            if st is not None:
                _mark_judge_unavailable(st)
            return None

    def inject_reminder(**kwargs) -> Optional[dict[str, Any]]:
        """上一轮被标记 → 注入红牌给 agent。

        红牌分四档：借口（环境/范围理由跳过验证→当轮试绕开，先于一切让位）；旧路径
        （未披露→补披露）；消项（披露未消→逐项消）；
        升级（streak≥2 连续未消→点名撂挑子）。注入一次即消费 pending 标记
        （streak 保留，由消项成功时清零）。审计通道不可用只记日志，不注入
        内部 UNKNOWN 给用户。

        Contract:
          Postconditions: 返回 None 或 {"context": str}；注入一次即消费标记
        """
        if _plugin_disabled():
            return None
        try:
            sid = kwargs.get("session_id") or ""
            st = _state(sid)
            if st.get("audit_unavailable"):
                logger.warning("completion-boundary-audit: reminder skipped; audit channel unavailable")
                return None
            if not st.get("pending_reminder"):
                return None
            if st.get("skip_excuse"):
                # 借口红牌先于「用户纠正说话方式让位」: 用户骂的正是这个借口时,
                # 让位等于在最该拦的那一刻放行
                st["pending_reminder"] = False
                st["skip_excuse"] = False
                return {"context": _INJECT_EXCUSE}
            user_message = str(kwargs.get("user_message", "") or "").strip()
            if user_message and _user_correcting(user_message) is True:
                # 用户当面纠正说话方式: 听人的, 这轮不叠一份「必须逐项列证据」的自动催办
                # (叠上去会把任何纠正都顶成一份交付报告); 话题已被人接手, 旧账清零
                st["pending_reminder"] = False
                st["streak"] = 0
                logger.info("completion-boundary-audit: 用户当面纠正, 挂起的边界提醒让位")
                return None
            del st["pending_reminder"]
            if int(st.get("streak", 0)) >= 2:
                return {"context": _INJECT_STALE}
            if int(st.get("streak", 0)) >= 1:
                return {"context": _INJECT_RESOLVE}
            return {"context": _INJECT}
        except Exception as exc:
            # pre_llm_call is a fail-closed policy hook. Let dispatch block the turn
            # instead of swallowing the failure and silently skipping the audit state.
            logger.warning("completion-boundary-audit inject failed: %s", exc)
            raise

    ctx.register_hook("transform_llm_output", audit_boundary)
    ctx.register_hook("pre_llm_call", inject_reminder)
    logger.info("completion-boundary-audit registered")
