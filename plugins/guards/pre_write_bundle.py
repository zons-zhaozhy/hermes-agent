"""四道「写前检查」的聚合入口：一次 pre_tool_call 里按序跑完，命中的提醒合成一条。

为什么要有这个文件
    pre_write、duplicate_check、coding_standards、test_probe 都在 pre_tool_call 上各自独立
    注册、各自返回一条通知：写一次文件，模型要读四条不同格式的提醒，同一条门禁的结论在
    同一次调用里被说了两遍（pre_write 还会再调一次 read_think_gate 的判定）。这里把四道
    判定放在一次调用里顺序执行，命中结果拼成一条通知，判定逻辑本身一个字不改。

Contract:
    Preconditions: 四道判定函数都是 ``**kwargs -> Optional[dict]`` 形状（与既有实现一致）。
    Postconditions: 一条写工具调用最多产出一条聚合通知；四道都没命中返回 None；
    某一道抛异常时其余三道照常给结论（异常记 warning，不让一道坏掉拖垮全部）。
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# 本次调用命中的各道提醒正文（按顺序）。读它的只有测试和下面的拼接。
_LAST_SECTIONS: list[str] = []


def _last_sections() -> list[str]:
    """上一次 ``run_checks`` 命中的各道提醒正文（测试用）。"""
    return list(_LAST_SECTIONS)


def run_checks(
    checks: list[Callable[..., Any]],
    *,
    tool_name: str = "",
    args: Optional[dict[str, Any]] = None,
    tool_call_id: str = "",
    session_id: str = "",
    cwd: str = "",
) -> Optional[dict[str, Any]]:
    """按序跑几道写前判定，把命中的结果合成一条。

    Contract:
      Preconditions: ``checks`` 的每个元素都是 pre_tool_call 形状的回调。
      Postconditions: 全未命中返回 None；命中时返回一条 ``{"action": "block", "message": ...}``，
      但**分档**：``action == "block"`` 的 verdict 视为「必须停下」的拦截，置顶单独成节；其余
      （无 action 的）视为提醒，归入末尾的「顺带提醒」节，不盖过拦截的份量；某一道抛异常记
      warning 后跳过。
    """
    global _LAST_SECTIONS
    hard: list[str] = []
    soft: list[str] = []
    for idx, check in enumerate(checks):
        try:
            verdict = check(tool_name=tool_name, args=args or {}, tool_call_id=tool_call_id,
                            session_id=session_id, cwd=cwd)
        except Exception:
            logger.warning("pre_write_bundle: 第 %d 道判定抛异常,已跳过", idx + 1, exc_info=True)
            continue
        if not isinstance(verdict, dict):
            continue
        message = verdict.get("message")
        if not (isinstance(message, str) and message.strip()):
            continue
        bucket = hard if str(verdict.get("action") or "").lower() == "block" else soft
        bucket.append(message.strip())
    _LAST_SECTIONS = hard + soft
    if not hard and not soft:
        return None
    if len(hard) == 1 and not soft:
        return {"action": "block", "message": hard[0]}
    body = hard + (["[顺带提醒 · 不拦这一次] 下面这些是顺带看到的，改完再继续：\n" + "\n\n".join(soft)]
                   if soft else [])
    if not hard:
        # 只有提醒：不给 action==block（调用方 _resolve_block_from_details 见到 block 就
        # 真拦下这次写入），也不能只放个 message 了事（调用方只认 block/approve，其余丢弃）。
        # 所以约定：notes 字段带回提醒正文，由聚合钩子挂进待发队列送到工具结果里。
        return {"notes": f"[写前检查 · 提醒] 这一次写 '{tool_name or '?'}' 顺带命中 "
                         f"{len(soft)} 项：\n\n" + "\n\n".join(body)}
    head = f"[写前检查] 这一次写 '{tool_name or '?'}' 被拦下。先处理下面的拦截项；提醒项排在后面，不构成拦截。\n\n"
    return {"action": "block", "message": head + "\n\n".join(body)}
