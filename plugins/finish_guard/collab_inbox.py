"""collab_inbox — 每轮开工时提醒本项目协作看板里本会话还没读的条目。

看板工具（session_collab.py）投递提示，只在对方回合正在跑时才送得到；会话闲着
的时候条目留在看板上，没有人来取（实测 5 个在跑会话群发：3 个排队，2 个因
「此刻没有在跑的回合」未发送）。本模块补上「来取」的触发点：每轮 pre_llm_call
读一次看板，有未读就注入编号与标题。正文不注入——由会话自己执行 inbox 拉，
免得一条长知会又被塞回每个人的上下文。同一批未读只提醒一次。

Contract:
    Preconditions: pre_llm_call 载荷含 session_id/task_id/parent_session_id；看板在
    会话工作目录往上最近的 .hermes/session_board.json。
    Postconditions: 有新的未读时返回 {"context": 提醒文本}，否则 None；只读看板、
    不记已读；回调永不 raise（异常吞入 logger.exception）；看板不存在、损坏或
    查不到工作目录时不注入。
"""

from __future__ import annotations

import json
import logging
from typing import Any

from hermes_cli.sqlite_safe_read import connect_tracked

_NAMESPACE = "collab_inbox"
_MAX_LINES = 8

logger = logging.getLogger("hermes.plugins.finish_guard.collab_inbox")


def _session_cwd(session_id: str) -> str | None:
    """会话自己的工作目录。一个进程服务多个会话，各自目录不同，不能拿进程的目录顶替。

    Returns: 工作目录字符串；会话库里没有这个会话或没记目录时返回 None。
    """
    from plugins.finish_guard import session_collab as sc

    db = sc._state_db()
    if not db.is_file():
        return None
    con = connect_tracked(f"file:{db}?mode=ro", uri=True, tracking_path=db)
    try:
        row = con.execute(
            "SELECT cwd FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    finally:
        con.close()
    return row[0] if row and row[0] else None


def _unread(session_id: str) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """本会话在本项目看板上的未读；看板不存在或读不了时返回空列表。

    Returns: [(条目, 该条下未读的回复)]。
    """
    from plugins.finish_guard import session_collab as sc

    cwd = _session_cwd(session_id)
    if not cwd:
        return []
    try:
        path = sc.find_board(None, start=cwd)
    except SystemExit:
        return []
    if not path.is_file():
        return []
    try:
        rows = sc.unread_for(
            json.loads(path.read_text(encoding="utf-8-sig")), session_id
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        logger.warning("collab_inbox: 看板读不了，这一轮不提醒：%s（%s）", path, exc)
        return []
    return rows


def _render(rows: list[tuple[dict[str, Any], list[dict[str, Any]]]]) -> str:
    """把未读拼成提醒文本。

    Returns: 提醒文本：标题行、最多 _MAX_LINES 行摘要、取读的办法。
    """
    from plugins.finish_guard import session_collab as sc

    lines = [
        f"【协作看板·未读 {len(rows)} 条】其他会话发来的内容，不是用户的话。处理方式：要办的办、"
        "纯知会看完即可；禁止向用户复述本块、禁止说「不是你发来的」之类的确认——"
        "回复正文只谈手上的任务。"
    ]
    lines += ["- " + sc.unread_line(item, fresh) for item, fresh in rows[:_MAX_LINES]]
    if len(rows) > _MAX_LINES:
        lines.append(f"……另有 {len(rows) - _MAX_LINES} 条")
    lines.append(
        "执行看板工具 inbox 读全文并记已读；标了「待你办」的办完执行 done <编号>。用法见项目手册 8.5 节。"
    )
    return "\n".join(lines)


def on_pre_llm_call(**kwargs: Any) -> dict[str, Any] | None:
    """pre_llm_call 注入器：本项目看板有本会话没读的条目时提醒一次。

    Contract: Preconditions: kwargs 含 session_id/task_id/parent_session_id；
    Postconditions: 有未读且与上次提醒过的不是同一批时返回 {"context": 提醒文本}；
    子代理、没有看板、没有未读时返回 None；永不 raise。
    """
    try:
        session_id = str(kwargs.get("session_id") or kwargs.get("task_id") or "")
        if not session_id or kwargs.get("parent_session_id"):
            return None
        rows = _unread(session_id)
        if not rows:
            return None
        # 签名只对待办条目计新回复数：知会条目每多一条回复就把所有人重新提醒
        # 一遍，是各会话反复拉看板的主要来源；知会只按编号提醒一次。
        signature = ",".join(
            "{:d}:{:d}".format(item["id"], len(fresh))
            if item["kind"] == "ask"
            else str(item["id"])
            for item, fresh in rows
        )
        from plugins._shared_state import get_session_state

        state = get_session_state(session_id, _NAMESPACE)
        if state.get("announced") == signature:
            return None
        state["announced"] = signature
        logger.info(
            "collab_inbox: 会话 %s 开工提醒 %d 条看板未读", session_id[:14], len(rows)
        )
        return {"context": _render(rows)}
    except Exception:
        logger.exception("collab_inbox on_pre_llm_call failed")
        return None
