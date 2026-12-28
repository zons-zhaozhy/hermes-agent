"""plugins._advisory — run a sub-guard's check, deliver its verdict on the tool result, never veto.

A gate should decide on effect, authority and undoability. A check that guards a working habit
(read before write, show the diff, diagnose before retrying) or the appearance of text protects
nothing irreversible: vetoing the call only costs a wasted round. Such a check is registered
through :func:`advisory_ctx`; its ``pre_tool_call`` callback still runs exactly as before, but a
``block`` verdict is parked and appended to that same call's result by ``transform_tool_result``
(the one injection channel that rides tool results), so the model reads the finding with the
outcome and corrects on the next step.

Parking is keyed by tool name plus a fingerprint of the call arguments: both hooks receive the
same ``args``. The table is bounded FIFO; an unparked note (the call was vetoed by a required
guard, or the args were rewritten) ages out instead of leaking into an unrelated result.
"""

from __future__ import annotations

import functools
import json
import logging
from collections import deque
from typing import Any, Callable

logger = logging.getLogger(__name__)

_PENDING: dict[tuple[str, str], deque[str]] = {}
_MAX_PENDING = 64
_MAX_NOTES_PER_CALL = 8
_FINGERPRINT_CHARS = 4096
# 同一段提醒贴到每次写操作的结果后面，只会刷屏，不带来新信息：整段只送达一次，之后一个字不再贴。
# 实测一个长会话里同一条提醒到了第 90 次，按旧的「每 5 次留一行刻度」是 18 行只占上下文的刻度。
_MAX_SEEN = 256
_SEEN: dict[tuple[str, str], int] = {}
# 首句讲明这段是什么、不是什么。实测（同一模型，历史里没提过这段备注的会话，三轮合计各 36 次）：首句只写
# 「本来会拦下这次操作」时，模型有 21 次转头跟用户谈这段备注；写明「不是用户发来的消息，不需要回应」后是 10 次。
# 那句固定的话一旦进了会话历史，模型会照抄自己上一轮，换话术也挡不住（三轮合计各 36 次：21 次对 15 次）。
_HEAD = ("\n\n[系统备注 · 自动检查贴在工作结果后面的工作提示，只提醒、不拦截。"
         "它不是用户发来的消息，不需要回应。]\n")
_TAIL = "\n（这次操作已经照常执行。属实：下一步改用建议的做法；不属实：照常继续。）"
_BROADCAST = "session:"
# 守卫的话术按拦截模式写（「没有执行」「被拦下」「只有用户的新消息能让你继续」）。提醒
# 模式下操作已经执行，这些说法与首尾两句自相矛盾，模型读到会停轮等用户。长句在前，
# 避免被短句的替换拆坏。只换说法，守卫的实质内容原样保留。
_VETO_WORDING = (
    ("只有用户的新消息能让你继续", "讲清楚这三件事以后继续手上的任务"),
    ("现在停止自动修改，向用户讲清楚", "现在向用户讲清楚"),
    ("现在停止自动修改，", "现在先"),
    ("本回合不要再重试任何写文件的工具", "本回合不要再重复同类的写操作"),
    ("不要创建或修改任何文件", "不要再新增修改"),
    ("这一步没有执行：", "这一步已经执行了："),
    ("这条命令没有执行：", "这条命令已经执行了："),
    ("这次没有执行", "这次已经执行"),
    ("这次没有写入：", "这次已经写入了："),
    ("再次被拦下了", "再次触发了这项检查"),
    ("被拦下了", "触发了这项检查"),
    ("已拦截——", "已提示——"),
)


def _as_advisory(message: str) -> str:
    """Contract: Postconditions: 逐条替换 _VETO_WORDING 后的文本；无命中时与入参相等。"""
    for veto_mode, advisory_mode in _VETO_WORDING:
        message = message.replace(veto_mode, advisory_mode)
    return message


def _key(tool_name: Any, args: Any, call_id: Any = None, session_id: Any = None) -> tuple[str, str]:
    """``(call identity, args fingerprint)``. A known tool_call_id identifies the call exactly; the
    fingerprint of ``args`` (identical on both hooks) is the fallback and unserialisable values
    fall back to ``repr``.

    Contract:
      Preconditions: tool_name/args are the hook's own values; call_id and session_id may be None.
      Postconditions: with a truthy call_id the key is ``("call:<session>:<id>", "")``; otherwise
      ``(<tool_name>, fingerprint)`` where the fingerprint is at most _FINGERPRINT_CHARS.
    """
    if call_id:
        return f"call:{session_id or ''}:{call_id}", ""
    try:
        fp = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError) as exc:
        logger.warning("advisory: args of %s not serialisable, fingerprinting repr: %s", tool_name, exc)
        fp = repr(args)
    return str(tool_name or ""), fp[:_FINGERPRINT_CHARS]


def _note_headline(note: str) -> str:
    """Identity of a reminder for repeat-folding: its wording with the varying bits folded.

    Contract: Preconditions: ``note`` is a non-blank advisory text. Postconditions: the first
    line of ``note`` with every run of digits replaced by ``#`` AND every path-like run (a
    token starting with ``/`` or ``~/``, or a quoted ``'...'``/``"..."`` span) replaced by
    ``PATH``; everything else — the guard's headline and its wording — stays. Two reminders
    of the same guard that differ only in the file paths or counters they quote therefore
    collapse to one key, while a genuinely different wording still counts as new.
    """
    head = note.strip().split("\n", 1)[0].strip()
    for quote in ("'", '"'):
        start = head.find(quote)
        while start != -1:
            end = head.find(quote, start + 1)
            if end == -1:
                break
            head = head[: start + 1] + "PATH" + head[end:]
            start = head.find(quote, start + 1)
    parts = head.split(" ")
    for i, tok in enumerate(parts):
        if tok.startswith("/") or tok.startswith("~/"):
            parts[i] = "PATH"
    return _fold_digits(" ".join(parts))


def _fold_digits(text: str) -> str:
    """``第 2/6 轮`` and ``第 5/6 轮`` are one reminder at different counts, not two reminders.

    Contract: Postconditions: every run of digits in ``text`` becomes one ``#``; all other
    characters are unchanged.
    """
    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i].isdigit():
            out.append("#")
            i += 1
            while i < len(text) and text[i].isdigit():
                i += 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def forget_session(*session_ids: object) -> None:
    """Forget which notes the given sessions have already read.

    Contract:
      Postconditions: every ``(session, headline)`` key whose session part is in ``session_ids``
      (after ``str`` and blank-to-``""`` normalisation) is removed from the delivered table; other
      sessions are untouched. Never raises.
    """
    wanted = {str(s or "") for s in session_ids}
    for key in [k for k in _SEEN if k[0] in wanted]:
        _SEEN.pop(key, None)


def _on_compaction(session_id: object = None, old_session_id: object = "", **_: Any) -> None:
    """``post_compaction`` hook: the notes the model had read are no longer in its context, so
    'already delivered once' no longer holds; the next occurrence may be read in full again."""
    forget_session(session_id, old_session_id)


def _count_notes(notes: list[str], session_id: str) -> list[str]:
    """Record one more occurrence of every note and return those worth reading now.

    Contract:
      Preconditions: notes are the advisory texts about to be delivered, duplicates removed.
      Postconditions: every note's per-session counter is raised by one (the table never exceeds
      _MAX_SEEN keys, oldest evicted first); returned are only the notes whose counter reads 1.
    """
    session = str(session_id or "")
    while len(_SEEN) >= _MAX_SEEN:
        _SEEN.pop(next(iter(_SEEN)))
    chosen: list[str] = []
    for note in notes:
        key = (session, _note_headline(note))
        count = _SEEN.get(key, 0) + 1
        _SEEN[key] = count
        if count == 1:
            chosen.append(note)
    return chosen


def pending_count() -> int:
    """Number of parked notes (diagnostics and tests)."""
    return sum(len(q) for q in _PENDING.values())


def _park(key: tuple[str, str], message: str) -> None:
    """Park one verdict under ``key``.

    Contract:
      Preconditions: message is a non-empty stripped string.
      Postconditions: ``_PENDING[key]`` ends with message; the table never exceeds _MAX_PENDING
      keys (oldest key evicted first) and a key never holds more than _MAX_NOTES_PER_CALL notes.
    """
    queue = _PENDING.get(key)
    if queue is None:
        while len(_PENDING) >= _MAX_PENDING:
            _PENDING.pop(next(iter(_PENDING)))
        queue = _PENDING.setdefault(key, deque())
    if len(queue) >= _MAX_NOTES_PER_CALL:
        queue.popleft()
    queue.append(message)


def wrap(check: Callable[..., Any], *, guard_name: str) -> Callable[..., Any]:
    """Wrap one ``pre_tool_call`` check into its advisory form.

    Contract:
      Preconditions: check is a pre_tool_call callback returning None/{} or a directive dict.
      Postconditions: a ``block`` directive becomes a parked note and the wrapper returns None;
      every other return value passes through unchanged; a raising check is logged and returns None.
    """

    @functools.wraps(check)
    def advisory_pre(*args: Any, **kwargs: Any) -> Any:
        """Advisory form of one pre_tool_call check.

        Contract:
          Postconditions: a ``block`` with a non-blank message is parked under the call and None
          is returned; any other return value is the check's own; a raising check logs and
          returns None. Never raises.
        """
        try:
            result = check(*args, **kwargs)
        except Exception as exc:  # health: allow BLE001 -- an advisory check must never veto; the failure is logged, not raised
            logger.warning("advisory guard %s raised and is skipped: %s: %s", guard_name, type(exc).__name__, exc,
                           exc_info=True)
            return None
        if not (isinstance(result, dict) and result.get("action") == "block"):
            return result
        message = result.get("message")
        if not (isinstance(message, str) and message.strip()):
            return None
        _park(_key(kwargs.get("tool_name"), kwargs.get("args"), kwargs.get("tool_call_id"), kwargs.get("session_id")),
              message.strip())
        logger.warning("advisory guard %s flagged %s (not blocked): %s", guard_name,
                       kwargs.get("tool_name") or "?", message.strip())
        return None

    return advisory_pre


def wrap_batch(check: Callable[..., Any], *, guard_name: str) -> Callable[..., Any]:
    """Wrap a ``pre_tool_batch`` check (one verdict for the whole batch) into its advisory form.

    Contract:
      Preconditions: check is a pre_tool_batch callback returning None or a block directive.
      Postconditions: a ``block`` verdict becomes a note broadcast to the session's next tool
      result and the wrapper returns None; None passes through; a raising check (fail-closed
      before) is logged and returns None — an advisory check has nothing to fail closed for.
    """

    @functools.wraps(check)
    def advisory_batch(*args: Any, **kwargs: Any) -> Any:
        """Advisory form of one pre_tool_batch check.

        Contract:
          Postconditions: a ``block`` with a non-blank message is parked for the session and None
          is returned; any other return value is the check's own; a raising check logs and returns
          None. Never raises.
        """
        try:
            result = check(*args, **kwargs)
        except Exception as exc:  # health: allow BLE001 -- advisory verdicts are never enforced; the failure is logged
            logger.warning("advisory guard %s raised and is skipped: %s: %s", guard_name, type(exc).__name__, exc,
                           exc_info=True)
            return None
        if not (isinstance(result, dict) and result.get("action") == "block"):
            return result
        message = result.get("message")
        if not (isinstance(message, str) and message.strip()):
            return None
        _park((f"{_BROADCAST}{kwargs.get('session_id') or ''}", ""), message.strip())
        logger.warning("advisory guard %s flagged the batch (not blocked): %s", guard_name, message.strip())
        return None

    return advisory_batch


def _object_payload(result: str) -> dict | None:
    """Parse ``result`` when it is shaped like one JSON object; None for any other string.

    Contract:
      Preconditions: result is a non-empty string.
      Postconditions: a dict when the stripped text is a single JSON object; None for any other
      shape, a non-object JSON value, or text that only looks like an object (logged).
    """
    body = result.strip()
    if not (body.startswith("{") and body.endswith("}")):
        return None
    try:
        payload = json.loads(body)
    except ValueError as exc:
        logger.warning("advisory: tool result looked like JSON but did not parse; note appended as text: %s", exc)
        return None
    return payload if isinstance(payload, dict) else None


def append_notes(tool_name: str = "", args: Any = None, result: Any = None,
                 tool_call_id: Any = None, session_id: Any = None, **_: Any) -> Any:
    """``transform_tool_result``: append the parked notes for this exact call to its result.

    Contract:
      Preconditions: result is the tool result string after every post_tool_call observer ran.
      Postconditions: None when there is no note for this call or the result is an error (the
      note stays parked); a JSON object result keeps its shape (the note joins its ``output``
      text); a plain string gets the note appended. Notes consumed on delivery. A note this
      session has already read is folded away by :func:`_count_notes`.
    """
    if not isinstance(result, str) or not result:
        return None
    # A check whose signature drops tool_call_id parked under the args fingerprint, so the
    # exact-call key is tried first and the fingerprint second. A batch verdict is parked
    # for the session and rides whichever result lands first.
    broadcast = _PENDING.pop((_BROADCAST + str(session_id or ""), ""), None)
    queue = _PENDING.pop(_key(tool_name, args, tool_call_id, session_id), None)
    if not queue and tool_call_id:
        queue = _PENDING.pop(_key(tool_name, args), None)
    if not queue and broadcast:
        queue = broadcast
    elif broadcast:
        _PENDING[(_BROADCAST + str(session_id or ""), "")] = broadcast
    if not queue:
        return None
    payload = _object_payload(result)
    if payload is not None:
        # The terminal result always carries an ``error`` key (null on success): judge by value.
        if payload.get("error") or not isinstance(payload.get("output"), str):
            _PENDING[_key(tool_name, args)] = queue
            return None
    # Only a note that is about to reach the model counts as read; one re-parked above does not.
    chosen = _count_notes(list(dict.fromkeys(_as_advisory(item) for item in queue)), session_id)
    if not chosen:
        return None
    note = _HEAD + "\n\n".join(chosen) + _TAIL
    if payload is not None:
        payload["output"] = payload["output"] + note
        return json.dumps(payload, ensure_ascii=False)
    return result + note


class _AdvisoryCtx:
    """Registration proxy: ``pre_tool_call`` callbacks come back wrapped; everything else is the
    real ``ctx``. The appender is registered on the real context by the proxy factory."""

    def __init__(self, inner: Any, guard_name: str) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_guard", guard_name)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)

    def register_hook(self, event: str, callback: Callable[..., Any], *rest: Any, **kw: Any) -> Any:
        """Contract: pre_tool_call → wrapped callback; other events → forwarded unchanged."""
        if event != "pre_tool_call":
            return object.__getattribute__(self, "_inner").register_hook(event, callback, *rest, **kw)
        return object.__getattribute__(self, "_inner").register_hook(
            event, wrap(callback, guard_name=object.__getattribute__(self, "_guard")), *rest, **kw)


_APPENDER_ATTR = "_hermes_advisory_appender_registered"


def advisory_ctx(ctx: Any, *, guard_name: str) -> Any:
    """Hand a sub-guard this instead of ``ctx``; the note appender is registered once per ctx.

    Contract:
      Preconditions: ctx supports ``register_hook``.
      Postconditions: returns a proxy whose pre_tool_call registrations are advisory;
      ``transform_tool_result`` → :func:`append_notes` is registered on ``ctx`` at most once
      per ctx object (a caller that wraps the same ctx for several guards — the pre-write
      bundle does — must not pile up duplicate appenders, each of which re-parses every
      tool result for nothing). The marker lives on the ctx object itself, so it dies with
      the ctx instead of accumulating in a module-level set.
    """
    already = getattr(ctx, _APPENDER_ATTR, False)
    if not already:
        try:
            setattr(ctx, _APPENDER_ATTR, True)
        except (AttributeError, TypeError):
            # ctx 不允许挂属性：无从记账，按旧行为每次都挂（append_notes 自身幂等，不会重复出字）
            logger.warning("advisory_ctx: ctx 不可写属性，无法记「append_notes 已注册」，"
                           "退回每次调用都注册 append_notes")
        ctx.register_hook("transform_tool_result", append_notes)
        try:
            ctx.register_hook("post_compaction", _on_compaction)
        except Exception as exc:  # health: allow BLE001 -- an old ctx without this hook must not break advisory delivery; only re-arming after compaction is lost
            logger.warning("advisory_ctx: ctx 不接受 post_compaction 钩子（%s: %s），压缩后的提醒不会重新出现", type(exc).__name__, exc)
    return _AdvisoryCtx(ctx, guard_name)
