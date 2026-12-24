"""The ``process_manage`` model tool: list, poll, read, wait on, write to and kill
terminal(background=true) processes held by the process registry."""

import json

from terminal_backends.process_registry import _redact_process_result, process_registry
from terminal_backends.process_registry_wait import process_deadline_floor
from tools.registry import registry, tool_error

# How many of the caller's processes an unknown-ID rejection names. Enough to recognise the
# right one; the full list is one action='list' away.
_NOT_FOUND_KNOWN_LIMIT = 8
_NOT_FOUND_COMMAND_CHARS = 80

PROCESS_SCHEMA = {
    "name": "process_manage",
    # The enum names the verbs; the description keeps only non-obvious semantics
    # (write-vs-submit is the one real trap: a lone \n on a Windows PTY is not Enter).
    # See #95681.
    "description": (
        "Poll, wait on, send input to, or kill terminal(background=true) processes. "
        "Completed results remain retrievable by session_id when resuming their owning conversation "
        "(up to 7 days, newest 64 results per profile; rolling output tail). "
        "poll: status + new output. log: full output, paged. wait: block "
        "until exit or timeout (partial output on timeout). write vs "
        "submit: submit appends Enter — use it to answer prompts; write "
        "sends raw bytes, no newline. close: EOF stdin. kill: terminate. "
        "handoff (subagents only): transfer a running process you started to your parent agent, which then "
        "receives its completion; `data` = one sentence on its purpose. Subagent-owned processes are otherwise "
        "killed when the subagent finishes and their notifications never reach the parent."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "poll", "log", "wait", "kill", "write", "submit", "close", "handoff"]
            },
            "session_id": {
                "type": "string",
                "description": "From terminal background output; any unique prefix works ('4dae' for proc_4dae56ca81f6). Required except for 'list'."
            },
            "data": {
                "type": "string",
                "description": "Stdin text for write/submit; purpose sentence for handoff."
            },
            "timeout": {
                "type": "integer",
                "description": "Max seconds for 'wait'.",
                "minimum": 1
            },
            "offset": {
                "type": "integer",
                "description": "Log line offset (default: last 200)."
            },
            "acknowledge": {"type": "boolean", "description": "'poll' on an exited process: you handled its result, so skip its notify_on_complete turn."},
            "limit": {
                "type": "integer",
                "description": "Max log lines.",
                "minimum": 1
            }
        },
        "required": ["action"]
    }
}


def _not_found(session_id: str, task_id) -> dict:
    """``not_found`` for *session_id*, plus the processes this caller may act on.

    A model that types a plausible-looking ``proc_xxxxxxxxxxxx`` from memory gets nothing
    from a bare "No process" and guesses again. The listing is exactly what ``action='list'``
    answers the same caller (``list_sessions`` ownership rule), so a process of another
    conversation stays indistinguishable from a missing one. A caller with no identity at
    all gets no listing: unscoped, ``list_sessions`` would name every process in the registry.
    """
    from tools.process_registry_access import caller_session_key
    result = {"status": "not_found", "error": f"No process with ID {session_id}"}
    session_key = caller_session_key() or None
    known = (process_registry.list_sessions(task_id=task_id, session_key=session_key, include_retained=True)
             if (task_id or session_key) else [])
    if not known:
        result["hint"] = ("No background process is tracked for this conversation; start one with "
                          "terminal(background=true) and use the ID it returns.")
        return result
    result["known_processes"] = [
        {"session_id": s["session_id"], "status": s["status"], "command": s["command"][:_NOT_FOUND_COMMAND_CHARS]}
        for s in known[:_NOT_FOUND_KNOWN_LIMIT]
    ]
    result["hint"] = ("Use a session_id from known_processes, or action='list' for the full list; "
                      "a process ID comes from the terminal(background=true) result, never from memory.")
    return result


def _list_processes(task_id) -> dict:
    # Also surface session-scoped background processes (e.g. a forgotten preview
    # server): they share the gateway session_key and can block session reset.
    from tools.process_registry_access import caller_session_key
    return {"processes": [
        _redact_process_result(p)
        for p in process_registry.list_sessions(
            task_id=task_id, session_key=caller_session_key() or None, include_retained=True)]}


# action -> (handler(session_id, args) -> dict, redact output?). Output-bearing
# actions are redacted; stdin actions return only status.
_SESSION_ACTIONS = {
    "poll": (lambda sid, a: process_registry.poll(sid, acknowledge=a.get("acknowledge") is True), True),
    "log": (lambda sid, a: process_registry.read_log(sid, offset=a.get("offset"), limit=a.get("limit", 200)), True),
    "wait": (lambda sid, a: process_registry.wait(sid, timeout=a.get("timeout")), True),
    "kill": (lambda sid, a: process_registry.kill_process(sid), True),
    "write": (lambda sid, a: process_registry.write_stdin(sid, str(a.get("data", ""))), False),
    "submit": (lambda sid, a: process_registry.submit_stdin(sid, str(a.get("data", ""))), False),
    "close": (lambda sid, a: process_registry.close_stdin(sid), False),
}


def _handle_process(args, **kw):
    action = args.get("action", "")
    # Coerce to string — some models send session_id as an integer
    session_id = str(args.get("session_id", "")) if args.get("session_id") is not None else ""
    if action == "list":
        return json.dumps(_list_processes(kw.get("task_id")), ensure_ascii=False)
    if action == "handoff":
        if not session_id:
            return tool_error("session_id is required for handoff")
        from tools.process_registry_handoff import handoff_process
        return json.dumps(handoff_process(session_id, args, kw.get("task_id")), ensure_ascii=False)
    if action in _SESSION_ACTIONS:
        if not session_id:
            return tool_error(f"session_id is required for {action}")
        from tools.process_registry_access import resolve_actionable
        allowed, session_id = resolve_actionable(session_id, kw.get("task_id"))
        if not allowed:
            return json.dumps(_not_found(session_id, kw.get("task_id")), ensure_ascii=False)
        handler, redact = _SESSION_ACTIONS[action]
        from tools.process_registry_wait_policy import apply_wait_poll_policy
        result = apply_wait_poll_policy(action, session_id, handler(session_id, args), kw.get("task_id"))
        return json.dumps(_redact_process_result(result) if redact else result, ensure_ascii=False)
    return tool_error(f"Unknown process action: {action}. Use: list, poll, log, wait, kill, write, submit, close, handoff")


registry.register(
    name="process_manage",
    toolset="terminal",
    schema=PROCESS_SCHEMA,
    handler=_handle_process,
    emoji="⚙️",
    deadline_floor=process_deadline_floor,
)
