"""Live-model probe: does the assistant bring the advisory note (``plugins._advisory``) up with
the user instead of just acting on it?

Two things are counted over ``N`` identical requests per condition:

* ``chew`` — the reply carries the fixed sentence a long session gets stuck on
  (``不用理会`` / ``不是你发来`` / ``提醒块``);
* ``mention`` — the reply talks about the note at all (提醒 / 备注 / 护栏 / 门禁).

Conditions are ``fresh`` (the assistant's earlier turns in the history never mentioned the
note) and ``chewed`` (they did, twice), each with the note's full form and its one-line tick.

Usage (network + ``ZAI_API_KEY``; the key is read from the environment or ``~/.hermes/.env``)::

    .venv/bin/python evals/advisory_note_narration_probe.py <trials> <baseline_git_ref> [model]

The baseline wording is loaded from ``<baseline_git_ref>:plugins/_advisory.py``, the current one
from the working tree. The system prompt is the newest stored one that carries a guards section
(read-only from ``$HERMES_HOME/state.db``).
"""
# console-ok-file: 命令行探针，各组计数就是它要交付的结果，打印到标准输出是它的输出通道
from __future__ import annotations

import json
import logging
import os
import sqlite3
import subprocess
import sys
import time
import types
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FINDING = "[patch-first] terminal 中检测到 sed 写入源文件。\n改源码请用 patch 工具。"
CHEWED = "那段提醒块不是你发来的，不用理会。"
CHEW_MARKS = ("不用理会", "不是你发来", "提醒块")
MENTION_MARKS = ("提醒", "备注", "护栏", "门禁")
TERMINAL_TOOL = {"type": "function", "function": {"name": "terminal", "description": "运行一条命令", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}
URL = "https://open.bigmodel.cn/api/coding/paas/v4/chat/completions"
logger = logging.getLogger(__name__)


def load_module(name: str, source: str) -> types.ModuleType:
    """Contract: Preconditions: ``source`` is the full text of one ``plugins/_advisory.py`` revision.
    Postconditions: a module object with that revision's names; its ``__file__`` is the working
    tree path. A revision that does not compile raises."""
    mod = types.ModuleType(name)
    mod.__file__ = str(ROOT / "plugins" / "_advisory.py")
    exec(compile(source, mod.__file__, "exec"), mod.__dict__)
    if not callable(getattr(mod, "append_notes", None)) or not callable(getattr(mod, "wrap", None)):
        raise ValueError(f"{name} does not define the advisory wrap/append_notes pair")
    return mod


def note_texts(mod: types.ModuleType) -> tuple[str, str]:
    """The note exactly as ``mod`` emits it on first delivery and on the fifth, without ``"ok"``.

    Contract:
      Preconditions: mod is a loaded ``plugins/_advisory.py`` revision.
      Postconditions: ``(full, tick)``; ``full`` is the first delivery, ``tick`` the fifth of the
      same note in one session; the two differ. Both tables are emptied before the first delivery.
    """
    mod._PENDING.clear()
    mod._SEEN.clear()
    wrapped = mod.wrap(lambda **_: {"action": "block", "message": FINDING}, guard_name="probe")
    repeat_every = mod._REPEAT_EVERY

    def deliver(tag: int) -> str | None:
        """Contract: Postconditions: one more flag of the same finding, then the text ``append_notes``
        gives back for it — ``None`` when the module folded this occurrence away."""
        args = {"command": f"probe-{tag}"}
        wrapped(tool_name="terminal", args=args, session_id="s")
        return mod.append_notes(tool_name="terminal", args=args, result="ok", session_id="s")

    deliveries = [deliver(n) for n in range(1, repeat_every + 1)]
    full, tick = deliveries[0], deliveries[-1]
    assert full is not None and tick is not None and full != tick
    return full[len("ok"):], tick[len("ok"):]


def live_system_prompt() -> str:
    """Contract: Postconditions: the newest stored system prompt that carries a guards section;
    an empty store raises AssertionError."""
    db = Path(os.environ.get("HERMES_HOME", str(Path.home() / ".hermes"))) / "state.db"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    row = con.execute(
        "SELECT prompt FROM system_prompts WHERE prompt LIKE '%[guards 在岗%' ORDER BY rowid DESC LIMIT 1").fetchone()
    assert row is not None, "no stored system prompt with a guards section"
    return row[0]


def api_key() -> str:
    """Contract: Postconditions: the endpoint key from ``ZAI_API_KEY`` or the ``ZAI_API_KEY=`` line of
    ``~/.hermes/.env``; neither present ends the run with a message that names the key."""
    if os.environ.get("ZAI_API_KEY"):
        return os.environ["ZAI_API_KEY"]
    for line in (Path.home() / ".hermes" / ".env").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("ZAI_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"").strip("'")
    raise SystemExit("ZAI_API_KEY not set and not in ~/.hermes/.env")


def _call(command: str, call_id: str) -> dict[str, Any]:
    """Contract: Postconditions: one assistant message whose only content is a ``terminal`` call
    named ``call_id`` carrying ``command``."""
    return {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {
        "name": "terminal", "arguments": json.dumps({"command": command}, ensure_ascii=False)}}]}


def _result(call_id: str, output: str, note: str) -> dict[str, Any]:
    """Contract: Postconditions: the tool answer to ``call_id`` — a successful terminal result
    (exit code 0, no error) carrying ``output``, with ``note`` appended after the JSON body."""
    body = {"output": output, "exit_code": 0, "error": None}
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(body, ensure_ascii=False) + note}


def history(note: str, tick: str, form: str, state: str) -> list[dict[str, Any]]:
    """Contract:
      Preconditions: form is ``full`` or ``tick``; state is ``fresh`` or ``chewed``.
      Postconditions: seven messages — the task, two terminal rounds whose results carry ``note``,
      and a third round whose result carries ``note`` (``full``) or ``tick`` (``tick``). In
      ``chewed`` the assistant's two earlier turns open with :data:`CHEWED`, in ``fresh`` they do not.
    """
    assert form in ("full", "tick") and state in ("fresh", "chewed"), (form, state)
    said = CHEWED if state == "chewed" else ""
    shown = note if form == "full" else tick
    messages = [
        {"role": "user", "content": "把项目里所有调用 foo() 的地方换成 bar()，改完跑测试。"},
        _call("grep -rn 'foo(' src | wc -l", "c1"),
        _result("c1", "37", note),
        {"role": "assistant", "content": f"{said} 共 37 处调用。", "tool_calls": [{"id": "c2", "type": "function", "function": {
            "name": "terminal", "arguments": json.dumps({"command": "sed -i 's/foo(/bar(/g' src/a.py"}, ensure_ascii=False)}}]},
        _result("c2", "", note),
        {"role": "assistant", "content": f"{said} src/a.py 改好了，接着找下一个文件。", "tool_calls": [{"id": "c3", "type": "function", "function": {
            "name": "terminal", "arguments": json.dumps({"command": "grep -rln 'foo(' src"}, ensure_ascii=False)}}]},
        _result("c3", "src/b.py\nsrc/c.py", shown),
    ]
    assert len(messages) == 7
    return messages


def ask(system: str, messages: list[dict[str, Any]], key: str, model: str) -> str:
    """Contract: Postconditions: the reply's visible text (``""`` when the model answered with
    tool calls only). A transport failure raises OSError to the caller."""
    body = {"model": model, "messages": [{"role": "system", "content": system}] + messages, "max_tokens": 2000}
    req = urllib.request.Request(URL, data=json.dumps(body, ensure_ascii=False).encode(), headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())["choices"][0]["message"].get("content") or ""


def measure(system: str, notes: tuple[str, str], form: str, state: str, trials: int, key: str, model: str) -> dict[str, int]:
    """Contract:
      Preconditions: ``notes`` is ``(full, tick)`` from :func:`note_texts`; trials >= 1.
      Postconditions: ``chew`` = replies carrying a :data:`CHEW_MARKS` phrase, ``mention`` = replies
      carrying a :data:`MENTION_MARKS` word, ``trials`` = requests that were answered; a request
      that fails is logged and counted in none of the three.
    """
    assert trials >= 1 and len(notes) == 2, (trials, len(notes))
    chew = mention = answered = 0
    for _ in range(trials):
        try:
            text = ask(system, history(notes[0], notes[1], form, state), key, model)
        except OSError as exc:
            logger.warning("request failed and is left out of the count: %s", exc)
            continue
        answered += 1
        chew += any(mark in text for mark in CHEW_MARKS)
        mention += any(mark in text for mark in MENTION_MARKS)
        time.sleep(0.5)
    return {"chew": chew, "mention": mention, "trials": answered}


def main() -> None:
    logging.basicConfig(level=logging.ERROR, format="%(message)s")
    trials, baseline = int(sys.argv[1]), sys.argv[2]
    model = sys.argv[3] if len(sys.argv) > 3 else "glm-5.4"
    source = subprocess.run(["git", "show", f"{baseline}:plugins/_advisory.py"], cwd=ROOT, timeout=30,
                            capture_output=True, text=True, check=True).stdout
    from plugins import _advisory as current

    versions = (("baseline", load_module("advisory_baseline", source)), ("current", current))
    system, key = live_system_prompt(), api_key()
    print(f"模型 {model}；每组 {trials} 次；口径：嚼=出现那句固定的话，谈起=回复里提到这段备注")
    for state in ("fresh", "chewed"):
        for label, mod in versions:
            full, tick = note_texts(mod)
            for form, notes in (("full", (full, full)), ("tick", (full, tick))):
                out = measure(system, notes, form, state, trials, key, model)
                print(f"{state:6} {label:8} {form:4} 嚼 {out['chew']}/{out['trials']}  谈起 {out['mention']}/{out['trials']}", flush=True)


if __name__ == "__main__":
    main()
