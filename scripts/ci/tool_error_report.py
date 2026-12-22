#!/usr/bin/env python3
"""Cluster real tool failures from the local session store, so tool errors get fixed from data.

A tool result counts as failed when it carries a non-empty ``error`` or a non-zero
``exit_code`` (``status`` not ``success``). Failures are grouped by (tool, normalised
message): paths and numbers become placeholders so one root cause is one line.

    python scripts/ci/tool_error_report.py                 # last 30 days, rates + top clusters
    python scripts/ci/tool_error_report.py --days 7
    python scripts/ci/tool_error_report.py --show "No process with ID"   # pair args with results
    python scripts/ci/tool_error_report.py --json before.json           # snapshot
    python scripts/ci/tool_error_report.py --compare before.json         # per-cluster delta

``--compare`` is the acceptance check for a fix: the cluster a change targets must go DOWN in
the window after it; a fix without that drop is unverified.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hermes_constants import get_hermes_home

_PATH_TOKEN = re.compile(r"(/[\w\-./\u4e00-\u9fff（）]+|~/[\w\-./]+)")  # re-ok: placeholder paths in messages
_NUMBER = re.compile(r"\d+")  # re-ok: placeholder numbers in messages
_MAX_CLUSTER_CHARS = 110
_SAMPLE_CHARS = 300
_ARG_CHARS = 400


def normalise(message: str) -> str:
    return _NUMBER.sub("N", _PATH_TOKEN.sub("<P>", message))[:_MAX_CLUSTER_CHARS]


def is_failure(result: dict) -> bool:
    if result.get("error"):
        return True
    exit_code = result.get("exit_code")
    return exit_code not in (None, 0) and result.get("status") != "success"


def failure_message(result: dict) -> str:
    if result.get("error"):
        return str(result["error"])
    return f"exit_code={result.get('exit_code')} :: " + str(result.get("output", ""))[-160:]


def load_rows(days: int) -> list[tuple]:
    db_path = os.path.join(str(get_hermes_home()), "state.db")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        since = time.time() - days * 86400
        return conn.execute(
            "SELECT tool_name, tool_call_id, content FROM messages "
            "WHERE role='tool' AND timestamp > ? AND tool_name IS NOT NULL",
            (since,),
        ).fetchall()
    finally:
        conn.close()


def parsed_results(rows: list[tuple]):
    """(tool, tool_call_id, result_dict) for every parseable JSON tool result."""
    for tool, call_id, content in rows:
        if not content or not content.lstrip().startswith("{"):
            continue
        try:
            result = json.loads(content)
        except ValueError:
            continue
        if isinstance(result, dict):
            yield tool, call_id, result


def cluster(rows: list[tuple]) -> tuple[dict, dict, dict]:
    calls: collections.Counter = collections.Counter()
    failed: collections.Counter = collections.Counter()
    clusters: collections.Counter = collections.Counter()
    samples: dict = collections.defaultdict(list)
    for tool, _call_id, result in parsed_results(rows):
        calls[tool] += 1
        if not is_failure(result):
            continue
        failed[tool] += 1
        message = failure_message(result)
        key = f"{tool} :: {normalise(message)}"
        clusters[key] += 1
        if len(samples[key]) < 2:
            samples[key].append(message[:_SAMPLE_CHARS].replace("\n", " "))
    summary = {tool: {"calls": calls[tool], "failed": failed[tool]} for tool in calls}
    return summary, dict(clusters), samples


def arguments_by_call_id(days: int) -> dict:
    db_path = os.path.join(str(get_hermes_home()), "state.db")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        since = time.time() - days * 86400
        rows = conn.execute(
            "SELECT tool_calls FROM messages WHERE role='assistant' AND tool_calls IS NOT NULL AND timestamp > ?",
            (since,),
        ).fetchall()
    finally:
        conn.close()
    out: dict = {}
    for (tool_calls,) in rows:
        try:
            for call in json.loads(tool_calls or "[]"):
                function = call.get("function", {})
                out[call.get("id")] = (function.get("name"), function.get("arguments"))
        except ValueError:
            continue
    return out


def show(rows: list[tuple], days: int, needle: str, limit: int) -> None:
    args = arguments_by_call_id(days)
    shown = 0
    for tool, call_id, result in parsed_results(rows):
        if not is_failure(result) or needle not in failure_message(result):
            continue
        name, arguments = args.get(call_id, (None, None))
        print(f"--- {tool}  参数({name}): {(arguments or '')[:_ARG_CHARS]}")
        print(f"    返回: {failure_message(result)[:_SAMPLE_CHARS]}")
        shown += 1
        if shown >= limit:
            break
    print(f"\n共展示 {shown} 例（含「{needle}」的失败）")


def compare(current: dict, before_path: str) -> None:
    with open(before_path, encoding="utf-8-sig") as fh:
        before = json.load(fh)["clusters"]
    keys = set(before) | set(current)
    # Largest change first: rises (regressions) at the top, then the drops a fix should show.
    rows = sorted(keys, key=lambda k: (-(current.get(k, 0) - before.get(k, 0)), k))
    print(f"{'现在':>6} {'之前':>6} {'变化':>6}  聚类")
    for key in rows[:60]:
        now, was = current.get(key, 0), before.get(key, 0)
        print(f"{now:6d} {was:6d} {now - was:+6d}  {key}")
    print("\n判据：本次改动针对的聚类「变化」必须为负；为 0 或为正说明改动未生效或根因不对。")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--top", type=int, default=60, help="clusters to print")
    parser.add_argument("--show", help="print arguments paired with failures containing this text")
    parser.add_argument("--limit", type=int, default=5, help="samples per --show")
    parser.add_argument("--json", help="write the snapshot to this file instead of printing")
    parser.add_argument("--compare", help="print the per-cluster delta against this snapshot")
    opts = parser.parse_args(argv)

    rows = load_rows(opts.days)
    if opts.show:
        show(rows, opts.days, opts.show, opts.limit)
        return 0
    summary, clusters, samples = cluster(rows)
    if opts.json:
        with open(opts.json, "w", encoding="utf-8") as fh:
            json.dump({"days": opts.days, "taken_at": time.strftime("%Y-%m-%d %H:%M"),
                       "tools": summary, "clusters": clusters}, fh, ensure_ascii=False, indent=1)
        print(f"written {opts.json}")
        return 0
    if opts.compare:
        compare(clusters, opts.compare)
        return 0

    print(f"近 {opts.days} 天：真实失败数（error 非空 或 exit_code!=0）")
    for tool, counts in sorted(summary.items(), key=lambda kv: -kv[1]["failed"]):
        if not counts["failed"]:
            continue
        rate = counts["failed"] / counts["calls"] * 100
        print(f"  {tool:22s} {counts['failed']:6d} / {counts['calls']:6d}  {rate:5.1f}%")
    print(f"\n聚类前 {opts.top}")
    for key, count in sorted(clusters.items(), key=lambda kv: -kv[1])[: opts.top]:
        print(f"{count:5d}  {key}")
        for sample in samples[key]:
            print(f"        - {sample}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
