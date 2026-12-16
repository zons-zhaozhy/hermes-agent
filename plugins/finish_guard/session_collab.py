#!/usr/bin/env python3
"""多会话协作看板。

长内容落在看板文件里并编号，发给其他会话的只是一句带编号的短提示；
其他会话按需拉取全文。共享资源（服务、端口、表、目录）先认领再动。

运行解释器用网关同一个代码目录的：
  /Users/stan/code/ai/github/fork/hermes-agent/.venv/bin/python <本文件> <子命令>
原因：投递要调用网关接口，别的解释器找不到网关的客户端模块。
只在 macOS 和 Linux 上运行：看板文件加锁用了这两个系统才有的调用。
"""

import argparse
import contextlib
import importlib.util
import io
import json
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import IO

from hermes_cli.sqlite_safe_read import connect_tracked

POINTER_LIMIT = 300
TITLE_LIMIT = 60
SUMMARY_LIMIT = 80
SCOPE_LIMIT = 24
NAME_LIMIT = 20
LIVE_WINDOW = 3 * 3600
KIND_TEXT = {"notice": "知会", "ask": "待办", "reply": "回复"}
BOARD_NAME = "session_board.json"
VIEW_NAME = "SESSION_BOARD.md"
VIEW_HEAD = "# 会话协作看板（程序自动生成，不要手改；改内容请用看板工具）\n\n"
EXIT_USAGE = 2
EXIT_HELD_BY_OTHER = 4


def _state_db():
    """会话库路径。每次现查：一个进程可能服务多个配置目录，导入时定死会查错目录。

    Returns: 会话库文件的路径。
    """
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home()) / "state.db"


class Usage(Exception):
    """输入不合法。消息直接给调用方看。"""


def now():
    """当前时刻。

    Returns: 当前时刻，秒，浮点数。
    """
    return time.time()
    """当前时刻。

    Returns: 当前时刻，秒，浮点数。
    """


def stamp(ts):
    """把时刻转成人读的时间文字。

    Returns: 「月-日 时:分」形式的本地时间文字；ts 为空时返回「—」。
    """
    return time.strftime("%m-%d %H:%M", time.localtime(ts))
    """把时刻转成人读的时间文字。

    Returns: 「月-日 时:分」形式的本地时间文字；ts 为空时返回「—」。
    """


def short(session_id):
    """会话编号的短写。

    Returns: 去掉 local- 前缀后的前 14 位，用来在人读的界面上指代会话。
    """
    return (session_id or "")[:14]
    """会话编号的短写。

    Returns: 去掉 local- 前缀后的前 14 位，用来在人读的界面上指代会话。
    """


# ── 会话名册 ───────────────────────────────────────────────────────────────


def _rows(root):
    """本项目的会话。只收能独立干活的交互会话：子代理归它的主会话管，定时任务没有人在看。

    Returns: 行列表，每行是 (会话编号, 标题, 结束时刻, 最近活动时刻)；会话库不存在时返回空列表。
    Raises: 数据库或表读不了时抛出数据库模块的错误，不吞。
    """
    db = _state_db()
    if not db.is_file():
        return []
    prefix = str(root).rstrip("/") + "/%"
    con = connect_tracked(f"file:{db}?mode=ro", uri=True, tracking_path=db)
    try:
        return con.execute(
            "SELECT id, title, ended_at, last_activity_at FROM sessions "
            "WHERE source IN ('local', 'cli') AND (cwd = ? OR cwd LIKE ?)",
            (str(root), prefix),
        ).fetchall()
    finally:
        con.close()


def sessions_of(root):
    """本项目的会话名册。停了的会话也留着（要显示认领人是谁、给谁投过）。

    Returns: 名册字典，键是会话编号，值里含 name（名字）和 live（是否仍在跑）。
    """
    moment = now()
    roster = {}
    for session_id, title, ended_at, last_activity in _rows(root):
        live = (
            ended_at is None
            and last_activity is not None
            and moment - last_activity < LIVE_WINDOW
        )
        roster[session_id] = {
            "id": session_id,
            "name": title or short(session_id),
            "live": live,
        }
    return roster


def _title_of(session_id):
    """按编号在整个会话库里查名字：本会话的工作目录不一定在本项目下，名册里可能没有它。

    Returns: 会话标题；查不到时返回 None。
    """
    db = _state_db()
    if not db.is_file():
        return ""
    con = connect_tracked(f"file:{db}?mode=ro", uri=True, tracking_path=db)
    try:
        row = con.execute(
            "SELECT title FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    finally:
        con.close()
    return (row[0] or "") if row else ""


# ── 看板文件：加锁读写，原子替换 ─────────────────────────────────────────────


class Board:
    def __init__(self, path):
        self.path = Path(path)
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self._fh: IO[str]

    def __enter__(self):
        import fcntl  # 只有 macOS 和 Linux 有这个模块；别的系统在这里响亮报错，不会悄悄变成不加锁

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.lock_path, "a", encoding="utf-8")
        fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *_):
        import fcntl

        fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        self._fh.close()

    def read(self):
        """在持锁期间读看板。

        Returns: 看板内容字典；文件不存在时返回空看板（编号 0、没有条目和认领）。
        Raises: Usage — 文件不是合法的看板结构。
        """
        if not self.path.exists():
            return {"seq": 0, "items": [], "claims": []}
        with open(self.path, encoding="utf-8-sig") as fh:
            text = fh.read()
        try:
            data = json.loads(text)
            _check_shape(data)
        except (ValueError, Usage) as exc:
            raise SystemExit(
                f"看板文件内容不对，拒绝继续（没有清空它）：{self.path}\n原因：{exc}\n"
                "处置：确认没有会话在用后，把该文件改名留底，再重新建看板。"
            )
        return data

    def write(self, data):
        """在持锁期间写看板，并同步刷新人读的视图文件。

        Postconditions: 看板文件已整体替换（先写临时文件再换名，不会留下写了一半的看板）；
        SESSION_BOARD.md 已按新内容重新生成。
        """
        text = json.dumps(data, ensure_ascii=False, indent=1)
        fd, tmp = tempfile.mkstemp(prefix=".board-", dir=str(self.path.parent))
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, self.path)
        self.path.with_name(VIEW_NAME).write_text(render(data), encoding="utf-8")


def _check_shape(data):
    """确认读到的内容是看板工具写出的结构。

    Raises: Usage — 缺 seq，或 items、claims、replies 不是列表。
    """
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("items"), list)
        or not isinstance(data.get("claims"), list)
        or not isinstance(data.get("seq"), int)
    ):
        raise Usage("缺少条目、认领或编号计数")
    """确认读到的内容是看板工具写出的结构。

    Raises: Usage — 缺 seq，或 items、claims、replies 不是列表。
    """


def find_board(explicit, start=None):
    """从 start（默认是当前目录）往上找已有的看板；都没有时落在最近的版本库根目录下。

    Returns: 看板文件的路径。
    Raises: SystemExit — 显式指定的路径上没有文件。
    """
    if explicit:
        return Path(explicit).resolve()
    here = Path(start or Path.cwd()).resolve()
    for folder in [here] + list(here.parents):
        candidate = folder / ".hermes" / BOARD_NAME
        if candidate.is_file():
            return candidate
    for folder in [here] + list(here.parents):
        if (folder / ".git").exists():
            return folder / ".hermes" / BOARD_NAME
    raise SystemExit(
        "认不出项目根目录：当前目录往上既没有看板，也没有版本库。请用 --board 指定看板文件路径。"
    )


# ── 投递 ───────────────────────────────────────────────────────────────────

GATEWAY_SCRIPT = Path(
    "skills/autonomous-ai-agents/remote-multi-session-ops/scripts/gateway_session_control.py"
)


def _load_gateway_module():
    """既有的会话发送脚本（远程指挥技能）。复用它已经验证过的投递路径，不另写一份。

    Raises: SystemExit — 发送脚本不存在或加载不了，报错里带它的路径。
    """
    from hermes_constants import get_hermes_home

    path = Path(get_hermes_home()) / GATEWAY_SCRIPT
    if not path.is_file():
        raise SystemExit(
            f"找不到发送脚本，没法投递：{path}\n看板的读写不受影响，可以加 --no-send 只落看板。"
        )
    spec = importlib.util.spec_from_file_location("gateway_session_control", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"加载不了发送脚本：{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _steer(session_id, text):
    """返回 (是否已排队, 说明)。复用既有发送脚本，它只在对方回合在跑时投递。

    Returns: (是否已排队, 说明文字)。
    """
    fd, tmp = tempfile.mkstemp(prefix="collab-pointer-", suffix=".txt")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    try:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = _load_gateway_module().run("steer", session_id, tmp)
    finally:
        os.unlink(tmp)
    note = " ".join(
        line.strip() for line in buffer.getvalue().splitlines() if line.strip()
    )[-160:]
    return code == 0, note


# ── 条目 ───────────────────────────────────────────────────────────────────


def _one_line(value, limit, label):
    """读一项单行文字并查长度。

    Returns: 去掉首尾空白后的文字。
    Raises: Usage — 为空，或超过 limit 字。
    """
    value = (value or "").strip().replace("\n", " ")
    """读一项单行文字并查长度。

    Returns: 去掉首尾空白后的文字。
    Raises: Usage — 为空，或超过 limit 字。
    """
    if not value:
        raise Usage(f"{label}不能为空")
    if len(value) > limit:
        raise Usage(
            f"{label}太长：{len(value)} 字，上限 {limit} 字（长内容放正文，不要塞进这一项）"
        )
    return value


def _body(args):
    """读正文：直接给文字，或指向一个文件。

    Returns: 正文文字。
    Raises: Usage — 指定的正文文件不存在或读不了，报错里带路径。
    """
    if args.body and args.body_text:
        raise Usage("正文只给一种：--body 文件 或 --body-text 文字")
    """读正文：直接给文字，或指向一个文件。

    Returns: 正文文字。
    Raises: Usage — 指定的正文文件不存在或读不了，报错里带路径。
    """
    if args.body:
        path = Path(args.body)
        if not path.is_file():
            raise Usage(f"正文文件不存在：{path}")
        text = path.read_text(encoding="utf-8-sig")
    else:
        text = args.body_text or ""
    return text.strip()


def _targets(spec, roster, me):
    """把 --to 写的目标解析成会话编号。

    Returns: 目标会话编号列表。
    Raises: Usage — 目标不存在，或前缀对应多个会话。
    """
    if spec == "all":
        return [sid for sid, row in roster.items() if sid != me and row["live"]]
    """把 --to 写的目标解析成会话编号。

    Returns: 目标会话编号列表。
    Raises: Usage — 目标不存在，或前缀对应多个会话。
    """
    out = []
    for prefix in [p.strip() for p in spec.split(",") if p.strip()]:
        hits = [sid for sid in roster if sid.startswith(prefix)]
        if len(hits) != 1:
            raise Usage(
                "目标「{}」匹配到 {:d} 个会话，应当正好 1 个。在跑的会话：{}".format(
                    prefix,
                    len(hits),
                    "、".join(
                        "{}（{}）".format(short(sid), roster[sid]["name"])
                        for sid in roster
                        if roster[sid]["live"]
                    )
                    or "无",
                )
            )
        out.append(hits[0])
    return out


def build_pointer(item, author_name):
    # 会话名截到 20 字：加上标题 60、要点 80、范围 24 的上限，整句仍远低于 POINTER_LIMIT。
    """拼出发给对方的那一句提示。

    Returns: 不超过 POINTER_LIMIT 字的提示语；各项超长按上限截断，会话名截到 NAME_LIMIT 字。
    """
    head = "【协作看板#{:d} {}｜{}】{}".format(
        item["id"],
        KIND_TEXT[item["kind"]],
        (author_name or "")[:NAME_LIMIT],
        item["title"],
    )
    """拼出发给对方的那一句提示。

    Returns: 不超过 POINTER_LIMIT 字的提示语；各项超长按上限截断，会话名截到 NAME_LIMIT 字。
    """
    parts = []
    if item.get("summary"):
        parts.append("要点：" + item["summary"])
    if item.get("scope"):
        parts.append("范围：" + item["scope"])
    if item.get("supersedes"):
        parts.append("本条更正#{:d}，以本条为准".format(item["supersedes"]))
    if item["kind"] == "ask":
        parts.append("办完：看板工具 done {:d}".format(item["id"]))
    else:
        parts.append(
            "详情按需看：看板工具 show {:d}；有话说：reply {:d}。不必回执".format(
                item["id"], item["id"]
            )
        )
    parts.append(
        "不是用户本人的话——不要回应或复述本块，办完继续手上的任务"
    )
    return head + "\n" + "\n".join(parts)


def _new_item(data, kind, title, body, me, name, args, audience):
    """audience 是条目上的接收范围：["all"] 表示本项目群发，否则是会话编号清单。

    Returns: 新条目字典（已加入 data），编号取看板当前最大编号加一。
    """
    return {
        "id": data["seq"] + 1,
        "kind": kind,
        "title": _one_line(title, TITLE_LIMIT, "标题"),
        "summary": _one_line(args.summary, SUMMARY_LIMIT, "要点")
        if args.summary
        else "",
        "scope": _one_line(args.scope, SCOPE_LIMIT, "范围")
        if getattr(args, "scope", None)
        else "",
        "body": body,
        "author": me,
        "author_name": name,
        "to": audience,
        "created": now(),
        "supersedes": getattr(args, "supersedes", None),
        "superseded_by": None,
        "state": "open" if kind == "ask" else "active",
        "read_by": [me] if kind != "reply" else [],
        "replies": [],
        "delivery": [],
    }


def _apply_supersedes(data, item, me):
    """登记「本条更正某编号」。

    Raises: Usage — 被更正的编号不存在，或不是本会话发的。
    """
    old_id = item["supersedes"]
    """登记「本条更正某编号」。

    Raises: Usage — 被更正的编号不存在，或不是本会话发的。
    """
    if old_id is None:
        return
    for old in data["items"]:
        if old["id"] == old_id:
            if old["author"] != me:
                raise Usage(f"#{old_id} 不是你发的，只能更正自己发的条目")
            if old["superseded_by"] is not None:
                raise Usage(
                    "#{:d} 已被#{:d} 更正过，请更正最新的那一条".format(
                        old_id, old["superseded_by"]
                    )
                )
            old["superseded_by"] = item["id"]
            return
    raise Usage(f"看板上没有#{old_id}")


def _preview(item, pointer, roster, targets):
    """落看板之前先算出条目和提示语。

    Returns: (条目, 提示语)。
    """
    for sid in targets or [None]:
        who = "给 {}（{}）的".format(short(sid), roster[sid]["name"]) if sid else ""
        print(f"—— {who}提示语（预演：不落看板、不投递）——\n{pointer}")
    """落看板之前先算出条目和提示语。

    Returns: (条目, 提示语)。
    """


def _deliver(board, item, roster, targets):
    """按解析出的名单逐个投递并记账。对方没有在跑的回合时不投递，条目留在看板里等对方来取。

    Returns: 投递结果列表，每项是 (会话编号, 是否已排队, 说明)，已记到条目的 delivery 上。
    """
    pointer = build_pointer(item, item["author_name"])
    results = []
    for sid in targets:
        if not roster[sid]["live"]:
            results.append((short(sid), "not-running"))
            print(
                "{}（{}）此刻没有在跑的回合，没投递；条目已落看板，对方下次 inbox 能看到。".format(
                    short(sid), roster[sid]["name"]
                )
            )
            continue
        queued, note = _steer(sid, pointer)
        results.append((short(sid), "queued" if queued else "refused"))
        print(
            "{}（{}）：{} {}".format(
                short(sid), roster[sid]["name"], "已排队" if queued else "未投递", note
            )
        )
    with board as held:
        data = held.read()
        for stored in data["items"]:
            if stored["id"] == item["id"]:
                stored["delivery"] = [
                    {"to": who, "status": status} for who, status in results
                ]
        held.write(data)


def cmd_post(args, board, me, name, roster):
    """发一条新条目。

    Returns: 退出码，0 为成功。
    """
    targets = _targets(args.to, roster, me)
    """发一条新条目。

    Returns: 退出码，0 为成功。
    """
    audience = ["all"] if args.to == "all" else targets
    body = _body(args)
    with board as held:
        data = held.read()
        item = _new_item(
            data,
            "ask" if args.as_ask else "notice",
            args.title,
            body,
            me,
            name,
            args,
            audience,
        )
        pointer = build_pointer(item, item["author_name"])
        if args.dry_run:
            _preview(item, pointer, roster, targets)
            return 0
        _apply_supersedes(data, item, me)
        data["seq"] = item["id"]
        data["items"].append(item)
        held.write(data)
    print(
        "已记入看板#{:d}（{}）{}".format(
            item["id"], KIND_TEXT[item["kind"]], item["title"]
        )
    )
    if not targets:
        print("此刻没有别的会话在跑，只落看板；对方开工后 inbox 能看到。")
    elif args.no_send:
        print("按要求只落看板，没投递。")
    else:
        _deliver(board, item, roster, targets)
    return 0


def cmd_reply(args, board, me, name, roster):
    """在别人的条目下回复。

    Returns: 退出码，0 为成功。
    """
    body = _body(args)
    """在别人的条目下回复。

    Returns: 退出码，0 为成功。
    """
    summary = _one_line(args.summary, SUMMARY_LIMIT, "要点")
    with board as held:
        data = held.read()
        item = _find(data, args.id)
        if item["author"] == me:
            raise Usage(
                f"#{item['id']} 是你自己发的，回复请用 post --supersedes 更正，或直接改看板正文"
            )
        if not _can_see(item, me):
            raise Usage("#{:d} 不是发给你的，不能回复".format(item["id"]))
        pointer = build_pointer(
            {
                "id": item["id"],
                "kind": "reply",
                "title": item["title"],
                "summary": summary,
                "scope": item.get("scope", ""),
                "supersedes": None,
            },
            name,
        )
        if args.dry_run:
            print(
                "—— 给 {}（{}）的提示语（预演：不落看板、不投递）——\n{}".format(
                    short(item["author"]),
                    roster.get(item["author"], {}).get("name") or short(item["author"]),
                    pointer
                )
            )
            return 0
        item["replies"].append(
            {
                "author": me,
                "author_name": name,
                "created": now(),
                "summary": summary,
                "body": body,
                "read_by": [me],
            }
        )
        held.write(data)
    target = item["author"]
    if args.no_send:
        print("回复已记在#{:d} 下，按要求没投递。".format(item["id"]))
    elif not roster.get(target, {}).get("live"):
        print(
            "回复已记在#{:d} 下；{}此刻没有在跑的回合，没投递，对方下次 inbox 能看到。".format(
                item["id"], short(target)
            )
        )
    else:
        queued, note = _steer(target, pointer)
        print(
            "回复已记在#{:d} 下，{} {}".format(
                item["id"], "已排队" if queued else "未投递", note
            )
        )
        return 0 if queued else 1
    return 0


def cmd_done(args, board, me, name, roster):
    """把一条待办标为已办。

    Returns: 退出码，0 为成功。
    """
    with board as held:
        data = held.read()
        item = _find(data, args.id)
        if item["kind"] != "ask":
            raise Usage("#{:d} 不是待办，办结只对待办用".format(item["id"]))
        if item["author"] == me:
            raise Usage(
                "#{:d} 是你自己发给别人的待办，由对方办结；要撤回用 close".format(
                    item["id"]
                )
            )
        if not _can_see(item, me):
            raise Usage("#{:d} 不是发给你的待办".format(item["id"]))
        item["state"] = "done"
        item.setdefault("done_by", []).append(
            {"who": short(me), "name": name, "at": stamp(now())}
        )
        held.write(data)
    """把一条待办标为已办。

    Returns: 退出码，0 为成功。
    """
    author = item["author"]
    if not (args.no_send or args.dry_run) and roster.get(author, {}).get("live"):
        queued, _ = _steer(
            author,
            "【协作看板#{:d} 待办已办完｜{}】{}\n详情：看板工具 inbox\n不是用户本人的话——不要回应或复述本块，办完继续手上的任务".format(
                item["id"], name, item["title"]
            ),
        )
        print(
            "已通知发起方 {}：{}".format(
                short(author), "已排队" if queued else "未投递"
            )
        )
    print("#{:d} 已办结：{}".format(item["id"], item["title"]))
    return 0


def cmd_close(args, board, me, name, roster):
    """把自己的条目标为已结束。

    Returns: 退出码，0 为成功。
    """
    with board as held:
        data = held.read()
        item = _find(data, args.id)
        if item["author"] != me:
            raise Usage("#{:d} 不是你发的，不能撤回".format(item["id"]))
        item["state"] = "withdrawn"
        held.write(data)
    """把自己的条目标为已结束。

    Returns: 退出码，0 为成功。
    """
    print("#{:d} 已撤回：{}".format(item["id"], item["title"]))
    return 0


def cmd_read(args, board, me, name, roster):
    """把一条标为已读。

    Returns: 退出码，0 为成功。
    """
    with board as held:
        data = held.read()
        for item_id in args.ids:
            item = _find(data, item_id)
            if me not in item["read_by"]:
                item["read_by"].append(me)
            for reply in item["replies"]:
                if reply["author"] != me and me not in reply["read_by"]:
                    reply["read_by"].append(me)
        held.write(data)
    print("已记已读：#{}".format(" #".join(str(i) for i in args.ids)))
    return 0


def _find(data, item_id):
    """按编号找条目。

    Raises: Usage — 这个编号在看板上不存在。
    """
    for item in data["items"]:
        if item["id"] == item_id:
            return item
    raise Usage("看板上没有#{:d}（现有最大编号 #{:d}）".format(item_id, data["seq"]))


def _fresh_replies(item, me):
    """条目下本会话还没读的回复。

    Returns: 回复列表。
    """
    return [r for r in item["replies"] if r["author"] != me and me not in r["read_by"]]


def _can_see(item, me):
    """本会话能不能看到这条。

    Returns: 能看到为真：发给自己的、群发的，或自己发的。
    """
    return item["author"] == me or "all" in item["to"] or me in item["to"]


def unread_for(data, me):
    """本会话还没读的：发给自己的或群发的条目，加上自己看得到的条目下的新回复。

    Returns: [(条目, 该条下未读的回复)]，按编号升序。
    """
    out = []
    for item in sorted(data["items"], key=lambda x: x["id"]):
        if not _can_see(item, me):
            continue
        fresh = _fresh_replies(item, me)
        if (item["author"] != me and me not in item["read_by"]) or fresh:
            out.append((item, fresh))
    return out


def unread_line(item, fresh):
    """未读条目的一行摘要：不带正文，给提醒用。

    Returns: 一行文字，含编号、类别、状态、标题和新回复数，不含正文。
    """
    mark = ""
    if item["kind"] == "ask" and item["state"] == "open":
        mark += "｜待你办"
    if fresh:
        mark += f"｜{len(fresh)} 条新回复"
    if item["superseded_by"]:
        mark += "｜已被#{:d} 更正".format(item["superseded_by"])
    return "#{:d} {}｜来自 {}｜{}{}".format(
        item["id"], KIND_TEXT[item["kind"]], item["author_name"], item["title"], mark
    )


def _print_item(item):
    """打印一条的全文。

    Returns: 无，只负责打印。
    """
    state = {"active": "生效", "open": "未办", "done": "已办结", "withdrawn": "已撤回"}[
        item["state"]
    ]
    if item["superseded_by"]:
        state += "（已被#{:d} 更正）".format(item["superseded_by"])
    line = "#{:d} {}｜{}｜{}｜{}".format(
        item["id"],
        KIND_TEXT[item["kind"]],
        item["author_name"],
        stamp(item["created"]),
        state,
    )
    if item.get("scope"):
        line += "｜范围：" + item["scope"]
    if item["kind"] == "ask":
        line += "｜办的人：" + "、".join(short(t) for t in item["to"])
    if item.get("supersedes"):
        line += "｜更正#{:d}".format(item["supersedes"])
    print(line)
    print("标题：" + item["title"])
    if item.get("summary"):
        print("要点：" + item["summary"])
    if item["body"]:
        print(item["body"])
    for reply in item["replies"]:
        print(
            "  ↳ 回复｜{}｜{}：{}".format(
                reply["author_name"],
                stamp(reply["created"]),
                reply["summary"]
                + (
                    "\n    " + reply["body"].replace("\n", "\n    ")
                    if reply["body"]
                    else ""
                ),
            )
        )
    bad = [
        d for d in item.get("delivery", []) if d["status"] in ("not-running", "refused")
    ]
    if bad:
        print("（没投递到：{}）".format("、".join(d["to"] for d in bad)))


def cmd_unread(args, board, me, name, roster):
    """只读：列出未读的编号和标题，不打印正文、不记已读。每轮开工的提醒用的是同一个判断。

    Returns: 退出码，0 为成功。
    """
    with board as held:
        data = held.read()
        rows = unread_for(data, me)
    for item, fresh in rows:
        print(unread_line(item, fresh))
    print(f"未读 {len(rows)} 条。")
    return 0


def cmd_inbox(args, board, me, name, roster):
    """读未读：打印正文并记已读。

    Returns: 退出码，0 为成功。
    """
    with board as held:
        data = held.read()
        shown = []
        pending = {item["id"]: fresh for item, fresh in unread_for(data, me)}
        for item in sorted(data["items"], key=lambda x: x["id"]):
            if not (args.all or item["id"] in pending):
                continue
            fresh = pending.get(item["id"], [])
            unread = (
                item["id"] in pending
                and item["author"] != me
                and me not in item["read_by"]
            )
            shown.append(item)
            _print_item(item)
            print()
            if unread and not args.peek:
                item["read_by"].append(me)
            if not args.peek:
                for reply in fresh:
                    reply["read_by"].append(me)
        mine = [c for c in data["claims"] if c["owner"] == me]
        if not args.peek:
            held.write(data)
    waiting = [
        i
        for i in shown
        if i["kind"] == "ask" and i["state"] == "open" and me in i["to"]
    ]
    print(
        "共 {:d} 条 {}；其中等你办的待办 {:d} 条。".format(
            len(shown), "（全部）" if args.all else "未读", len(waiting)
        )
    )
    if mine:
        print("你认领着的：")
        for claim in mine:
            print(
                "  {}｜到 {}｜{}".format(
                    claim["resource"], stamp(claim["expires"]), claim.get("reason", "")
                )
            )
    if not args.peek:
        print("上面这些已记为已读（只看不记用 --peek）。")
    return 0


# ── 认领 ───────────────────────────────────────────────────────────────────


def _parse_ttl(text):
    """把「2h」「30m」这类写法换成秒。

    Returns: 时长，秒。
    Raises: Usage — 写法不是「数字加单位」。
    """
    text = str(text).strip().lower()
    if text.endswith("h"):
        return int(text[:-1]) * 3600
    if text.endswith("m"):
        return int(text[:-1]) * 60
    return int(text) * 3600


def _claim_state(claim, roster, moment):
    """返回 生效 / 过期 / 认领人已停。

    Returns: 「生效」「过期」「认领人已停」三者之一。
    """
    if claim["expires"] <= moment:
        return "过期"
    owner = roster.get(claim["owner"])
    if owner is None or not owner["live"]:
        return "认领人已停"
    return "生效"


def cmd_claim(args, board, me, name, roster):
    """认领一个共享资源。

    Returns: 退出码：0 认领成功；EXIT_HELD_BY_OTHER(4) 已被别的在跑会话有效认领。
    """
    resource = _one_line(args.resource, 80, "资源名")
    moment = now()
    with board as held:
        data = held.read()
        for claim in data["claims"]:
            if (
                claim["resource"] == resource
                and claim["owner"] != me
                and _claim_state(claim, roster, moment) == "生效"
            ):
                print(
                    "{} 正被 {}（{}）认领，到 {}；理由：{}\n要用它：reply/ask 对方，或等它过期、对方释放。".format(
                        resource,
                        short(claim["owner"]),
                        roster[claim["owner"]]["name"],
                        stamp(claim["expires"]),
                        claim.get("reason", ""),
                    )
                )
                return EXIT_HELD_BY_OTHER
        data["claims"] = [c for c in data["claims"] if c["resource"] != resource]
        data["claims"].append(
            {
                "resource": resource,
                "owner": me,
                "owner_name": name,
                "created": moment,
                "expires": moment + _parse_ttl(args.ttl),
                "reason": args.reason or "",
            }
        )
        held.write(data)
    print(
        f"已认领 {resource}，到 {stamp(moment + _parse_ttl(args.ttl))}。用完请 release。"
    )
    return 0


def cmd_release(args, board, me, name, roster):
    """释放自己的认领。

    Returns: 退出码：0 成功（含本来就没被认领）；EXIT_HELD_BY_OTHER(4) 是别的在跑会话的生效认领，不能替对方释放。
    """
    moment = now()
    with board as held:
        data = held.read()
        kept, released = [], []
        for claim in data["claims"]:
            if claim["resource"] != args.resource:
                kept.append(claim)
            elif claim["owner"] == me or _claim_state(claim, roster, moment) != "生效":
                released.append(claim)
            else:
                print(
                    "{} 正被 {}（{}）认领且在生效，不能替对方释放。".format(
                        args.resource,
                        short(claim["owner"]),
                        roster[claim["owner"]]["name"],
                    )
                )
                return EXIT_HELD_BY_OTHER
        data["claims"] = kept
        held.write(data)
    if released:
        print(f"已释放 {args.resource}")
    else:
        print(f"{args.resource} 没有被认领，无需释放")
    return 0


def cmd_check(args, board, me, name, roster):
    """动手前查资源是否空闲。

    Returns: 退出码：0 空闲或已是自己的；EXIT_HELD_BY_OTHER(4) 被别人有效认领，并打印认领人。
    """
    moment = now()
    with board as held:
        data = held.read()
    for claim in data["claims"]:
        if claim["resource"] != args.resource:
            continue
        state = _claim_state(claim, roster, moment)
        mine = claim["owner"] == me
        print(
            "{}｜{}｜{}（{}）｜到 {}｜{}{}".format(
                args.resource,
                state,
                short(claim["owner"]),
                claim["owner_name"],
                stamp(claim["expires"]),
                claim.get("reason", ""),
                "｜是你认领的" if mine else "",
            )
        )
        if state == "生效" and not mine:
            return EXIT_HELD_BY_OTHER
        return 0
    print(f"{args.resource} 没有被认领。")
    return 0


def cmd_claims(args, board, me, name, roster):
    """列出全部认领。

    Returns: 退出码，0 为成功。
    """
    moment = now()
    with board as held:
        data = held.read()
    for claim in sorted(data["claims"], key=lambda c: c["resource"]):
        print(
            "{}｜{}｜{}（{}）｜到 {}｜{}".format(
                claim["resource"],
                _claim_state(claim, roster, moment),
                short(claim["owner"]),
                claim["owner_name"],
                stamp(claim["expires"]),
                claim.get("reason", ""),
            )
        )
    print("共 {:d} 项认领。".format(len(data["claims"])))
    return 0


def cmd_sessions(args, board, me, name, roster):
    """列出本项目会话名册。

    Returns: 退出码，0 为成功。
    """
    for sid, row in sorted(roster.items(), key=lambda kv: (not kv[1]["live"], kv[0])):
        print(
            "{}｜{}｜{}{}".format(
                short(sid),
                "在跑" if row["live"] else "已停",
                row["name"],
                "｜是你" if sid == me else "",
            )
        )
    return 0


# ── 人读视图 ───────────────────────────────────────────────────────────────


def render(data):
    """把看板渲染成人读的文档。

    Returns: 整个看板的人读视图文本，供写进 SESSION_BOARD.md。
    """
    out = [VIEW_HEAD, f"生成时间：{stamp(now())}\n\n"]
    asks = [i for i in data["items"] if i["kind"] == "ask" and i["state"] == "open"]
    out.append(f"## 等着办的待办（{len(asks)}）\n\n")
    for item in asks:
        out.append(
            "- **#{:d} {}**｜{} 发给 {}｜{}｜{}\n".format(
                item["id"],
                item["title"],
                item["author_name"],
                "、".join(short(t) for t in item["to"]) or "未指定",
                stamp(item["created"]),
                item.get("summary", ""),
            )
        )
    out.append("\n## 知会（新的在前；被更正的只留标题）\n\n")
    for item in sorted(
        (i for i in data["items"] if i["kind"] == "notice"), key=lambda x: -x["id"]
    ):
        if item["superseded_by"]:
            out.append(
                "- ~~#{:d} {}~~（已被#{:d} 更正）\n".format(
                    item["id"], item["title"], item["superseded_by"]
                )
            )
            continue
        out.append(
            "### #{:d} {}\n\n{}｜{}｜范围：{}\n\n{}\n\n".format(
                item["id"],
                item["title"],
                item["author_name"],
                stamp(item["created"]),
                item.get("scope") or "未写",
                item["body"] or "（没有正文）",
            )
        )
        for reply in item["replies"]:
            out.append(
                "> 回复｜{}：{}\n\n".format(reply["author_name"], reply["summary"])
            )
    out.append("## 认领中的共享资源\n\n")
    for claim in sorted(data["claims"], key=lambda c: c["resource"]):
        out.append(
            "- `{}`｜{}｜到 {}｜{}\n".format(
                claim["resource"],
                claim["owner_name"],
                stamp(claim["expires"]),
                claim.get("reason", ""),
            )
        )
    return "".join(out)


def cmd_show(args, board, me, name, roster):
    """打印全文：带编号打印单条（不记已读），不带编号打印整块人读视图。

    Returns: 退出码，0 为成功。
    """
    with board as held:
        data = held.read()
        held.write(data)
    if getattr(args, "id", None) is not None:
        _print_item(_find(data, args.id))
        return 0
    sys.stdout.write(render(data))
    return 0


# ── 入口 ───────────────────────────────────────────────────────────────────


def _add_body(parser, need_summary):
    """给子命令加正文与要点两个选项。

    Returns: 无，只往解析器里加选项。
    """
    parser.add_argument(
        "--body", help="正文文件路径（长内容写文件，避免命令行转义出错）"
    )
    parser.add_argument("--body-text", help="正文文字（短内容）")
    if need_summary:
        parser.add_argument(
            "--summary",
            required=True,
            help=f"一句话要点，进提示语，上限 {SUMMARY_LIMIT} 字",
        )


def build_parser():
    """拼出带全部子命令的参数解析器。

    Returns: 参数解析器。
    """
    parser = argparse.ArgumentParser(description="多会话协作看板")
    parser.add_argument("--board", help="看板文件路径；不填则从当前目录往上找")
    parser.add_argument("--me", help="本会话编号；不填则取环境变量 HERMES_SESSION_ID")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("me", help="我是谁、看板在哪")
    p.set_defaults(
        func=lambda a, *r: (
            print(f"本会话：{short(r[1])}（{r[2]}）\n看板：{board_path_of(a)}"),
            0,
        )[1]
    )

    sub.add_parser("sessions", help="本项目在跑的会话").set_defaults(func=cmd_sessions)

    p = sub.add_parser("post", help="发知会（或加 --as-ask 发待办）")
    p.add_argument("title")
    p.add_argument("--summary", required=True)
    p.add_argument("--scope", help="影响范围，如：全分支、模型实验室")
    p.add_argument("--to", default="all", help="all 或会话编号前缀，逗号分隔")
    p.add_argument(
        "--as-ask", action="store_true", help="作为待办发给对方（要对方动手并办结）"
    )
    p.add_argument("--supersedes", type=int, help="本条更正哪一条")
    _add_body(p, False)
    _add_send_flags(p)
    p.set_defaults(func=cmd_post)

    p = sub.add_parser("reply", help="回复某一条（挂在原条下，并提示发起方）")
    p.add_argument("id", type=int)
    p.add_argument("--summary", required=True)
    _add_body(p, False)
    _add_send_flags(p)
    p.set_defaults(func=cmd_reply)

    p = sub.add_parser("done", help="办结发给你的待办")
    p.add_argument("id", type=int)
    _add_send_flags(p)
    p.set_defaults(func=cmd_done)

    sub.add_parser("close", help="撤回自己发的条目").add_argument("id", type=int)
    sub.choices["close"].set_defaults(func=cmd_close)

    p = sub.add_parser("read", help="只记已读，不打印")
    p.add_argument("ids", type=int, nargs="+")
    p.set_defaults(func=cmd_read)

    p = sub.add_parser("inbox", help="看我还没读的（打印全文并记已读）")
    p.add_argument("--all", action="store_true", help="看全部")
    p.add_argument("--peek", action="store_true", help="只看不记已读")
    p.set_defaults(func=cmd_inbox)

    sub.add_parser(
        "unread", help="只列未读的编号和标题（不打印正文、不记已读）"
    ).set_defaults(func=cmd_unread)

    p = sub.add_parser("claim", help="认领共享资源（服务、端口、表、目录）")
    p.add_argument("resource")
    p.add_argument("--reason", default="")
    p.add_argument("--ttl", default="6h", help="认领多久失效，如 30m、6h")
    p.set_defaults(func=cmd_claim)

    p = sub.add_parser("release", help="释放认领")
    p.add_argument("resource")
    p.set_defaults(func=cmd_release)

    p = sub.add_parser("check", help="某资源现在谁在用；被别人有效认领时退出码 4")
    p.add_argument("resource")
    p.set_defaults(func=cmd_check)

    sub.add_parser("claims", help="列出全部认领").set_defaults(func=cmd_claims)
    p = sub.add_parser(
        "show", help="打印人读视图；带编号只打印该条全文（不记已读）"
    )
    p.add_argument("id", type=int, nargs="?")
    p.set_defaults(func=cmd_show)
    sub.add_parser("selftest", help="自测，不连网关").set_defaults(func=cmd_selftest)
    return parser


def _add_send_flags(parser):
    """给子命令加「不投递」「预演」两个开关。

    Returns: 无，只往解析器里加选项。
    """
    parser.add_argument("--no-send", action="store_true", help="只落看板，不投递")
    parser.add_argument(
        "--dry-run", action="store_true", help="打印将投递的提示语，不投递"
    )


def board_path_of(args):
    """定出这次该用哪个看板。

    Returns: 看板文件路径：指定了 --board 就用它，否则从当前目录往上找。
    """
    return find_board(args.board)


def main(argv=None):
    """命令行入口。

    Returns: 退出码：0 成功，2 输入不合法，4 资源被别人有效认领。
    """
    args = build_parser().parse_args(argv)
    if args.cmd == "selftest":
        return cmd_selftest()
    try:
        board_path = find_board(args.board)
        me = args.me or os.environ.get("HERMES_SESSION_ID", "")
        if not me:
            raise SystemExit(
                "认不出本会话：环境里没有 HERMES_SESSION_ID。请用 --me <会话编号> 指定。"
            )
        root = board_path.parent.parent
        roster = sessions_of(root)
        name = roster.get(me, {}).get("name") or _title_of(me) or short(me)
        board = Board(board_path)
        return args.func(args, board, me, name, roster)
    except Usage as exc:
        print(f"输入不合法：{exc}")
        return EXIT_USAGE


# ── 自测 ───────────────────────────────────────────────────────────────────


def _selftest_roster(tmp):
    """自测用的临时会话库：本项目三个在跑的、一个已停的、一个别的项目，外加不该进名册的子代理和定时任务。

    Postconditions: 临时会话库里建好 sessions 表并写入名册行。
    """
    con = sqlite3.connect(globals()["_state_db"]())
    con.executescript(
        "CREATE TABLE sessions(id TEXT, title TEXT, ended_at REAL, last_activity_at REAL, cwd TEXT, source TEXT);"
    )
    moment = now()
    rows = [
        ("local-aaaa111111", "图计算会话", None, moment, tmp, "local"),
        ("local-bbbb222222", "模型实验室会话", None, moment, tmp, "cli"),
        ("local-cccc333333", "名单监测会话", None, moment, tmp, "local"),
        ("local-dddd444444", "已停的会话", moment - 99, moment - 99, tmp, "local"),
        ("local-eeee555555", "别的项目的会话", None, moment, tmp + "-other", "local"),
        (
            "20261212_122910_96e2",
            "Subagent: CONTEXT: #111",
            None,
            moment,
            tmp,
            "subagent",
        ),
        ("local-000bc9b198", "定时任务的会话", None, moment, tmp, "cron"),
        (
            "local-ffff666666",
            "在别的目录干活的会话",
            None,
            moment,
            tmp + "-elsewhere",
            "local",
        ),
    ]
    con.executemany("INSERT INTO sessions VALUES (?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


def _selftest_faults(h):
    """出岔子的路径：非法输入不进看板、只落看板、预演、对方已停、网关拒绝、看板损坏。

    Postconditions: 每个出岔子的路径都记一条自测结论；不通过只记录，不抛出。
    """
    run, capture, expect = h.run, h.capture, h.expect
    sent, board_path, A, B, D = h.sent, h.board_path, h.A, h.B, h.D
    n = len(sent)
    seq = _load(board_path)["seq"]
    worst = build_pointer(
        {
            "id": 999,
            "kind": "ask",
            "title": "标" * 60,
            "summary": "要" * 80,
            "scope": "范" * 24,
            "supersedes": 998,
        },
        "名" * 60,
    )
    expect(
        f"各项都取最长时提示语仍不超过 {POINTER_LIMIT} 字",
        len(worst) <= POINTER_LIMIT,
    )
    expect(
        f"会话名在提示语里截到 {NAME_LIMIT} 字",
        "名" * NAME_LIMIT in worst and "名" * (NAME_LIMIT + 1) not in worst,
    )
    expect(
        "正文文件不存在被拒",
        run(["post", "t", "--summary", "s", "--body", h.tmp + "/没有这个文件"], A)
        == EXIT_USAGE,
    )
    expect(
        "目标不存在被拒",
        run(["post", "t", "--summary", "s", "--to", "local-zzzz"], A) == EXIT_USAGE,
    )
    expect(
        "目标前缀匹配多个被拒",
        run(["post", "t", "--summary", "s", "--to", "local-"], A) == EXIT_USAGE,
    )
    expect("标题为空被拒", run(["post", "  ", "--summary", "s"], A) == EXIT_USAGE)
    expect("没有要点被拒", run(["post", "标题"], A) == EXIT_USAGE)
    expect(
        "不存在的编号被拒",
        run(["reply", "999", "--summary", "s"], A) == EXIT_USAGE,
    )
    expect("被拒的几条都没进看板", _load(board_path)["seq"] == seq)
    expect(
        "只落看板不投递",
        run(["post", "t", "--summary", "s", "--no-send"], A) == 0 and len(sent) == n,
    )
    out = capture(lambda: run(["post", "t2", "--summary", "s2", "--dry-run"], A))
    expect(
        "预演只打印提示语、不投递、不进看板",
        len(sent) == n
        and "预演" in out
        and "s2" in out
        and _load(board_path)["seq"] == seq + 1,
    )
    expect(
        "发给已停的会话：不投递、记为未投递、条目仍在看板",
        run(["post", "t3", "--summary", "s3", "--to", D], A) == 0
        and len(sent) == n
        and _load(board_path)["items"][-1]["delivery"]
        == [{"to": D[:14], "status": "not-running"}],
    )
    globals()["_steer"] = lambda sid, text: (False, "对方没在跑")
    expect(
        "投递被网关拒绝：记为未投递、条目仍在看板、对方收件箱能看到",
        run(["post", "t4", "--summary", "s4", "--to", B], A) == 0
        and _load(board_path)["items"][-1]["delivery"]
        == [{"to": B[:14], "status": "refused"}]
        and "t4" in capture(lambda: run(["inbox"], B)),
    )
    globals()["_steer"] = h.restore
    board_path.write_text("{坏的看板", encoding="utf-8")
    broke = run(["inbox"], A)
    expect(
        "看板损坏时响亮报错且不清空文件",
        isinstance(broke, int)
        and broke != 0
        and board_path.read_text(encoding="utf-8-sig") == "{坏的看板",
    )


def cmd_selftest():
    """不连网关、不碰真实看板：临时看板加临时会话名册，把正常路径和出岔子的路径各走一遍。

    Returns: 退出码：全部通过为 0，有不通过为 1。
    """
    saved_db = globals()["_state_db"]
    saved_steer = globals()["_steer"]
    sent = []
    checks = []

    def expect(label, condition):
        checks.append((label, bool(condition)))

    def run(argv, me):
        """走正式入口；看板损坏时入口直接抛出，这里把抛出折成非零退出码。"""
        try:
            return main(
                ["--board", str(board_path), "--me", me] + [str(a) for a in argv]
            )
        except SystemExit as exc:
            return exc.code if isinstance(exc.code, int) else 1

    try:
        with tempfile.TemporaryDirectory(prefix="collab-selftest-") as tmp:
            tmp = os.path.realpath(
                tmp
            )  # 看板路径会解析成真实路径，名册里的目录要用同一个写法才对得上
            globals()["_state_db"] = lambda: Path(tmp) / "state.db"
            _selftest_roster(tmp)
            board_path = Path(tmp) / ".hermes" / BOARD_NAME
            globals()["_steer"] = lambda sid, text: (
                sent.append((sid, text)) or (True, "自测替身")
            )
            A, B, C, D = (
                "local-aaaa111111",
                "local-bbbb222222",
                "local-cccc333333",
                "local-dddd444444",
            )
            body = Path(tmp) / "body.txt"
            body.write_text("正文第一行\n正文第二行\n", encoding="utf-8")

            listing = capture(lambda: run(["sessions"], A))
            expect(
                "名册只收交互会话：不含子代理和定时任务",
                "Subagent" not in listing and "定时任务" not in listing,
            )
            expect(
                "工作目录不在本项目的会话也能按编号查到名字",
                "在别的目录干活的会话"
                in capture(lambda: run(["me"], "local-ffff666666")),
            )

            # 正常路径：知会群发、待办定向、回复、办结
            expect(
                "群发知会落看板并投递给其余两个在跑会话",
                run(
                    [
                        "post",
                        "库名统一",
                        "--summary",
                        "主库main实验室库lab",
                        "--scope",
                        "全分支",
                        "--body",
                        body,
                        "--to",
                        "all",
                    ],
                    A,
                )
                == 0
                and len(sent) == 2,
            )
            expect("群发不发给已停的会话和别的项目", all(s in (B, C) for s, _ in sent))
            pointer = sent[0][1]
            expect(
                "提示语带编号、要点和不是用户本人的话",
                "#1 知会" in pointer
                and "要点：主库main实验室库lab" in pointer
                and "不是用户本人的话" in pointer,
            )
            expect("提示语不含正文", "正文第一行" not in pointer)
            expect(
                "待办定向只投递给指定会话",
                run(
                    [
                        "post",
                        "重打运行包",
                        "--summary",
                        "带上分页修复",
                        "--as-ask",
                        "--to",
                        B,
                    ],
                    A,
                )
                == 0
                and len(sent) == 3
                and sent[-1][0] == B,
            )
            expect(
                "无关会话看不到定向待办", "#2" not in capture(lambda: run(["inbox"], C))
            )
            expect(
                "发起方自己看不到自己发的",
                "#1" not in capture(lambda: run(["inbox"], A)),
            )
            expect(
                "目标会话能看到待办全文并记已读",
                "#2 待办" in capture(lambda: run(["inbox"], B))
                and "#2" not in capture(lambda: run(["inbox"], B)),
            )
            expect(
                "回复挂在原条下并提示发起方",
                run(
                    [
                        "reply",
                        "2",
                        "--summary",
                        "包已重打校验值abc",
                        "--body-text",
                        "证据见output目录",
                    ],
                    B,
                )
                == 0
                and sent[-1][0] == A
                and "#2 回复" in sent[-1][1],
            )
            expect(
                "发起方能看到回复",
                "包已重打校验值abc" in capture(lambda: run(["inbox"], A)),
            )
            expect(
                "不是发给你的条目不能回复",
                run(["reply", "2", "--summary", "我也要插一句"], C) == EXIT_USAGE,
            )
            expect(
                "无关会话看不到别人条目下的回复",
                "包已重打校验值abc" not in capture(lambda: run(["inbox"], C)),
            )
            F = "local-ffff666666"  # 工作目录不在本项目、发群发时还不存在的会话
            late = capture(lambda: run(["unread"], F))
            expect(
                "群发的条目后来者也能看到，定向的看不到",
                "#1 知会" in late and "#2" not in late,
            )
            expect(
                "未读清单不带正文、不记已读；读过收件箱后才算已读",
                "正文第一行" not in late
                and "正文第一行" in capture(lambda: run(["inbox"], F))
                and "未读 0 条" in capture(lambda: run(["unread"], F)),
            )
            expect(
                "办结待办并通知发起方",
                run(["done", "2"], B) == 0
                and sent[-1][0] == A
                and "已办完" in sent[-1][1],
            )
            expect(
                "办结后待办不再出现在收件箱",
                "#2" not in capture(lambda: run(["inbox", "--peek"], B)),
            )

            # 更正
            expect(
                "更正后旧条标为被更正",
                run(
                    [
                        "post",
                        "库名统一（更正）",
                        "--summary",
                        "旧环境变量名全部作废",
                        "--supersedes",
                        "1",
                    ],
                    A,
                )
                == 0,
            )
            view = board_path.with_name(VIEW_NAME).read_text(encoding="utf-8-sig")
            expect(
                "人读视图里旧条划掉并指向新条", "~~#1 库名统一~~（已被#3 更正）" in view
            )
            expect(
                "不能更正别人发的条目",
                run(["post", "x", "--summary", "y", "--supersedes", "3"], B)
                == EXIT_USAGE,
            )
            expect(
                "不能重复更正同一条",
                run(["post", "x", "--summary", "y", "--supersedes", "1"], A)
                == EXIT_USAGE,
            )

            # 认领
            expect(
                "认领成功",
                run(
                    [
                        "claim",
                        "service:aml-seo",
                        "--reason",
                        "起服验证",
                        "--ttl",
                        "30m",
                    ],
                    A,
                )
                == 0,
            )
            expect(
                "别人认领同一资源被拒（退出码 4）",
                run(["claim", "service:aml-seo", "--reason", "x"], B)
                == EXIT_HELD_BY_OTHER,
            )
            expect(
                "检查资源被别人占着（退出码 4）",
                run(["check", "service:aml-seo"], B) == EXIT_HELD_BY_OTHER,
            )
            expect("认领人自己检查通过", run(["check", "service:aml-seo"], A) == 0)
            expect(
                "不能替别人释放",
                run(["release", "service:aml-seo"], B) == EXIT_HELD_BY_OTHER,
            )
            expect("认领人自己释放", run(["release", "service:aml-seo"], A) == 0)
            expect("释放后别人可认领", run(["claim", "service:aml-seo"], B) == 0)
            expect(
                "过期认领不拦人",
                _expire(board_path, "service:aml-seo")
                and run(["claim", "service:aml-seo"], A) == 0,
            )
            expect(
                "认领人已停时不拦人",
                run(["claim", "table:T3X_GANG_TRANS"], D) == 0
                and run(["claim", "table:T3X_GANG_TRANS"], A) == 0,
            )

            _selftest_faults(
                SimpleNamespace(
                    run=run,
                    capture=capture,
                    expect=expect,
                    sent=sent,
                    board_path=board_path,
                    tmp=tmp,
                    A=A,
                    B=B,
                    D=D,
                    restore=saved_steer,
                )
            )
    finally:
        globals()["_state_db"] = saved_db
        globals()["_steer"] = saved_steer
    failed = [label for label, ok in checks if not ok]
    for label, ok in checks:
        print(("通过  " if ok else "不通过") + " " + label)
    print(f"自测：{len(checks)} 项，不通过 {len(failed)} 项")
    return 1 if failed else 0


def capture(fn):
    """接住函数打印出来的文字。

    Returns: fn 打印出来的全部文字。
    """
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        fn()
    return buffer.getvalue()


def _load(board_path):
    """读看板并核对结构。

    Returns: 看板内容字典。
    Raises: Usage — 文件不是合法的看板，或不是看板工具写出的结构。
    """
    return json.loads(Path(board_path).read_text(encoding="utf-8-sig"))


def _expire(board_path, resource):
    """把这个资源名下的认领标成过期并写回看板。

    Postconditions: 该资源名下的认领 expires 都置为 1，看板文件已写回。
    Returns: 恒为 True。
    """
    data = _load(board_path)
    for claim in data["claims"]:
        if claim["resource"] == resource:
            claim["expires"] = 1
    Path(board_path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return True


if __name__ == "__main__":
    sys.exit(main())
