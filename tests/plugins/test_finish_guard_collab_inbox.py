"""finish_guard collab_inbox：每轮开工提醒协作看板未读（回归测试）。

缺口形态：看板工具只在对方回合正在跑时才投递得到提示；会话闲着时条目留在
看板上没有人来取（实测 5 个在跑会话群发：3 个排队，2 个因「此刻没有在跑的
回合」未发送）。本模块补上取的触发点：pre_llm_call 读一次看板，有未读就
注入编号与标题，正文由会话自己执行 inbox 拉。

锁六件事：T1 接收方被提醒且提醒不带正文；T2 同一批未读只提醒一次；T3 读完
收件箱不再提醒；T4 发起方、无关会话、子代理不被提醒；T5 没有看板、看板
损坏、查不到工作目录时不注入也不抛错；T6 来了新条目再次提醒。
"""

from __future__ import annotations

import sqlite3

import pytest

from plugins import _shared_state
from plugins.finish_guard import collab_inbox as ci
from plugins.finish_guard import session_collab as sc

A, B, C = "local-aaaa111111", "local-bbbb222222", "local-cccc333333"


def _turn(sid, **extra):
    return ci.on_pre_llm_call(session_id=sid, task_id="", user_message="继续", **extra)


@pytest.fixture
def board_env(tmp_path, monkeypatch):
    """一个带看板的项目：三个本项目会话，发送换成替身，三个会话的工作目录都指到项目子目录。"""
    project = tmp_path / "项目"
    (project / ".git").mkdir(parents=True)
    (project / "子目录").mkdir()
    db = tmp_path / "state.db"
    con = sqlite3.connect(db)
    con.executescript(
        "CREATE TABLE sessions(id TEXT, title TEXT, ended_at REAL, last_activity_at REAL, cwd TEXT, source TEXT);"
    )
    con.executemany(
        "INSERT INTO sessions VALUES (?,?,?,?,?,?)",
        [
            (A, "发起方会话", None, sc.now(), str(project), "local"),
            (B, "接收方会话", None, sc.now(), str(project), "local"),
            (C, "无关会话", None, sc.now(), str(project), "local"),
        ],
    )
    con.commit()
    con.close()

    monkeypatch.setattr(sc, "_state_db", lambda: db)
    monkeypatch.setattr(sc, "_steer", lambda sid, text: (True, "测试替身"))
    monkeypatch.setattr(ci, "_session_cwd", lambda sid: str(project / "子目录"))
    for sid in (A, B, C):
        _shared_state.clear_session(sid)
    yield project


def _board(project):
    return project / ".hermes" / sc.BOARD_NAME


def _post(project, who, *extra):
    code = sc.main(
        [
            "--board",
            str(_board(project)),
            "--me",
            who,
            "post",
            "标题甲",
            "--summary",
            "要点甲",
            "--body-text",
            "正文里的机密内容",
            *extra,
        ]
    )
    assert code == 0


def test_receiver_is_reminded_without_body(board_env):
    """T1：接收方开工被提醒，提醒里有编号、标题和怎么读，没有正文。"""
    project = board_env
    _post(project, A)
    out = _turn(B)
    assert out is not None and "#1 知会" in out["context"]
    assert "标题甲" in out["context"] and "inbox" in out["context"]
    assert "正文里的机密内容" not in out["context"]


def test_same_unread_is_reminded_once_then_again_on_new_item(board_env):
    """T2 + T6：同一批未读只提醒一次；来了新条目再提醒一次。"""
    project = board_env
    _post(project, A)
    assert _turn(B) is not None
    assert _turn(B) is None
    _post(project, A)
    again = _turn(B)
    assert again is not None and "#2 知会" in again["context"]


def test_inbox_read_clears_the_reminder(board_env, capsys):
    """T3：会话执行过 inbox（记已读）之后，开工不再被提醒。"""
    project = board_env
    _post(project, A)
    assert _turn(B) is not None
    assert sc.main(["--board", str(_board(project)), "--me", B, "inbox"]) == 0
    assert "正文里的机密内容" in capsys.readouterr().out
    assert _turn(B) is None


def test_author_unrelated_and_subagent_are_not_reminded(board_env):
    """T4：发起方不因自己发的被提醒；定向待办无关会话看不到；子代理不提醒；目标会话看到「待你办」。"""
    project = board_env
    _post(project, A, "--as-ask", "--to", B)
    assert _turn(A) is None
    assert _turn(C) is None
    assert _turn(B, parent_session_id=A) is None
    out = _turn(B)
    assert out is not None and "待你办" in out["context"]


def test_silent_when_board_missing_corrupt_or_cwd_unknown(board_env, monkeypatch):
    """T5：没有看板、看板损坏、查不到工作目录——都不注入、不抛错，坏文件原样留着。"""
    project = board_env
    assert _turn(B) is None
    _post(project, A)
    board = _board(project)
    board.write_text("{坏的看板", encoding="utf-8")
    assert _turn(B) is None
    assert board.read_text(encoding="utf-8") == "{坏的看板"
    monkeypatch.setattr(ci, "_session_cwd", lambda sid: None)
    assert _turn(B) is None


def test_session_cwd_comes_from_the_session_row(tmp_path, monkeypatch):
    """工作目录按会话编号查会话库；会话库不在或没有这一行时返回 None。"""
    db = tmp_path / "state.db"
    con = sqlite3.connect(db)
    con.executescript("CREATE TABLE sessions(id TEXT, cwd TEXT);")
    con.execute("INSERT INTO sessions VALUES (?, ?)", (B, str(tmp_path)))
    con.commit()
    con.close()
    monkeypatch.setattr(sc, "_state_db", lambda: db)
    assert ci._session_cwd(B) == str(tmp_path)
    assert ci._session_cwd("local-没有这个会话") is None
    monkeypatch.setattr(sc, "_state_db", lambda: tmp_path / "不存在.db")
    assert ci._session_cwd(B) is None
