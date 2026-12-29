"""finish_guard 中途停轮判定回归测试。

事故形态（2026-12-23 用户主诉「hermes 总是事情还没做完就停下来了」；state.db 全量
实测 12-16 至 12-23 共 165 次催促、26 个会话，107 条停轮前回复归因）：
  ① 判定只看末 200 字（_tail_text），而门禁自要求的「依据/反证/未验证」结尾段
     占 200-500 字，正文里的「我按序继续推进」「下一轮继续」永不入判定；
  ② _LEGIT_ASK_RE 的裸词（覆盖/删除/清空）在全文任意位置命中即整条放行，
     107 条停轮前回复里 82 条被「测试覆盖/附件删除」类普通叙述直接豁免；
  ③ 手上任务（standing_work_order）续跑提醒只送达一次且仅零写入回合生效，
     用户每次「继续」只买到一次强制续跑。

本文件锁五件事：T1 正文宣言命中（含结尾段剥离）、T2 裸词豁免不再否决、
T3 完成声明/真拍板豁免不误伤、T4 等待后台话术命中、T5 活进程清单读取与
pre_verify 通道接入、T6 同一条派活的续跑提醒在用户再次派活时重新武装。
"""

from __future__ import annotations

import json

from plugins import _message_intent as intent
from plugins import finish_guard as fg

_FOOTER = "\n依据：实测见 scripts。\n反证：重跑回归脚本。\n未验证：无"


def test_body_declaration_with_footer_caught() -> None:
    """T1：宣言在正文、结尾三行占住尾部 → 必须命中（现行只看末 200 字的缺口）。"""
    text = "剩余两项：导出与初始化编排，逐张表定列。" + "补充说明。\n" * 30
    text += "我按序继续推进。" + _FOOTER
    assert fg._is_midway_stop(text) is True  # 期望: 正文宣言被拦


def test_coverage_word_no_longer_vetoes() -> None:
    """T2：「测试覆盖」里的覆盖不得再把整条回复豁免掉（82/107 的最大单一漏洞）。"""
    text = "本批用例测试覆盖 82%。剩余两处缺陷我接着修完。" + _FOOTER
    assert fg._is_midway_stop(text) is True  # 期望: 普通叙述词不再豁免


def test_done_and_decision_wait_exempt() -> None:
    """T3：完成声明与真拍板语境（必须先确认）仍放行。"""
    assert fg._is_midway_stop("三个目标全部完成，已全部推送。" + _FOOTER) is False
    assert fg._is_midway_stop(
        "必须先确认：是否删除生产表？方案A/B与默认动作如下…" + _FOOTER
    ) is False
    assert fg._is_midway_stop("这个函数做分页，参数是页号。") is False


def test_waiting_language_caught() -> None:
    """T4：等后台/等他会话的话术命中（用户令：等后台任务原地等，禁回完就停）。"""
    assert fg._is_midway_stop("全量检查还在后台跑，出结果我就汇总收尾并提交。") is True
    assert fg._is_midway_stop("构建被别的会话占着，等它结束后我再动。" + _FOOTER) is True


def test_live_background_processes_reads_checkpoint(tmp_path, monkeypatch) -> None:
    """T5：从 HERMES_HOME/processes.json 读本会话仍在跑的后台进程清单。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    tmp_path.joinpath("processes.json").write_text(
        json.dumps([
            {"session_id": "ps_live", "owner_task_id": "s_midway", "started_at": 1},
            {"session_id": "ps_other", "owner_task_id": "s_else", "started_at": 1},
        ]),
        encoding="utf-8",
    )
    assert fg._live_background_processes("s_midway") == ["ps_live"]  # 期望: 只认本会话的
    assert fg._live_background_processes("s_none") == []
    tmp_path.joinpath("processes.json").unlink()
    assert fg._live_background_processes("s_midway") == []  # 期望: 读失败 fail-open


def test_user_deferred_process_does_not_force_wait_again(tmp_path, monkeypatch) -> None:
    """用户催下来的回合：已交还后台的旧进程不得再次触发强制 wait。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    tmp_path.joinpath("processes.json").write_text(
        json.dumps([
            {
                "session_id": "ps_deferred",
                "owner_task_id": "s_deferred",
                "deferred_by_user": True,
            },
        ]),
        encoding="utf-8",
    )
    assert fg._live_background_processes("s_deferred") == []
    result = fg._on_pre_verify(
        session_id="s_deferred",
        attempt=0,
        changed_paths=[],
        final_response="已按你的新消息处理。" + _FOOTER,
    )
    assert result == {}


def test_pre_verify_nudges_when_live_process_running(tmp_path, monkeypatch) -> None:
    """T5：写入回合收尾时本会话仍有后台进程在跑 → 强制续跑原地等。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    tmp_path.joinpath("processes.json").write_text(
        json.dumps([{"session_id": "ps_live", "owner_task_id": "s_mw2"}]),
        encoding="utf-8",
    )
    r = fg._on_pre_verify(
        session_id="s_mw2",
        attempt=0,
        changed_paths=["some/file.py"],
        final_response="阶段汇报：清单已梳理。" + _FOOTER,
    )
    assert r.get("action") == "continue"  # 期望: 有活进程必拦
    assert "process_manage" in r.get("message", "")


def test_pre_verify_midway_write_branch(tmp_path, monkeypatch) -> None:
    """T5：写入回合 + 正文继续宣言（无活进程）→ 强制续跑。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    r = fg._on_pre_verify(
        session_id="s_mw3",
        attempt=0,
        changed_paths=["some/file.py"],
        final_response="测试覆盖 82%。剩余两处我接着修完。" + _FOOTER,
    )
    assert r.get("action") == "continue"  # 期望: 宣言在正文也要拦


def test_pre_verify_attempt_cap_holds_for_midway(tmp_path, monkeypatch) -> None:
    """T5：attempt 上限对中途停轮判定同样生效（防死循环预算不豁免）。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    r = fg._on_pre_verify(
        session_id="s_mw4",
        attempt=fg._MAX_PRE_VERIFY_NUDGES,
        changed_paths=["some/file.py"],
        final_response="剩余两处我接着修完。" + _FOOTER,
    )
    assert r.get("action") != "continue"  # 期望: 超上限放行


def test_work_order_nudge_re_arms_on_new_dispatch(tmp_path, monkeypatch) -> None:
    """T6：同一派活停轮，连续返回 continue（不再「只提醒一次」），直到 attempt 上限。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    sid = "s_mw5"
    intent.record_turn_intent(sid, "把导出脚本修复并提交")
    first = fg._on_pre_verify(
        session_id=sid, attempt=0, changed_paths=[],
        final_response="是的，那个函数在 utils.py 里。",
    )
    assert first.get("action") == "continue"  # 期望: 插话答完不放走
    second = fg._on_pre_verify(
        session_id=sid, attempt=1, changed_paths=[],
        final_response="是的，那个函数在 utils.py 里。",
    )
    assert second.get("action") == "continue"  # 期望: 同一条派活第二次停轮仍续跑
    intent.record_turn_intent(sid, "继续")
    third = fg._on_pre_verify(
        session_id=sid, attempt=0, changed_paths=[],
        final_response="好的，函数位置如上。",
    )
    assert third.get("action") == "continue"  # 期望: 用户再次派活后重新拦


# 实测原话（2026-12-23 网关重启后 90 分钟，用户催「继续」「能推进的要继续啊」前的回复）：
# 回复没有任何「继续/下一步」宣言，只在正文或结尾段里自己写明「还没完成」「还没开始」，
# 写入回合与回答提问的回合都被放走。新规则：有手上任务的会话，回复自述没做完就必须续跑。
_UNDONE_WRITE_CLOSE = (
    "当前代码上的验证通过了：4 passed，退出码 0。代码和用例都已提交并推送。\n\n"
    "---\n\n依据：pytest 原始输出。\n"
    "反证：删掉那一行再跑同一条命令，用例应失败。\n"
    "未验证：方案第一步第 2 项（入参校验的提交前拦截）还没开始。"
)
_UNDONE_ANSWER_CLOSE = (
    "这一轮做的是一件事：缺陷清零。已提交并推送。\n\n还没完成的\n\n"
    "- 行内环境上的事务行为没验过。\n- 页面提示文字没有在浏览器里实测。\n\n"
    "依据：以上数字来自本轮工具输出。反证：跑门禁脚本。未验证：行内环境、页面实测。"
)


def test_write_turn_declaring_undone_work_is_caught(tmp_path, monkeypatch) -> None:
    """T7a：写入回合，结尾段里写「还没开始」→ 强制续跑。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    sid = "s_undone1"
    intent.record_turn_intent(sid, "持续推进方案第一步")  # 不被认成派活：写入回合不依赖派活记录
    r = fg._on_pre_verify(
        session_id=sid, attempt=0, changed_paths=["tools/scan.py"],
        final_response=_UNDONE_WRITE_CLOSE,
    )
    assert r.get("action") == "continue"  # 期望: 自述没做完的收尾被拦
    assert "没做完" in r.get("message", "")  # 期望: 消息点名自述未完成


def test_answer_turn_listing_undone_work_resumes_in_working_session(tmp_path, monkeypatch) -> None:
    """T7b：回答「还有哪些没完成」的回合，会话有手上任务 → 仍强制续跑。

    2026-12-23 起不再有「提醒已送达就不再续跑」的标记：同一条派活未做完前，
    每次停轮都要接上（靠 attempt 上限 3 收敛），所以这里直接断言续跑。
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    sid = "s_undone2"
    intent.record_turn_intent(sid, "接手会话并持续推进")
    intent.record_turn_intent(sid, "继续")
    intent.record_turn_intent(sid, "你都做了些啥，还有哪些没完成的？")
    r = fg._on_pre_verify(
        session_id=sid, attempt=0, changed_paths=[], final_response=_UNDONE_ANSWER_CLOSE,
    )
    assert r.get("action") == "continue"  # 期望: 列了 6 条没做完的活不许停


def test_work_order_resumes_on_every_stop_until_cap(tmp_path, monkeypatch) -> None:
    """T7d：同一条派活连续停轮，到 attempt 上限前每次都强制续跑（不再「只提醒一次」）。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    sid = "s_work_order_repeat"
    intent.record_turn_intent(sid, "把导出脚本修复并提交")
    for attempt in (0, 1, 2):
        r = fg._on_pre_verify(
            session_id=sid, attempt=attempt, changed_paths=[],
            final_response="剩余两处我接着修完。" + _FOOTER,
        )
        assert r.get("action") == "continue", f"attempt={attempt} 应当续跑"
    capped = fg._on_pre_verify(
        session_id=sid, attempt=3, changed_paths=[],
        final_response="剩余两处我接着修完。" + _FOOTER,
    )
    assert capped.get("action") != "continue", "到上限 3 必须放行，否则无限循环"


def test_undone_nudge_once_per_work_order(tmp_path, monkeypatch) -> None:
    """T7c：同一个派活只提醒一次；用户再发「继续」后重新武装。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    sid = "s_undone3"
    intent.record_turn_intent(sid, "持续推进方案第一步")
    intent.record_turn_intent(sid, "继续")
    first = fg._on_pre_verify(
        session_id=sid, attempt=0, changed_paths=["a.py"],
        final_response=_UNDONE_WRITE_CLOSE,
    )
    assert first.get("action") == "continue"  # 期望: 首次拦下
    assert "没做完" in first.get("message", "")  # 期望: 拦下用的是自述未完成这条规则
    second = fg._on_pre_verify(
        session_id=sid, attempt=0, changed_paths=["a.py"], final_response=_UNDONE_WRITE_CLOSE,
    )
    assert "没做完" not in second.get("message", "")  # 期望: 同一派活不重复纠缠
    intent.record_turn_intent(sid, "继续")
    third = fg._on_pre_verify(
        session_id=sid, attempt=0, changed_paths=[], final_response=_UNDONE_WRITE_CLOSE,
    )
    assert third.get("action") == "continue"  # 期望: 再次派活后重新拦


def test_pure_qa_session_and_decision_wait_exempt(tmp_path, monkeypatch) -> None:
    """T7d：没有手上任务的纯问答会话不拦；真请用户拍板的回复不拦。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    qa = "s_undone_qa_unrecorded"
    r = fg._on_pre_verify(
        session_id=qa, attempt=0, changed_paths=[],
        final_response="文档里第 6 步管理界面的第 4 页还没完成。",
    )
    assert r == {}  # 期望: 纯问答会话不受影响
    work = "s_undone_ask"
    intent.record_turn_intent(work, "持续推进方案第一步")
    r = fg._on_pre_verify(
        session_id=work, attempt=0, changed_paths=["a.py"],
        final_response="必须先确认：是否重出一次带入包（约 2G）？另有一项还没完成，等你定后一起做。",
    )
    assert "没做完" not in r.get("message", "")  # 期望: 真拍板不走这条规则


# 实测原话（2026-12-23 14:30，会话 d0058172）：完整结论发完后，门禁连打三次回，
# 尾巴上多出「归约记录改好了」「那次被拦的命令有下文」「本回合没有未提交的改动」等
# 只补差异的短消息，完整结论被顶上去，用户要往上翻才能看到。
def _git_repo(tmp_path):
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "t"], check=True)


def test_commit_evidence_nudge_skips_ignored_and_outside_repo(tmp_path, monkeypatch) -> None:
    """T8a：改动全在不入库目录/仓库外时，「无提交证据」不再打回（误报 3 次的来源）。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    (repo / ".gitignore").write_text("output/\n", encoding="utf-8")
    (repo / "committed.py").write_text("x = 1\n", encoding="utf-8")
    import subprocess
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "init"], check=True)
    (repo / "output").mkdir()
    (repo / "output" / "evidence.py").write_text("# 证据\n", encoding="utf-8")
    outside = tmp_path / "outside" / "note.md"
    outside.parent.mkdir()
    outside.write_text("笔记", encoding="utf-8")
    r = fg._on_pre_verify(
        session_id="s_t8a", attempt=0,
        changed_paths=[str(repo / "output" / "evidence.py"), str(outside)],
        final_response="处理完，证据已归档。",
    )
    assert r == {}  # 期望: 没有真未提交的代码文件就不打回


def test_commit_evidence_nudge_still_fires_on_real_uncommitted_code(tmp_path, monkeypatch) -> None:
    """T8b：仓库里真有未提交的代码文件时照旧打回。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo2"
    repo.mkdir()
    _git_repo(repo)
    (repo / "scan.py").write_text("x = 1\n", encoding="utf-8")
    import subprocess
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "init"], check=True)
    (repo / "scan.py").write_text("x = 2\n", encoding="utf-8")
    r = fg._on_pre_verify(
        session_id="s_t8b", attempt=0,
        changed_paths=[str(repo / "scan.py")],
        final_response="修完了，还没提交。",
    )
    assert r.get("action") == "continue"  # 期望: 真未提交照旧强制先提交
    assert "commit" in r.get("message", "")


def test_continue_nudges_demand_full_rewrite_of_final_answer(tmp_path, monkeypatch) -> None:
    """T8c：所有续跑提示都要求整条重写完整结论，禁止只发差异段（尾巴消息的根治）。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    r = fg._on_pre_verify(
        session_id="s_t8c", attempt=0, changed_paths=["a.py"],
        final_response="测试覆盖 82%。剩余两处我接着修完。",
    )
    assert r.get("action") == "continue"
    assert "整条重写" in r.get("message", "")  # 期望: 完整结论必须重写在最后一条
