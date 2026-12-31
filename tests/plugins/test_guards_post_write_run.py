"""guards.post_write_run 不变式测试。

覆盖场景（正反例对照）：
- 正例: 改了源码 A 没跑任何命令，又去写源码 B → block，信息点名 A 并给出运行命令
- 负例: 改了 A 之后跑过一条点名 A 的测试命令（成功）→ 再写 B 放行
- 负例: 跑过点名 A 的命令但退出码非 0 → 算跑过（事中循环看的是跑没跑，红是中间态）
- 负例: 连续改同一个文件 → 不提醒
- 负例: 命令没点名 A（只点名别的文件，或只是 grep/cat 看 A）→ 仍然 block
- 负例: 写的是测试文件或 __init__.py → 不登记
- 负例: 行内豁免 `# run-ok: <理由>` → 不登记
- 负例: scratch 目录下的文件 → 不登记
- fail-open: args=None 异常形态 → 放行不抛
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

# red-ok: 与新模块 plugins/guards/post_write_run.py 同批新增，改动前的代码里没有这个模块，测试在收集阶段就报错

from plugins.guards import post_write_run
from plugins.guards.post_write_run import on_post_tool_call, on_pre_tool_call


@pytest.fixture(autouse=True)
def _not_scratch(monkeypatch):
    monkeypatch.setattr(post_write_run, "_target_is_scratch", lambda path: False)


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg2").mkdir()
    (repo / "scripts").mkdir()
    (repo / "scripts" / "run_tests.sh").write_text("#!/bin/sh\n")
    (repo / "pyproject.toml").write_text("[project]\nname='pkg'\n")
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    (repo / "pkg" / "other.py").write_text("x = 1\n")
    return repo


def _wrote(repo: Path, sid: str, name: str, content: str = "def add(a, b):\n    return a - b\n") -> None:
    on_post_tool_call(session_id=sid, tool_name="patch", args={"path": str(repo / "pkg" / name), "new_string": content},
                      result=json.dumps({"success": True}))


def _next_write(repo: Path, sid: str, name: str = "other.py", module: str = "pkg2") -> dict:
    # 默认写到另一个模块（pkg2）：「换模块」才触发改完必跑；同模块场景传 module="pkg"
    return on_pre_tool_call(session_id=sid, tool_name="patch",
                            args={"path": str(repo / module / name), "new_string": "x = 2\n"})


def _ran(sid: str, command: str, exit_code: int = 0) -> None:
    on_post_tool_call(session_id=sid, tool_name="terminal", args={"command": command},
                      result=json.dumps({"output": "", "exit_code": exit_code, "error": None}))


def test_same_module_next_write_is_allowed_until_module_done(tmp_path: Path) -> None:
    # SOUL.md「一个模块改完再统一构建核验」：同模块内换文件不打断，跨模块才拦
    repo = _repo(tmp_path)
    _wrote(repo, "s-mod", "calc.py")
    assert _next_write(repo, "s-mod", module="pkg") == {}  # 期望: 同模块继续写，不被逼着每文件跑一次
    r = _next_write(repo, "s-mod")
    assert r.get("action") == "block" and "calc.py" in r["message"]  # 期望: 换模块前必须先跑


def test_written_but_never_run_blocks_next_write(tmp_path: Path) -> None:
    # weaken-ok: 行为按设计变更——同模块换文件放行，只有跨模块才拦（见上一条测试）
    repo = _repo(tmp_path)
    _wrote(repo, "s-unrun", "calc.py")
    r = _next_write(repo, "s-unrun")
    assert r.get("action") == "block"  # 期望: 改了 calc.py 没跑过就换模块，提醒
    assert "calc.py" in r["message"]  # 期望: 信息点名文件
    assert "scripts/run_tests.sh" in r["message"]  # 期望: 信息给出项目登记的运行命令


def test_named_test_run_clears(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _wrote(repo, "s-ran", "calc.py")
    _ran("s-ran", "scripts/run_tests.sh tests/pkg/test_calc.py")
    assert _next_write(repo, "s-ran") == {}  # 期望: 跑过点名文件的测试即放行


def test_failed_run_still_counts_as_run(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _wrote(repo, "s-red", "calc.py")
    _ran("s-red", "python -m pytest tests/pkg/test_calc.py", exit_code=1)
    assert _next_write(repo, "s-red") == {}  # 期望: 跑红也是跑了，红由测试结果本身说话


def test_same_file_edits_do_not_nag(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _wrote(repo, "s-same", "calc.py")
    assert _next_write(repo, "s-same", name="calc.py", module="pkg") == {}  # 期望: 同一文件连续改不打断


def test_unrelated_or_read_only_command_does_not_clear(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _wrote(repo, "s-other", "calc.py")
    _ran("s-other", "scripts/run_tests.sh tests/pkg/test_other.py")
    assert _next_write(repo, "s-other").get("action") == "block"  # 期望: 跑的是别的文件不算
    _wrote(repo, "s-look", "calc.py")
    _ran("s-look", "cat pkg/calc.py")
    assert _next_write(repo, "s-look").get("action") == "block"  # 期望: 只看不算跑


def test_tests_and_dunder_init_not_tracked(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _wrote(repo, "s-tests", "test_calc.py", content="def test_x():\n    assert 1\n")
    _wrote(repo, "s-tests", "__init__.py")
    assert _next_write(repo, "s-tests") == {}  # 期望: 测试文件与包文件不登记


def test_inline_waiver(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _wrote(repo, "s-waive", "calc.py", content="x = 1  # run-ok: 纯常量改动\n")
    r = _next_write(repo, "s-waive", name="other.py")
    assert "POST-WRITE-RUN" not in str(r)  # 期望: 行内豁免不登记待跑（契约先行是另一条提醒，见下方用例）


def test_fail_open_on_malformed_args(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _wrote(repo, "s-bad", "calc.py")
    on_post_tool_call(session_id="s-bad", tool_name="terminal", args=None, result="not json")
    on_pre_tool_call(session_id="s-bad", tool_name="write_file", args=None)
    assert _next_write(repo, "s-bad").get("action") == "block"  # 期望: 异常形态不抛，也不被当成运行证据


def _first_write(repo: Path, sid: str, name: str = "calc.py", content: str = "def add(a, b):\n    return a - b\n") -> dict:
    return on_pre_tool_call(session_id=sid, tool_name="patch", args={"path": str(repo / "pkg" / name), "new_string": content})


def test_contract_first_reminds_when_no_test_no_run(tmp_path: Path) -> None:
    r = _first_write(_repo(tmp_path), "s-cf")
    assert r.get("action") == "block"  # 期望: 没有验收标准就动手，提醒
    assert "契约先行" in r["message"] and "calc.py" in r["message"]


def test_contract_first_allows_after_writing_a_test(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _wrote(repo, "s-cf-test", "test_calc.py", content="def test_add():\n    assert 1\n")
    assert _first_write(repo, "s-cf-test") == {}  # 期望: 先写了测试即放行


def test_contract_first_allows_after_running_named_test_even_red(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _ran("s-cf-red", "python -m pytest tests/pkg/test_calc.py", exit_code=1)
    assert _first_write(repo, "s-cf-red") == {}  # 期望: 先跑现有测试复现（红）即放行


def test_contract_first_not_repeated_for_same_file(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    sid = "s-cf-twice"
    _first_write(repo, sid)
    assert _first_write(repo, sid) == {}  # 期望: 同一文件第二次写不再提契约先行


def test_contract_first_waived_by_run_ok(tmp_path: Path) -> None:
    r = _first_write(_repo(tmp_path), "s-cf-ok", content="LIMIT = 5  # run-ok: 纯常量\n")
    assert r == {}  # 期望: 行内豁免同时豁免契约先行


def _generated_repo(tmp_path: Path, sid: str) -> tuple[Path, Path]:
    """造一个「生成式产物 + 生成器脚本」的项目：产物文件头声明由 tools/gen_contract.py 生成。"""
    repo = _repo(tmp_path)
    (repo / "tools").mkdir()
    (repo / "tools" / "gen_contract.py").write_text("# 生成器\n")
    artifact = repo / "sql" / "contract.sql"
    artifact.parent.mkdir()
    artifact.write_text("-- 由 tools/gen_contract.py 生成，不要手改\nSELECT 1;\n")
    return repo, artifact


def test_generated_artifact_tracked_via_its_generator(tmp_path: Path) -> None:
    repo, artifact = _generated_repo(tmp_path, "s-gen")
    on_post_tool_call(session_id="s-gen", tool_name="write_file",
                      args={"path": str(artifact), "content": "-- 手改了一行\n"},
                      result=json.dumps({"success": True}))
    r = on_pre_tool_call(session_id="s-gen", tool_name="write_file",
                         args={"path": str(repo / "out.txt"), "content": "hi"})
    assert r.get("action") == "block"  # 期望: 改了生成式产物却没重跑生成器，拦
    assert "gen_contract.py" in r["message"]  # 期望: 点名的是生成器脚本，不是产物文件名


def test_generated_artifact_allowed_after_check_run(tmp_path: Path) -> None:
    repo, artifact = _generated_repo(tmp_path, "s-gen-ok")
    on_post_tool_call(session_id="s-gen-ok", tool_name="write_file",
                      args={"path": str(artifact), "content": "-- 手改了一行\n"},
                      result=json.dumps({"success": True}))
    _ran("s-gen-ok", "python tools/gen_contract.py --check")
    r = on_pre_tool_call(session_id="s-gen-ok", tool_name="write_file",
                         args={"path": str(repo / "out.txt"), "content": "hi"})
    assert r == {}  # 期望: 跑过生成器的 --check 后放行


def _verify(sid: str, paths: list[str], attempt: int = 0) -> dict:
    return post_write_run.on_pre_verify(session_id=sid, attempt=attempt, changed_paths=paths)


def test_pre_verify_continues_when_written_file_never_run(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    target = str(repo / "pkg" / "calc.py")
    _wrote(repo, "s-pv", "calc.py")
    r = _verify("s-pv", [target])
    assert r.get("action") == "continue"  # 期望: 写了没跑就要收尾 → 机器按记账续跑
    assert "calc.py" in r["message"]


def test_pre_verify_passes_after_named_run(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _wrote(repo, "s-pv-ran", "calc.py")
    _ran("s-pv-ran", "scripts/run_tests.sh tests/pkg/test_calc.py")
    assert _verify("s-pv-ran", [str(repo / "pkg" / "calc.py")]) == {}  # 期望: 跑过后放行


def test_pre_verify_gives_up_after_max_nudges(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _wrote(repo, "s-pv-max", "calc.py")
    assert _verify("s-pv-max", [str(repo / "pkg" / "calc.py")], attempt=post_write_run._MAX_VERIFY_NUDGES) == {}  # 期望: 续跑达上限不再续跑
