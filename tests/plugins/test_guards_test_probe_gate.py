"""guards.test_probe 不变式测试。

覆盖场景（正反例对照）：
- 正例: 新写的测试导入了仓库内模块，本会话没跑过探测命令 → block，信息点名未探测的模块
- 负例: 之前有一条跑成功的命令提到了该模块且形态是运行（import/python/pytest）→ 放行
- 负例: 之前的命令跑失败（退出码非 0）→ 不算探测，仍然 block
- 负例: 只导入仓库外的模块（pytest、标准库）→ 放行
- 负例: 写的不是测试文件 → 放行
- 负例: 行内豁免 `# probe-ok: <理由>` → 放行
- fail-open: args=None 异常形态 → 放行不抛
- 不误伤: 只是用 grep 看过该模块文件（不是运行形态）→ 仍然 block
"""

from __future__ import annotations

from pathlib import Path

import pytest

# red-ok: 与新模块 plugins/guards/test_probe.py 同批新增，改动前的代码里没有这个模块，测试在收集阶段就报错

from plugins.guards import test_probe
from plugins.guards.test_probe import on_post_tool_call, on_pre_tool_call

TEST_SRC = "from pkg.calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"


@pytest.fixture(autouse=True)
def _not_scratch(monkeypatch):
    # 测试的临时目录落在系统临时区，会被「一次性文件」规则豁免；真实项目目录不会。这里关掉豁免验判定本身。
    monkeypatch.setattr(test_probe, "_target_is_scratch", lambda path: False)


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname='pkg'\n")
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    return repo


def _write(repo: Path, sid: str, content: str = TEST_SRC) -> dict:
    return on_pre_tool_call(
        session_id=sid, tool_name="write_file",
        args={"path": str(repo / "tests" / "test_calc.py"), "content": content},
    )


def _ran(sid: str, command: str, exit_code: int = 0) -> None:
    import json
    on_post_tool_call(session_id=sid, tool_name="terminal", args={"command": command},
                      result=json.dumps({"output": "", "exit_code": exit_code, "error": None}))


def test_unprobed_repo_module_blocked(tmp_path: Path) -> None:
    r = _write(_repo(tmp_path), "s-unprobed")
    assert r.get("action") == "block"  # 期望: 没探测过仓库内模块即拦
    assert "pkg.calc" in r["message"]  # 期望: 信息点名模块


def test_successful_probe_allows(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _ran("s-probed", 'python -c "from pkg.calc import add; print(add(1, 2))"')
    assert _write(repo, "s-probed") == {}  # 期望: 跑成功且提到模块即放行


def test_failed_probe_does_not_count(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _ran("s-failed", "python -c 'from pkg.calc import add'", exit_code=1)
    assert _write(repo, "s-failed").get("action") == "block"  # 期望: 跑失败不算探测


def test_grep_is_not_a_probe(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _ran("s-grep", "grep -n def pkg/calc.py")
    assert _write(repo, "s-grep").get("action") == "block"  # 期望: 只看文件不算运行过


def test_external_imports_only_allowed(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    r = _write(repo, "s-ext", "import os\nimport pytest\n\n\ndef test_x():\n    assert os.sep\n")
    assert r == {}  # 期望: 仓库外模块不管


def test_non_test_file_allowed(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    r = on_pre_tool_call(session_id="s-nontest", tool_name="write_file",
                         args={"path": str(repo / "pkg" / "helper.py"), "content": TEST_SRC})
    assert r == {}  # 期望: 只管测试文件


def test_waiver_allows(tmp_path: Path) -> None:
    r = _write(_repo(tmp_path), "s-waive", "# probe-ok: 纯文本检查，无被测模块\n" + TEST_SRC)
    assert r == {}  # 期望: 行内豁免放行


def test_fail_open_on_bad_args() -> None:
    assert on_pre_tool_call(session_id="s-bad", tool_name="write_file", args=None) == {}  # 期望: 异常形态放行
    assert on_pre_tool_call(tool_name="write_file", args={"path": "x/test_a.py", "content": ""}) == {}  # 期望: 无会话标识不猜测


def test_patch_new_import_requires_probe(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "pkg" / "other.py").write_text("x = 1\n")
    _ran("s-patch", 'python -c "import pkg.calc"')
    ok = on_pre_tool_call(session_id="s-patch", tool_name="patch",
                          args={"path": str(repo / "tests" / "test_calc.py"),
                                "old_string": "a", "new_string": "from pkg.calc import add\n"})
    assert ok == {}  # 期望: 已探测过的模块放行
    r = on_pre_tool_call(session_id="s-patch", tool_name="patch",
                         args={"path": str(repo / "tests" / "test_calc.py"),
                               "old_string": "a", "new_string": "from pkg.other import x\n"})
    assert r.get("action") == "block"  # 期望: 新引入的模块仍要探测
