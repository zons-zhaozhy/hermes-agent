"""guards.branch_gate 判据契约测试。

正反例对照（门禁的两个错向代价不对称：漏拦=分叉继续长，误拦=挡正常工作）：
- R1 正例: 未登记的分支名（checkout -b / switch -c / branch X / branch X Y）→ 违规
- R1 负例: 登记表内的分支、集成分支、main → 放行
- R2 正例: 起点不是集成分支（switch -c X main、branch X origin/main）→ 违规
- R2 负例: 起点是集成分支或其远端名、未写起点 → 放行
- R3 正例: 分支未登记 worktree、另建第二个工作树、未指明分支 → 违规
- R3 负例: 与登记路径一致（~ 展开、相对路径、尾斜杠）→ 放行
- 字面量在场≠可执行: commit -m 里的「建分支」、git log X..Y、git branch -d/-m/-v/
  --show-current、ssh host "…" 引号内整段、bash -c "…" → 放行
- 未启用: 仓库无登记表 → 零行为
- 豁免: `# branch-ok: <理由>` → 放行
- fail-open: args=None → 放行不抛
- 入口: 非 terminal 工具 → 放行
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from plugins.guards import branch_gate
from plugins.guards.branch_gate import analyze, on_pre_tool_call

REGISTRY = {
    "integration": "feat/evidence-kernel",
    "branches": {
        "feat/evidence-kernel": {"name": "feat/evidence-kernel", "purpose": "当前集成分支"},
        "aml-ml-scoring": {
            "name": "aml-ml-scoring",
            "purpose": "反洗钱机器学习评分",
            "worktree": "/repo/wt/aml-ml",
        },
    },
}
ROOT = "/repo"


def _v(cmd: str, registry=REGISTRY) -> list[str]:
    return analyze(cmd, ROOT, registry)


# ── R1 未登记 ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cmd", [
    "git checkout -b feat/new-thing",
    "git switch -c feat/new-thing",
    "git branch feat/new-thing",
    "git branch feat/new-thing feat/evidence-kernel",
    "cd /repo && git checkout -b feat/new-thing",
    "git fetch && git checkout -b feat/new-thing && git push -u origin feat/new-thing",
    "git checkout --quiet -b feat/new-thing",
    "git checkout -b feat/new-thing --no-track",
    "GIT_DIR=/repo/.git git checkout -b feat/new-thing",
    "/usr/bin/git checkout -b feat/new-thing",
    "sudo git checkout -b feat/new-thing",
    "git -C /repo checkout -b feat/new-thing",
    "git switch --quiet -c feat/new-thing",
])
def test_unregistered_branch_is_flagged(cmd: str) -> None:
    assert any("不在登记表" in v for v in _v(cmd)), cmd  # 期望: 未登记分支名命中


# ── R1 负例: 已登记 / 集成分支 / main ────────────────────────────────────────
@pytest.mark.parametrize("cmd", [
    "git checkout -b aml-ml-scoring",
    "git checkout -b feat/evidence-kernel",
    "git switch -c main",
    "git branch aml-ml-scoring feat/evidence-kernel",
])
def test_registered_branch_allowed(cmd: str) -> None:
    assert _v(cmd) == [], cmd  # 期望: 登记表内的分支名放行


# ── R2 起点不是集成分支 ──────────────────────────────────────────────────────
@pytest.mark.parametrize(("cmd", "fragment"), [
    ("git switch -c feat/new-thing main", "起点是 `main`"),
    ("git branch feat/new-thing origin/main", "起点是 `origin/main`"),
    ("git checkout -b aml-ml-scoring main", "起点是 `main`"),
    ("git worktree add /repo/wt/aml-ml -b aml-ml-scoring main", "起点是 `main`"),
])
def test_wrong_startpoint_is_flagged(cmd: str, fragment: str) -> None:
    assert any(fragment in v for v in _v(cmd)), cmd  # 期望: 起点非集成分支命中


@pytest.mark.parametrize("cmd", [
    "git checkout -b aml-ml-scoring feat/evidence-kernel",
    "git branch aml-ml-scoring origin/feat/evidence-kernel",
    "git checkout -b feat/new-thing feat/evidence-kernel",  # 仅 R1 命中, 不报 R2
    "git worktree add /repo/wt/aml-ml -b aml-ml-scoring feat/evidence-kernel",
    "git worktree add /repo/wt/aml-ml aml-ml-scoring",  # 无 -b: 分支已存在, 起点即自身, 不判 R2
])
def test_integration_startpoint_not_flagged_as_r2(cmd: str) -> None:
    assert not any("起点是" in v for v in _v(cmd)), cmd  # 期望: 集成分支起点不报 R2


# ── R3 工作树 ────────────────────────────────────────────────────────────────
def test_worktree_second_copy_flagged() -> None:
    v = _v("git worktree add /repo/wt/other aml-ml-scoring")
    assert any("最多一个工作树" in x for x in v)  # 期望: 另建第二个工作树命中


def test_worktree_unregistered_branch_flagged() -> None:
    v = _v("git worktree add /repo/wt/x feat/new-thing")
    assert any("不在登记表" in x for x in v)  # 期望: 挂未登记分支命中


def test_worktree_branch_without_registered_path_flagged() -> None:
    v = _v("git worktree add /repo/wt/x -b feat/evidence-kernel")
    assert any("没有登记 worktree" in x for x in v)  # 期望: 分支在表内但无 worktree 字段命中


def test_worktree_without_branch_flagged() -> None:
    v = _v("git worktree add --detach /repo/wt/x")
    assert any("未指明分支" in x for x in v)  # 期望: 无法核对登记表时明示而非静默放行


@pytest.mark.parametrize("path", [
    "/repo/wt/aml-ml",
    "/repo/wt/aml-ml/",
    "/repo/./wt/aml-ml",
    "wt/aml-ml",
    "/repo/wt/../wt/aml-ml",
])
def test_worktree_matching_registered_path_allowed(path: str) -> None:
    assert _v(f"git worktree add {path} aml-ml-scoring") == [], path  # 期望: 同一目录各种写法放行


def test_worktree_new_branch_with_b_flag_checked_against_registry() -> None:
    v = _v("git worktree add /repo/wt/y -b feat/another feat/evidence-kernel")
    assert any("`feat/another` 不在登记表" in x for x in v)  # 期望: -b 的分支名进 R1


# git 2.50 ``git worktree add --help``: 带值的选项只有 -b/-B <new-branch> 与 --reason <string>
@pytest.mark.parametrize("tail", [
    "--detach",
    "--no-checkout",
    "--lock",
    "--lock --reason '正在迁移'",
    "--reason 演示用",
    "--no-reason",
    "-q",
    "--no-track",
    "--guess-remote",
    "--relative-paths",
    "-f",
    "--orphan",
])
def test_worktree_options_do_not_consume_path_or_branch(tail: str) -> None:
    assert _v(f"git worktree add {tail} /repo/wt/aml-ml aml-ml-scoring") == [], tail  # 期望: 选项后的路径与分支不被吃掉
    bad = _v(f"git worktree add {tail} /repo/wt/other aml-ml-scoring")
    assert any("最多一个工作树" in x for x in bad), tail  # 期望: 路径解析正确, 第二个工作树仍被识别


# ── 从真文件读登记表（表与守卫的格式契约）──────────────────────────────────
# 实测教训: 假登记表直接传字典, 全绿; 真表写的是「分支名→条目」映射而守卫只认列表,
# 真仓库上零行为。下列用例一律先写文件再从文件读, 走的正是线上那条路。
_MAP_FORM = """
integration: feat/evidence-kernel
branches:
  feat/evidence-kernel:
    label: 内核层重构
    worktree: /repo
  aml-ml-scoring:
    label: 评分
    worktree: /repo/wt/aml-ml
"""
_LIST_FORM = """
integration_branch: feat/evidence-kernel
branches:
  - name: feat/evidence-kernel
    worktree: /repo
  - name: aml-ml-scoring
    worktree: /repo/wt/aml-ml
"""


def _read(text: str, tmp_dir: Path) -> dict[str, Any] | None:
    (tmp_dir / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_dir / "docs" / "BRANCH_REGISTRY.yaml").write_text(text, encoding="utf-8")
    return branch_gate._load_registry(str(tmp_dir))


@pytest.mark.parametrize("text", [_MAP_FORM, _LIST_FORM], ids=["map-form", "list-form"])
def test_registry_read_from_real_file(text: str, tmp_dir: Path) -> None:
    reg = _read(text, tmp_dir)
    assert reg is not None and reg["integration"] == "feat/evidence-kernel"  # 期望: 两种写法都能启用
    assert set(reg["branches"]) == {"feat/evidence-kernel", "aml-ml-scoring"}
    v = branch_gate.analyze("git switch -c feat/typo-branch feat/evidence-kernel", str(tmp_dir), reg)
    assert any("不在登记表" in x for x in v)  # 期望: 读到表后未登记分支被拦


@pytest.mark.parametrize(("text", "why"), [
    ("integration: feat/x\n", "无 branches"),
    ("branches: {a: {}}\n", "无 integration"),
    ("- just\n- a list\n", "顶层不是映射"),
    ("integration: feat/x\nbranches: 42\n", "branches 既非映射也非列表"),
])
def test_registry_malformed_is_disabled(text: str, why: str, tmp_dir: Path) -> None:
    assert _read(text, tmp_dir) is None, why  # 期望: 坏表=未启用, 不抛异常


def test_registry_missing_is_disabled(tmp_dir: Path) -> None:
    assert branch_gate._load_registry(str(tmp_dir)) is None  # 期望: 没表=零行为
    assert branch_gate.analyze("git switch -c anything", str(tmp_dir), None) == []


# ── 段头环境赋值前缀: 变量名按 git/shell 规则判(首字符字母或下划线) ─────────────
@pytest.mark.parametrize("prefix", ["GIT_DIR=x", "_PRIVATE=1 git", "LC_ALL=C git", "A1_B2=v git"])
def test_env_assignment_prefix_is_skipped(prefix: str) -> None:
    cmd = f"{prefix} switch -c feat/whatever feat/evidence-kernel" if prefix.endswith(" git") \
        else f"{prefix} git switch -c feat/whatever feat/evidence-kernel"
    assert any("不在登记表" in x for x in _v(cmd)), prefix  # 期望: 跳过前缀后仍认出 git 建分支


@pytest.mark.parametrize("prefix", ["1BAD=x git", "A-B=x git", "-FLAG=x git"])
def test_non_env_assignment_prefix_is_not_skipped(prefix: str) -> None:
    # 非法变量名不是环境赋值前缀: 命令头不是 git, 不该被当成建分支
    assert _v(f"{prefix} switch -c feat/whatever feat/evidence-kernel") == [], prefix  # 期望: 不误判为 git 命令


# ── git branch 参数解析 ────────────────────────────────────────────────────
def test_branch_double_dash_args_taken_by_real_index() -> None:
    # 曾用 toks.index("--") 找 "--" 的位置: 遍历的是 toks[2:], 查的是全长 toks, 且同值 token 会取到第一个
    # 构造: 子命令名之后、"--" 之前还有一个与 "--" 无关的位置参数, 确认 "--" 后的参数按真实下标取
    v = _v("git branch feat/whatever --force -- feat/evidence-kernel")
    assert any("`feat/whatever` 不在登记表" in x for x in v)  # 期望: 首个位置参数=新分支名, 被判 R1
    assert not any("起点是 `--`" in x for x in v)  # 期望: 不会把 "--" 当起点


@pytest.mark.parametrize("cmd", [
    "git branch -u origin/feat/evidence-kernel",           # 给当前分支设上游
    "git branch -u origin/feat/evidence-kernel feat/whatever",  # 给既有分支设上游(带值选项+分支名)
    "git branch --set-upstream-to=origin/main feat/whatever",
    "git branch --track feat/whatever",
    "git branch -vv",
    "git branch --show-current",
])
def test_branch_non_create_forms_with_values_are_not_misjudged(cmd: str) -> None:
    assert _v(cmd) == [], cmd  # 期望: 非创建形态一律不判, 带值选项后的名字不被当成新建分支


# ── 钩子入口: 仓库根的取法必须与终端真正执行的目录一致 ─────────────────────
def _hook(repo: Path | None, command: str, *, workdir: str | None = None) -> dict[str, Any]:
    _MAP = _MAP_FORM.replace("/repo/wt/aml-ml", str(repo / "wt" / "aml-ml") if repo else "/repo/wt/aml-ml")
    _MAP = _MAP.replace("    worktree: /repo\n", f"    worktree: {repo}\n" if repo else "    worktree: /repo\n")
    if repo is not None:
        (repo / "docs").mkdir(parents=True, exist_ok=True)
        (repo / "docs" / "BRANCH_REGISTRY.yaml").write_text(_MAP, encoding="utf-8")
    args: dict[str, Any] = {"command": command}
    if workdir is not None:
        args["workdir"] = workdir
    return on_pre_tool_call(tool_name="terminal", args=args)


def test_hook_blocks_via_workdir(tmp_dir: Path) -> None:
    (tmp_dir / ".git").mkdir()
    r = _hook(tmp_dir, "git switch -c feat/whatever feat/evidence-kernel", workdir=str(tmp_dir))
    assert r.get("action") == "block"  # 期望: 入参 workdir 指向已启用仓库 → 拦


def test_hook_blocks_via_cd_in_command(tmp_dir: Path) -> None:
    (tmp_dir / ".git").mkdir()
    r = _hook(tmp_dir, f"cd {tmp_dir} && git switch -c feat/whatever feat/evidence-kernel")
    assert r.get("action") == "block"  # 期望: 命令内 cd 进已启用仓库 → 拦


def test_hook_blocks_via_session_terminal_cwd(tmp_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 实测漏拦: 模型先 cd 一次, 下一条直接写 git switch -c —— 无 workdir 无 cd, 曾被放行
    (tmp_dir / ".git").mkdir()
    import agent.runtime_cwd as rc
    monkeypatch.setattr(rc, "scope_terminal_cwd", lambda: str(tmp_dir))
    r = _hook(tmp_dir, "git switch -c feat/whatever feat/evidence-kernel")
    assert r.get("action") == "block", r  # 期望: 会话当前目录在已启用仓库 → 拦


def test_hook_workdir_wins_over_session_cwd(tmp_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 入参显式 workdir 优先于会话当前目录(与 tool_executor 取 cwd 的顺序一致)
    (tmp_dir / ".git").mkdir()
    import agent.runtime_cwd as rc
    monkeypatch.setattr(rc, "scope_terminal_cwd", lambda: "/nonexistent-session-cwd")
    r = _hook(tmp_dir, "git switch -c feat/whatever feat/evidence-kernel", workdir=str(tmp_dir))
    assert r.get("action") == "block"  # 期望: 以入参 workdir 为准 → 拦


def test_hook_block_message_matches_real_registry_format(tmp_dir: Path) -> None:
    # 拦截消息是用户看到的唯一说明: 教的格式必须与登记表真实格式一致
    (tmp_dir / ".git").mkdir()
    msg = _hook(tmp_dir, "git switch -c feat/whatever feat/evidence-kernel", workdir=str(tmp_dir))["message"]
    assert "以分支名为键的条目" in msg and "`feat/evidence-kernel`" in msg  # 期望: 教映射写法并点名集成分支
    assert "integration_branch" not in msg and "purpose" not in msg  # 期望: 不再教不存在的键


def test_hook_exemption_mark_is_honoured(tmp_dir: Path) -> None:
    (tmp_dir / ".git").mkdir()
    r = _hook(tmp_dir, "git switch -c feat/probe feat/evidence-kernel  # branch-ok: 一次性探针, 用完即删",
              workdir=str(tmp_dir))
    assert r == {}  # 期望: 豁免标记在钩子入口生效


def test_hook_without_registry_is_silent(tmp_dir: Path) -> None:
    (tmp_dir / ".git").mkdir()
    r = _hook(None, "git switch -c feat/whatever feat/evidence-kernel", workdir=str(tmp_dir))
    assert r == {}  # 期望: 未启用仓库零行为


# ── 字面量在场 ≠ 可执行位置 ──────────────────────────────────────────────────
@pytest.mark.parametrize("cmd", [
    "git commit -m 'feat: 新建分支 feat/new-thing 的改动'",
    "git commit -m \"git checkout -b feat/new-thing\"",
    "git log main..feat/new-thing --oneline",
    "git branch -d feat/new-thing",
    "git branch -D feat/new-thing",
    "git branch -m old feat/new-thing",
    "git branch -M feat/new-thing",
    "git branch -a",
    "git branch -r",
    "git branch -v",
    "git branch --show-current",
    "git branch --list 'feat/*'",
    "git branch --set-upstream-to=origin/main feat/new-thing",
    "git branch --contains abc123",
    "git branch",
    "git checkout feat/new-thing",
    "git checkout -",
    "git worktree list",
    "git worktree remove /repo/wt/x",
    "git worktree add --help",
    "echo git checkout -b feat/new-thing",
    "grep -rn 'git checkout -b' docs/",
    "ssh ubuntu@1.2.3.4 \"cd /opt/ontox && git checkout -b feat/new-thing\"",
    "bash -c 'git checkout -b feat/new-thing'",
    "git checkout -m feat/new-thing",
])
def test_non_creating_forms_allowed(cmd: str) -> None:
    assert _v(cmd) == [], cmd  # 期望: 提交信息/文档/查询型选项/引号内整段一律放行


# ── 未启用 / 豁免 / fail-open / 入口 ─────────────────────────────────────────
def test_registry_absent_means_zero_behavior() -> None:
    assert analyze("git checkout -b feat/new-thing", ROOT, None) == []  # 期望: 未启用零行为


def test_waiver_allows(tmp_path) -> None:
    r = on_pre_tool_call(
        tool_name="terminal",
        args={"command": "git checkout -b probe/x # branch-ok: 一次性探针, 用完即删",
              "workdir": str(tmp_path)},
    )
    assert r == {}  # 期望: 行内豁免放行


def test_hook_blocked_when_repo_has_registry(tmp_path, monkeypatch) -> None:
    (tmp_path / ".git").mkdir()
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "BRANCH_REGISTRY.yaml").write_text(
        "integration_branch: feat/evidence-kernel\n"
        "branches:\n  - name: feat/evidence-kernel\n    purpose: 当前集成分支\n",
        encoding="utf-8",
    )
    r = on_pre_tool_call(tool_name="terminal",
                         args={"command": "git checkout -b feat/new-thing", "workdir": str(tmp_path)})
    assert r.get("action") == "block" and "BRANCH-GATE" in r["message"]  # 期望: 已启用仓库真拦
    r2 = on_pre_tool_call(tool_name="terminal",
                          args={"command": "git checkout -b feat/evidence-kernel", "workdir": str(tmp_path)})
    assert r2 == {}  # 期望: 登记表内的分支放行


def test_hook_no_repo_zero_behavior(tmp_path) -> None:
    r = on_pre_tool_call(tool_name="terminal",
                         args={"command": "git checkout -b feat/new-thing", "workdir": str(tmp_path)})
    assert r == {}  # 期望: 找不到仓库（临时目录）零行为


def test_repo_root_from_cd_in_command(tmp_path, monkeypatch) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "BRANCH_REGISTRY.yaml").write_text(
        "integration_branch: main\nbranches:\n  - name: main\n    purpose: 集成\n", encoding="utf-8")
    monkeypatch.setattr(branch_gate, "_find_repo_root", lambda start: str(tmp_path) if start else None)
    root = branch_gate._repo_root_for({}, f"cd {tmp_path} && git checkout -b x")
    assert root == str(tmp_path)  # 期望: 无 workdir 时从命令里的 cd 目标定位仓库


def test_non_terminal_tool_allowed() -> None:
    assert on_pre_tool_call(tool_name="write_file", args={"path": "a", "command": "git checkout -b x"}) == {}


def test_fail_open_on_bad_args() -> None:
    assert on_pre_tool_call(tool_name="terminal", args=None) == {}  # 期望: 异常形态 fail-open


def test_registry_missing_integration_is_disabled(tmp_path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "BRANCH_REGISTRY.yaml").write_text(
        "branches:\n  - name: x\n    purpose: y\n", encoding="utf-8")
    assert branch_gate._load_registry(str(tmp_path)) is None  # 期望: 缺 integration_branch → 未启用


def test_registry_oversize_is_disabled(tmp_path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "BRANCH_REGISTRY.yaml").write_text("#" + "x" * (256 * 1024 + 1), encoding="utf-8")
    assert branch_gate._load_registry(str(tmp_path)) is None  # 期望: 超过大小上限 → 未启用


def test_registered_worktree_tilde_expansion(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    reg = {"integration": "main",
           "branches": {"x": {"name": "x", "worktree": "~/wt/x"}}}
    v = analyze(f"git worktree add {home}/wt/x x", str(tmp_path), reg)
    assert v == []  # 期望: 登记表里的 ~ 与命令里的绝对路径视为同一目录


def test_relative_worktree_resolved_from_repo_root() -> None:
    reg = {"integration": "main", "branches": {"x": {"name": "x", "worktree": "wt/x"}}}
    assert analyze("git worktree add wt/x x", "/repo", reg) == []  # 期望: 双方相对路径都按仓库根解析
    assert analyze("git worktree add /repo/wt/x x", "/repo", reg) == []  # 期望: 相对与绝对同一目录
