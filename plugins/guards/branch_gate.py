"""guards.branch_gate — 建分支/建工作树前查登记表（项目自愿启用）。

Motivation: 2026-12-04 实测 ontox 仓库远端 7 条分支、本地 8 条、6 个工作树共 13G，
其中 6 条分支从未合进任何别处；三条工作线分别从 main、feat 各自开分支，互不合流。
事故链：建了 feat 分支并留在云端检出里 → 部署机上的回流哨兵不查当前分支、
拿 feat 对 main 做 rebase → 第 1/489 步冲突失败，现场留在 .git/rebase-merge。
git 不提供「建分支」「建工作树」钩子，唯一的入口是命令执行前。

启用方式（项目自愿，未启用则本守卫零行为）:
  仓库根有 docs/BRANCH_REGISTRY.yaml，形如::

      integration_branch: feat/evidence-kernel
      branches:
        - name: feat/evidence-kernel
          purpose: 当前集成分支
        - name: aml-ml-scoring
          purpose: 反洗钱机器学习评分
          due: "2026-12-31"
          worktree: /Users/me/code/ontoX-aml-ml

Detection（仓库已启用时，任一命中即拦）:
  R1 新分支名不在 branches 里（存量与集成分支已在表内，故不受影响）
  R2 起点不是 integration_branch（git switch -c X Y / git branch X Y 的 Y）；
     未写起点时放行——起点取决于检出状态，纯文本判定不可知，不猜
  R3 git worktree add：该分支在表里的 worktree 与命令路径不是同一目录，
     或表里未登记 worktree
豁免: 命令内行内标记 ``# branch-ok: <理由>``。

不拦的形态（按设计）:
  git branch -d/-D/-m/-M/-a/-r/-v/-vv/--list/--show-current、git branch（无参）
  git log X..Y、git checkout X（切到已有分支）、提交信息或文档里出现「分支」
  命令里找不到仓库（临时目录里的 git init）
  bash -c "…" / ssh host "…" 引号内的整段：引号内是另一台机器或另一层 shell 的
  命令，仓库与登记表都不可知——不判、不拦。

Contract:
  Preconditions: plugin system fires pre_tool_call with tool_name/args；
    args 可含 workdir（终端工具的工作目录）。
  Postconditions: returns {} (allow) or {"action": "block", "message": str};
    never raises; 纯同步文本分析 + 一次小文件读取，不起子进程、不调网络。
"""

from __future__ import annotations

import logging
import os
import shlex
from typing import Any

from plugins.guards.terminal_semantics import _shell_segments

logger = logging.getLogger(__name__)

_WAIVER_MARK = "# branch-ok"
_REGISTRY_RELPATH = os.path.join("docs", "BRANCH_REGISTRY.yaml")
_MAX_REGISTRY_BYTES = 256 * 1024

# git branch 的动词型/查询型选项：出现在选项位时整条命令不是「建分支」
_BRANCH_NON_CREATE_FLAGS = frozenset(
    {"-d", "-D", "-m", "-M", "-a", "-r", "-v", "-vv", "-l", "--list", "--show-current",
     "--delete", "--force-delete", "--move", "--remotes", "--verbose", "--all",
     "--edit-description", "--set-upstream-to", "-u", "--unset-upstream",
     "--contains", "--no-contains", "--merged", "--no-merged", "--points-at",
     "--column", "--no-column", "--sort", "--format", "--track", "-t", "--create-reflog"}
)

_WRAPPER_HEADS = frozenset({"sudo", "env", "command", "nohup", "time", "nice", "then", "do", "else", "if", "{"})


def _tokens(segment: str) -> list[str]:
    """段 token 化（shlex 引号感知；不闭合退回空白切分）。

    Contract:
      Postconditions: 恒返回列表（可能为空表），不抛异常。
    """
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        logger.warning("guards.branch_gate: shlex split failed, falling back to whitespace split: %r",
                       segment[:120])
        return segment.split()


def _env_assignments_to_skip(tokens: list[str]) -> int:
    """段头 ``VAR=值`` 前缀的个数（``GIT_DIR=x git …`` 形态）。

    Contract:
      Preconditions: tokens 为已分词、已剥引号的段内 token 列表。
      Postconditions: 返回前缀个数 n，tokens[:n] 每个形如 ``<变量名>=…`` 且变量名合法
        （首字符为字母或下划线，其余为字母数字下划线）；tokens[n] 不是该形态；不抛异常。
    """
    count = 0
    for tok in tokens:
        if "=" in tok and not tok.startswith("-"):
            head = tok.split("=", 1)[0]
            if head and (head[0].isalpha() or head[0] == "_") \
                    and all(ch.isalnum() or ch == "_" for ch in head):
                count += 1
                continue
        break
    return count


def _find_repo_root(start: str | None) -> str | None:
    """从 start 向上找含 .git 的目录；找不到返回 None。

    Contract:
      Preconditions: start 为目录路径或 None。
      Postconditions: 返回仓库根绝对路径或 None；不抛异常。
    """
    if not start:
        return None
    try:
        cur = os.path.realpath(os.path.expanduser(start))
    except (OSError, ValueError):
        logger.warning("guards.branch_gate: cannot resolve %r as a path, no repo root", start)
        return None
    for _ in range(64):
        if os.path.exists(os.path.join(cur, ".git")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent
    return None


def _cd_target(tokens: list[str]) -> str | None:
    """段为 ``cd X`` 时返回 X，否则 None（``cd -`` / ``cd --opts`` 不算）。

    Contract:
      Preconditions: tokens 为已分词的段内 token 列表。
      Postconditions: 返回值是 tokens[1] 或 None；不抛异常。
    """
    if len(tokens) >= 2 and tokens[0] == "cd" and not tokens[1].startswith("-"):
        return tokens[1]
    return None


def _load_registry(repo_root: str) -> dict[str, Any] | None:
    """读仓库的分支登记表；未启用/读不了/格式不对 → None（零行为）。

    Contract:
      Preconditions: repo_root 为仓库根。
      Postconditions: 返回 {"integration": str, "branches": {name: {…}}} 或 None；
        任何异常吞掉并返回 None；文件超过 _MAX_REGISTRY_BYTES 字节视为未启用。
    """
    from hermes_yaml import safe_load  # 延迟导入：仅已启用的仓库才需要（与 plain_vocab 同一读法）

    path = os.path.join(repo_root, _REGISTRY_RELPATH)
    try:
        if not os.path.isfile(path) or os.path.getsize(path) > _MAX_REGISTRY_BYTES:
            return None
        with open(path, encoding="utf-8-sig") as fh:
            data = safe_load(fh) or {}
    except Exception:
        logger.warning("guards.branch_gate: registry unreadable at %s, treating as disabled", path, exc_info=True)
        return None
    if not isinstance(data, dict):
        return None
    integration = str(data.get("integration_branch") or data.get("integration") or "").strip()
    raw = data.get("branches")
    if not integration or not isinstance(raw, (list, dict)):
        return None
    # 登记表以「分支名 → 条目」的映射为准（键天然唯一）；列表写法（每项带 name）兼容读取。
    items: list[tuple[str, Any]] = []
    if isinstance(raw, dict):
        items = [(str(k).strip(), v) for k, v in raw.items() if isinstance(v, dict)]
    else:
        items = [(str(i.get("name")).strip(), i) for i in raw
                 if isinstance(i, dict) and i.get("name")]
    branches: dict[str, dict[str, Any]] = {}
    for bname, item in items:
        if bname:
            branches[bname] = item
    return {"integration": integration, "branches": branches}


def _normalize_dir(path: str, repo_root: str) -> str:
    """工作树路径归一（展开 ~、相对路径按仓库根解析、realpath）。失败返回原串。"""
    try:
        expanded = os.path.expanduser(path)
        if not os.path.isabs(expanded):
            expanded = os.path.join(repo_root, expanded)
        return os.path.realpath(expanded)
    except (OSError, ValueError):
        logger.warning("guards.branch_gate: cannot normalize %r, comparing as written", path)
        return path


def _same_dir(a: str, b: str, repo_root: str) -> bool:
    return _normalize_dir(a, repo_root) == _normalize_dir(b, repo_root)


def analyze(command: str, repo_root: str | None, registry: dict[str, Any] | None) -> list[str]:
    """对一条终端命令做三条规则判定，返回违规说明列表（空表=放行）。

    外层只负责: 切命令段 → 剥环境赋值前缀与包装命令 → 认出 git 子命令 → 分派。
    三类创建形态各由一个小函数解析参数:
      _parse_checkout_switch  git checkout -b / git switch -c
      _parse_branch_create    git branch <新名> [<起点>]
      _check_worktree         git worktree add
    Contract:
      Preconditions: registry 为 _load_registry 的返回值（None=未启用，直接放行）。
      Postconditions: 返回违规说明列表；纯文本分析，不起子进程、不抛异常。
    """
    if not registry or repo_root is None:
        return []
    violations: list[str] = []
    integration = registry["integration"]
    branches = registry["branches"]

    for seg in _shell_segments(command):
        toks = _git_tokens(seg)
        if not toks:
            continue
        sub = toks[1]
        if sub == "worktree" and len(toks) >= 3 and toks[2] == "add":
            violations.extend(_check_worktree(toks[3:], repo_root, integration, branches))
            continue
        parsed = _parse_checkout_switch(toks) if sub in ("checkout", "switch") \
            else _parse_branch_create(toks) if sub == "branch" else None
        if parsed is not None:
            violations.extend(_check_new_branch(parsed[0], parsed[1], integration, branches))
    return violations


def _git_tokens(segment: str) -> list[str]:
    """一段命令 → git 子命令起头的 token 列表（``git <子命令> …``）；不是 git 命令返回空表。

    剥掉段头的环境赋值前缀（``GIT_DIR=x git …``）与包装命令（``sudo``/``env``/``command``），
    并把 ``git -C <目录> <子命令>`` 的 ``-C <目录>`` 去掉。``cd`` 段不是 git 命令。

    Contract:
      Preconditions: segment 为不含 ``;``/``&&``/``|`` 的单段命令文本。
      Postconditions: 返回空表，或 toks[0] 归一后的命令名为 ``git``、toks[1] 为子命令；不抛异常。
    """
    toks = _tokens(segment)
    toks = toks[_env_assignments_to_skip(toks):]
    while toks and toks[0] in _WRAPPER_HEADS:
        toks = toks[1:]
    if not toks or toks[0].rsplit("/", 1)[-1] == "cd":
        return []
    if toks[0].rsplit("/", 1)[-1] != "git" or len(toks) < 2:
        return []
    if toks[1] == "-C" and len(toks) >= 4:
        toks = ["git", *toks[3:]]
    return toks


def _parse_checkout_switch(toks: list[str]) -> tuple[str, str | None] | None:
    """``git checkout -b <名> [<起点>]`` / ``git switch -c <名> [<起点>]`` → (名, 起点)。

    没有创建标志（纯切换）、或没有分支名时返回 None（不是创建形态，不判）。

    Contract:
      Preconditions: toks[0] 为 ``git``，toks[1] 为 ``checkout`` 或 ``switch``。
      Postconditions: 返回 (分支名, 起点或 None) 或 None；不抛异常。
    """
    flag = "-b" if toks[1] == "checkout" else "-c"
    name: str | None = None
    start: str | None = None
    after = False
    idx = 2
    while idx < len(toks):
        tok = toks[idx]
        if not after and tok == flag:
            after = True
            idx += 1
            continue
        if not after and tok.startswith("-") and tok != "--":
            if tok.startswith("--") and "=" in tok:
                idx += 1
                continue
            idx += 2 if (tok in {"-b", "-B", "-c", "-C", "--track", "-t"} and idx + 1 < len(toks)) else 1
            continue
        if not after and tok == "--":
            break
        if after and name is None:
            name = tok
        elif after and start is None and tok != "--":
            start = tok
        idx += 1
    return (name, start) if name else None


def _parse_branch_create(toks: list[str]) -> tuple[str, str | None] | None:
    """``git branch <新名> [<起点>]`` → (名, 起点)；删除/改名/设上游等非创建形态返回 None。

    Contract:
      Preconditions: toks[0] 为 ``git``，toks[1] 为 ``branch``。
      Postconditions: 创建形态返回 (分支名, 起点或 None)，否则 None；``--`` 之后的参数
        按其在 toks 里的真实下标取，不靠查找同值 token；不抛异常。
    """
    positional: list[str] = []
    for idx, tok in enumerate(toks[2:], start=2):
        if tok == "--":
            positional.extend(toks[idx + 1:])
            break
        if tok.startswith("-"):
            base = tok.split("=", 1)[0]
            if tok in _BRANCH_NON_CREATE_FLAGS or base in _BRANCH_NON_CREATE_FLAGS:
                return None
            continue
        positional.append(tok)
    if len(positional) == 1:
        return (positional[0], None)
    if len(positional) >= 2:
        return (positional[0], positional[1])
    return None


def _check_new_branch(name: str, start: str | None, integration: str,
                      branches: dict[str, dict[str, Any]]) -> list[str]:
    """R1 未登记；R2 起点不是集成分支。两条独立判：登记过的分支也要查起点。

    Contract:
      Preconditions: name 为新分支名；start 为显式起点或 None；integration 非空。
      Postconditions: 返回的每条说明对应一条被违反的规矩（R1 在前、R2 在后），
        全部合规时返回空表；不抛异常。
    """
    out: list[str] = []
    if name not in branches and name not in ("main", "master"):
        out.append(f"分支 `{name}` 不在登记表 docs/BRANCH_REGISTRY.yaml 里")
    if start and start != integration and start != f"origin/{integration}":
        out.append(f"分支 `{name}` 的起点是 `{start}`，当前集成分支是 `{integration}`")
    return out


def _check_worktree(toks: list[str], repo_root: str, integration: str,
                    branches: dict[str, dict[str, Any]]) -> list[str]:
    """R3 一个分支最多一个工作树，且与登记一致；起点须为集成分支（R2 同口径）。

    按 git worktree add 的真实参数规则解析 ``add [选项] <路径> [<提交点>]``：
    ``-b/-B <分支>`` 显式给分支名；否则分支名取路径之后的位置参数（提交点），
    此时该分支是已存在的分支，起点就是它自己，不另判 R2。
    Contract:
      Preconditions: toks 为 ``add`` 之后的 token 列表；integration 为当前集成分支名。
      Postconditions: 返回违规说明列表；不抛异常。
    """
    path: str | None = None
    name: str | None = None
    commit_ish: str | None = None
    explicit = False
    idx = 0
    while idx < len(toks):
        tok = toks[idx]
        if tok == "--":
            for tail in toks[idx + 1:]:
                if path is None:
                    path = tail
                elif commit_ish is None:
                    commit_ish = tail
            break
        if tok.startswith("-"):
            if tok in ("-b", "-B") and idx + 1 < len(toks):
                name, explicit = toks[idx + 1], True
                idx += 2
                continue
            # git 2.50 文档: add 的选项里带 <值> 的只有 -b/-B <new-branch> 与 --reason <string>;
            # 其余全是无值标志(--no-reason 是关闭理由, 不带值), 不占下一个位置参数。
            if tok == "--reason" and idx + 1 < len(toks):
                idx += 2
                continue
            idx += 1
            continue
        if path is None:
            path = tok
        elif commit_ish is None:
            commit_ish = tok
        idx += 1
    if not path:
        return []
    branch = name if explicit else commit_ish
    if not branch:
        return [f"工作树 `{path}` 未指明分支（git worktree add 需带分支名或 -b），无法核对登记表"]
    if branch in ("main", "master", "HEAD", "-") or branch.startswith("origin/"):
        return []
    if branch not in branches:
        return [f"工作树 `{path}` 要挂的分支 `{branch}` 不在登记表 docs/BRANCH_REGISTRY.yaml 里"]
    registered = branches[branch].get("worktree")
    if not registered:
        return [f"分支 `{branch}` 在登记表里没有登记 worktree 路径，不能为它建工作树 `{path}`"]
    if not _same_dir(str(registered), path, repo_root):
        return [f"分支 `{branch}` 已登记工作树 `{registered}`，不能另建 `{path}`（一个分支最多一个工作树）"]
    if explicit and commit_ish and commit_ish not in (integration, f"origin/{integration}"):
        return [f"分支 `{branch}` 的起点是 `{commit_ish}`，当前集成分支是 `{integration}`"]
    return []


def _repo_root_for(args: dict[str, Any], command: str) -> str | None:
    """定位仓库根，顺序与终端真正执行的目录一致（agent/tool_executor.py 取 cwd 的顺序）：
    工具入参 workdir → 本轮会话当前目录 → 命令里第一个 cd 目标。

    漏掉会话当前目录 = 漏拦: 模型常先 ``cd`` 一次、下一条直接写 ``git switch -c``，
    该命令既无 workdir 也无 cd，只看前两者会让门禁对它零行为。

    Contract:
      Preconditions: args 为工具入参（可为空）。
      Postconditions: 返回仓库根或 None；不抛异常。
    """
    for raw in (str(args.get("workdir") or ""), _session_terminal_cwd()):
        if raw:
            root = _find_repo_root(raw)
            if root:
                return root
    for seg in _shell_segments(command):
        toks = _tokens(seg)
        target = _cd_target(toks)
        if target is not None:
            if not os.path.isabs(os.path.expanduser(target)):
                home = os.path.expanduser("~")
                root = _find_repo_root(home)
                target = os.path.join(root or home, target)
            return _find_repo_root(target)
    return None


def _session_terminal_cwd() -> str:
    """终端本轮真正使用的目录（可能为空）。取法与终端工具同源（agent/runtime_cwd.py）。"""
    try:
        from agent.runtime_cwd import scope_terminal_cwd
        return str(scope_terminal_cwd() or "")
    except Exception:  # 拒绝作用域抛异常或模块不可用: 当作未知, 不猜
        logger.warning("guards.branch_gate: session terminal cwd unavailable", exc_info=True)
        return ""


def on_pre_tool_call(**kwargs) -> dict[str, Any]:
    """pre_tool_call hook: 建分支/建工作树前查登记表（豁免: # branch-ok）。

    Contract:
      Preconditions: kwargs contains tool_name (str) and args (dict or None).
      Postconditions: returns {} or {"action": "block", "message": str};
        never raises (fail-open on probe errors)。
    """
    try:
        tool_name = kwargs.get("tool_name", "") or ""
        if tool_name != "terminal":
            return {}
        args = kwargs.get("args", {}) or {}
        command = str(args.get("command", "") or "")
        if _WAIVER_MARK in command:
            return {}
        lowered = command.lower()
        if "checkout" not in lowered and "switch" not in lowered \
                and "branch" not in lowered and "worktree" not in lowered:
            return {}
        repo_root = _repo_root_for(args, command)
        if repo_root is None:
            return {}
        registry = _load_registry(repo_root)
        if not registry:
            return {}  # 登记表未启用/读不出: 零行为
        violations = analyze(command, repo_root, registry)
        if not violations:
            return {}
        logger.warning("guards.branch_gate: blocked at %s: %s", repo_root, violations)
        msg = (
            "[BRANCH-GATE BLOCK] 建分支/建工作树前必须先登记。\n"
            "违规:\n" + "\n".join(f"  - {v}" for v in violations) + "\n"
            f"正解: 在登记表的 branches 下加一个以分支名为键的条目（可带 label 说明用途、"
            f"worktree 登记专属工作树路径），起点写集成分支 `{registry['integration']}`，再执行。\n"
            f"登记表: {os.path.join(repo_root, _REGISTRY_RELPATH)}\n"
            "确属有意绕过（如一次性探针分支、用完即删），命令内加 `# branch-ok: <理由>` 豁免。"
        )
        return {"action": "block", "message": msg}
    except Exception:  # fail-open: 守卫自身异常不拦业务调用
        logger.warning("guards.branch_gate: probe error, fail-open", exc_info=True)
        return {}


def register(ctx: Any) -> None:
    """注册进 guards 套件（与 watch_pattern 同层）。

    Contract:
      Preconditions: ctx 提供 register_hook。
      Postconditions: pre_tool_call 钩子注册一次。
    """
    ctx.register_hook("pre_tool_call", on_pre_tool_call)
    logger.info("guards.branch_gate registered")
