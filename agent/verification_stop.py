"""Turn-end verification guard for coding edits. Policy-only: it never runs
checks itself, it turns the passive verification ledger into a bounded follow-up
when the model tries to finish right after editing code without fresh evidence."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

from agent.compression_marker import elide
from agent.verification_evidence import is_non_code_path, is_verifier_artifact_path, last_unattributed_run


_MAX_CHANGED_PATHS_IN_NUDGE = 8
_MAX_STATUS_SUMMARY_CHARS = 1200

_MAX_UNATTRIBUTED_COMMAND_CHARS = 200
# Backwards-compat alias: stop-side filter now lives in verification_evidence
# (single implementation — the edit-entry filter imports the same predicate).
_is_non_code_path = is_non_code_path

_UNATTRIBUTED_RUN_WARNING = (
    " 你刚才那次检查（`{command}`）没有算数：shell 拿不到这条检查自己的退出状态"
    "（它排在管道里却不是最后一段，或者后面还接着别的命令）。把检查单独跑："
    "一次终端调用里只有这一条，不接管道，后面不要再接 `; echo …`。"
    "输出不用过滤，过长的输出终端会自己截断并把全文存到文件。"
)

_FALSY_TOKENS = {"0", "false", "no", "off"}
_TRUTHY_TOKENS = {"1", "true", "yes", "on"}

# File types each language-specific verify command can run tests for. A command not listed
# here (``scripts/run_tests.sh``, ``npm run test``, ``make test``) is language-neutral.
_PYTHON_TOKENS = frozenset({"pytest", "tox", "nox"})
_JVM_TOOLS = frozenset({"mvn", "gradle", "gradlew"})
_JVM_SUFFIXES = frozenset({".java", ".kt", ".kts", ".groovy", ".scala"})
_JVM_MANIFESTS = frozenset({"pom.xml", "build.gradle", "build.gradle.kts", "settings.gradle"})


def _command_covers_path(command: str, path: str) -> bool:
    """Whether verify command ``command`` can run tests for a file of ``path``'s kind.

    The registered commands come from the manifests at the workspace root (``pom.xml`` ->
    ``mvn test``), so a workspace holding several languages registers commands that cannot
    reach files of the other languages. Python suites cover ``.py``; Maven and Gradle cover
    JVM sources and their own manifests; everything else is treated as covering any file.

    Contract:
      Preconditions: ``command`` is a registered verify command; ``path`` is a changed file path.
      Postconditions: ``True`` when running ``command`` can test ``path``'s kind of file, else
      ``False``; a command with no tokens covers nothing.
    """
    tokens = str(command).split()
    if not tokens:
        return False
    tool = tokens[0].rsplit("/", 1)[-1].lower()
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1].lower()
    if name in _JVM_MANIFESTS:
        return tool in _JVM_TOOLS
    suffix = name[name.rfind(".") :].lower() if "." in name else ""
    if "pytest" in tokens or tool in _PYTHON_TOKENS:
        return suffix == ".py"
    if tool in _JVM_TOOLS:
        return suffix in _JVM_SUFFIXES
    return True


def _split_by_coverage(verify_commands: list[str], paths: list[str]) -> tuple[list[str], list[str]]:
    """``(commands covering some changed path, changed paths no command covers)``.

    Contract:
      Preconditions: ``verify_commands`` are the workspace's registered commands; ``paths``
      are the changed code files. Every path appears in the second result exactly when no
      command covers it, and every command appears in the first exactly when it covers one.
      Postconditions: two lists with no duplicates, each keeping its input order.
    """
    covering = [cmd for cmd in verify_commands if any(_command_covers_path(cmd, p) for p in paths)]
    uncovered = [p for p in paths if not any(_command_covers_path(cmd, p) for cmd in verify_commands)]
    assert len(covering) <= len(verify_commands) and len(uncovered) <= len(paths)
    return covering, uncovered


def _session_is_messaging_surface() -> bool:
    """Whether this turn is delivered over a human messaging channel. An
    unreachable gateway package means no messaging channel (verify-on-stop stays on)."""
    try:
        from gateway.session_context import session_is_messaging_surface

        return session_is_messaging_surface()
    except Exception:
        return False


def verify_on_stop_enabled(config: dict[str, Any] | None = None) -> bool:
    """Return whether edit -> verify-before-finish behavior is enabled.

    Precedence: ``HERMES_VERIFY_ON_STOP`` env var, then ``agent.verify_on_stop``
    config; default OFF (opt-in). A bool forces the behavior; ``"auto"`` is the
    legacy surface-aware mode: ON for interactive coding surfaces and
    programmatic callers, OFF for messaging surfaces where the verification
    narrative is chat noise. Missing/unrecognized values fall back to OFF.
    """
    env = os.environ.get("HERMES_VERIFY_ON_STOP")
    if env is not None:
        return env.strip().lower() not in _FALSY_TOKENS
    if config is None:
        try:
            from hermes_cli.config import load_config_readonly

            config = load_config_readonly()
        except Exception:
            config = {}
    agent_cfg = (config or {}).get("agent") if isinstance(config, dict) else None
    cfg_val = agent_cfg.get("verify_on_stop") if isinstance(agent_cfg, dict) else None
    if isinstance(cfg_val, bool):
        return cfg_val
    token = cfg_val.strip().lower() if isinstance(cfg_val, str) else ""
    if token == "auto":
        return not _session_is_messaging_surface()
    return token in _TRUTHY_TOKENS


def _candidate_cwds(paths: Iterable[str]) -> list[Path]:
    """Distinct resolved directories (a file's parent) for the edited paths, in order."""
    seen: dict[str, None] = {}
    for raw in filter(None, paths):
        try:
            path = Path(raw).expanduser()
            seen.setdefault(str((path if path.is_dir() else path.parent).resolve()))
        except Exception:
            continue
    return [Path(p) for p in seen]


def _verification_snapshot(
    *, session_id: str | None, changed_paths: list[str]
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """``(status, facts)`` for the first edited workspace needing proof, else the
    first recognized workspace when every one is ``passed``."""
    try:
        from agent.coding_context import project_facts_for
        from agent.verification_evidence import verification_status
    except Exception:
        return None

    first_snapshot: tuple[dict[str, Any], dict[str, Any]] | None = None
    for cwd in _candidate_cwds(changed_paths):
        facts = project_facts_for(cwd)
        if not facts:
            continue
        status = verification_status(session_id=session_id, cwd=cwd)
        first_snapshot = first_snapshot or (status, facts)
        if str(status.get("status") or "unverified") != "passed":
            return status, facts
    return first_snapshot


def _format_changed_paths(paths: list[str]) -> str:
    lines = [f"- `{path}`" for path in paths[:_MAX_CHANGED_PATHS_IN_NUDGE]]
    if len(paths) > _MAX_CHANGED_PATHS_IN_NUDGE:
        lines.append(f"- ... and {len(paths) - _MAX_CHANGED_PATHS_IN_NUDGE} more")
    return "\n".join(lines)


def _workspace_has_runnable_recipe(root: Any) -> bool:
    """Whether ``hermes verify`` has a runtime recipe here: a saved
    ``.hermes/environment.json`` or a statically detected recipe with a start
    command. Fail-silent and cheap — it only decorates the nudge text."""
    if not root:
        return False
    try:
        from agent.verify.environment import manifest_path
        from agent.verify.recipes import detect_recipe

        root_path = Path(str(root))
        if manifest_path(root_path).is_file():
            return True
        recipe = detect_recipe(root_path)
        return bool(recipe is not None and recipe.start)
    except Exception:
        return False


def _status_detail(status: dict[str, Any]) -> str:
    state = str(status.get("status") or "unverified")
    evidence = status.get("evidence") if isinstance(status.get("evidence"), dict) else None
    if not evidence:
        return state

    command = evidence.get("canonical_command") or evidence.get("command")
    summary = str(evidence.get("output_summary") or "").strip()
    parts = [state]
    if command:
        parts.append(f"上次跑的命令 `{command}`")
    if summary:
        summary = elide(summary, _MAX_STATUS_SUMMARY_CHARS)
        parts.append(f"上次的输出：\n{summary}")
    return "\n".join(parts)


def build_verify_on_stop_nudge(
    *, session_id: str | None, changed_paths: Iterable[str], attempts: int=0, max_attempts: int=2,
) -> str | None:
    """Return a synthetic follow-up when edited code lacks fresh verification."""
    # Prose-only turns (markdown, skills, README, LICENSE, ...) have nothing to verify; the
    # verification scripts and probes written to produce evidence are not edits either.
    paths = sorted(
        {str(p) for p in changed_paths if p and not _is_non_code_path(p) and not is_verifier_artifact_path(p)}
    )
    if not paths or attempts >= max_attempts:
        return None

    snapshot = _verification_snapshot(session_id=session_id, changed_paths=paths)
    if snapshot is None:
        return None
    status, facts = snapshot
    if str(status.get("status") or "unverified") == "passed":
        return None
    unattributed = last_unattributed_run(
        session_id=status.get("session_id"), root=status.get("root"),
        since=(status.get("evidence") or {}).get("created_at"))
    run_warning = _UNATTRIBUTED_RUN_WARNING.format(
        command=elide(unattributed, _MAX_UNATTRIBUTED_COMMAND_CHARS)) if unattributed else ""
    verify_commands = [str(cmd).strip() for cmd in (facts.get("verifyCommands") or []) if str(cmd).strip()]
    has_recipe = _workspace_has_runnable_recipe(facts.get("root"))

    # Optional shipped coding guidance, only paid when this evidence gate fires.
    try:
        from agent.verify_hooks import coding_verify_guidance

        guidance = coding_verify_guidance()
    except Exception:
        guidance = None
    addendum = f"\n\n{guidance}" if guidance else ""

    if verify_commands:
        # Pick the registered commands by the kind of file that changed: a Python edit in a
        # Maven-rooted workspace is not served by ``mvn test``, and nudging it sends the agent
        # to explain the mismatch on every turn instead of running the suite that applies.
        covering, uncovered = _split_by_coverage(verify_commands, paths)
        if covering:
            command_instruction = (
                "现在就跑对应的验证命令（"
                + ", ".join(f"`{cmd}`" for cmd in covering[:3])
                + (", ..." if len(covering) > 3 else "")
                + "），读清楚失败在哪里，修好代码，再说明哪些通过了。"
            )
        else:
            command_instruction = ""
        if uncovered:
            if all(str(p).replace("\\", "/").lower().endswith(".py") for p in uncovered):
                own = (
                    "改的是 Python 文件，仓库根目录清单登记的验证命令覆盖不到它们。"
                    "跑这些文件所在 Python 子项目自己的测试：单独一条终端命令，"
                    "`python -m pytest <改动的用例文件或它所在的用例目录>`，"
                    "点名仓库里的用例文件——通过的那一次会记为验证证据；"
                    "裸的 `pytest` 和排在管道里的不算。"
                )
            else:
                own = (
                    "有改动的文件不在登记命令的覆盖范围：跑它们所在子项目自己的测试命令，"
                    "单独一条终端命令、点名改动的用例文件，通过的那一次会记为验证证据。"
                )
            command_instruction += own + (
                "不要为了让这条提示消失去跑与改动无关的命令。"
                f"这条提示最多提示 {max_attempts} 次，之后不再出现。"
            )
        else:
            command_instruction += (
                "不要为了让这条提示消失去跑与改动无关的命令。"
                f"这条提示最多提示 {max_attempts} 次，之后不再出现。"
            )
        if has_recipe:
            command_instruction += (
                " 要做包含启动运行的全套检查（构建、测试、启动、等它就绪），"
                "用 `hermes verify --json`——通过的那一次会记为本工作区的验证证据。"
            )
    elif has_recipe:
        command_instruction = (
            "没有自动识别出该跑哪条测试或构建命令，但这个项目有一套可运行的验证流程。"
            "跑 `hermes verify --json`（依次做：探测、构建、测试、启动、等它就绪）；"
            "通过的那一次会记为本工作区的验证证据。"
            "读清楚失败在哪里，修好代码，再说明哪些通过了。"
        )
    else:
        temp_dir = os.path.realpath(tempfile.gettempdir())
        command_instruction = (
            "没有自动识别出该跑哪条测试或构建命令。"
            f"在 `{temp_dir}` 下写一个只针对这次改动的小验证脚本"
            "（用 `tempfile` 取路径，文件名以 `hermes-verify-` 开头），"
            "跑一遍看结果，能删就删掉：单独跑，一次终端调用里只有 `解释器 脚本` 这一条，"
            "不接管道、后面不要再接 `; echo …`，否则这次运行不算数；"
            "汇报时明确写「临时验证脚本通过」，不要写成「整套测试通过」。"
        )

    return (
        "[系统提示：这一轮你改了代码，但还没有新的、通过的验证结果。\n\n"
        f"验证状态：{_status_detail(status)}\n\n"
        f"本轮改动的文件：\n{_format_changed_paths(paths)}\n\n"
        f"{command_instruction}{run_warning} 没法验证就明说具体卡在哪里，"
        "不要说成已经验证过。"
        f"{addendum}]"
    )


__all__ = ["build_verify_on_stop_nudge", "verify_on_stop_enabled"]
