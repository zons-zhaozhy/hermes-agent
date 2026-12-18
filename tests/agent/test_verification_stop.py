import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from agent.verification_evidence import (
    mark_workspace_edited,
    record_terminal_result,
)
from agent.verification_stop import (
    build_verify_on_stop_nudge,
    verify_on_stop_enabled,
)

def _node_project(root: Path) -> None:
    (root / "package.json").write_text(
        json.dumps({"scripts": {"test": "vitest", "lint": "eslint ."}}),
        encoding="utf-8",
    )
    (root / "pnpm-lock.yaml").write_text("", encoding="utf-8")

def _make_project(root: Path) -> None:
    root.mkdir()
    _node_project(root)

@pytest.fixture(autouse=True)
def _ledger_on(monkeypatch):
    """The ledger is inert unless verify-on-stop is enabled; ``clear_verify_env`` (requested
    explicitly, so it runs after this) strips it again for the enabled()-logic tests."""
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "1")

@pytest.fixture
def clear_verify_env(monkeypatch):
    """Clear every env signal verify_on_stop_enabled consults.

    Tests then set only the variable they exercise, mirroring how the CLI/TUI
    set HERMES_SESSION_SOURCE and the gateway sets HERMES_SESSION_PLATFORM.
    """
    for var in (
        "HERMES_VERIFY_ON_STOP",
        "HERMES_PLATFORM",
        "HERMES_SESSION_PLATFORM",
        "HERMES_SESSION_SOURCE",
    ):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch

def test_verify_on_stop_env_can_enable(clear_verify_env):
    # Env "1" forces ON regardless of surface (here a messaging platform).
    clear_verify_env.setenv("HERMES_VERIFY_ON_STOP", "1")
    clear_verify_env.setenv("HERMES_SESSION_PLATFORM", "telegram")
    assert verify_on_stop_enabled({"agent": {}}) is True

@pytest.mark.parametrize("source", ["cli", "tui", "desktop", "codex", "local"])
def test_verify_on_stop_auto_on_for_interactive_surfaces(clear_verify_env, source):
    # Under "auto", CLI/TUI/desktop coding surfaces resolve ON.
    clear_verify_env.setenv("HERMES_SESSION_SOURCE", source)
    assert verify_on_stop_enabled({"agent": {"verify_on_stop": "auto"}}) is True

def test_verify_on_stop_missing_value_defaults_off(clear_verify_env):
    # A missing/unrecognized config value falls back OFF on every surface,
    # matching the opt-in DEFAULT_CONFIG default — only an explicit "auto"
    # opts into the legacy surface-aware behavior.
    clear_verify_env.setenv("HERMES_SESSION_SOURCE", "cli")
    assert verify_on_stop_enabled({"agent": {}}) is False
    assert verify_on_stop_enabled({"agent": {"verify_on_stop": "bogus"}}) is False
    assert verify_on_stop_enabled({}) is False

def test_nudge_checks_all_edited_workspaces(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    project_a = tmp_path / "a"
    project_b = tmp_path / "b"
    _make_project(project_a)
    _make_project(project_b)
    changed_a = str(project_a / "src" / "app.ts")
    changed_b = str(project_b / "src" / "app.ts")

    record_terminal_result(
        command="pnpm test",
        cwd=project_a,
        session_id="s1",
        exit_code=0,
        output="green",
    )
    mark_workspace_edited(session_id="s1", cwd=project_b, paths=[changed_b])

    nudge = build_verify_on_stop_nudge(
        session_id="s1",
        changed_paths=[changed_a, changed_b],
    )

    assert nudge is not None
    assert changed_b in nudge

@pytest.mark.platforms("posix")  # Symlinks require elevated privileges on Windows
def test_no_suite_nudge_uses_canonical_temp_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    project = tmp_path / "project"
    project.mkdir()
    (project / "package.json").write_text("{}", encoding="utf-8")
    real_temp = tmp_path / "real-temp"
    real_temp.mkdir()
    linked_temp = tmp_path / "linked-temp"
    linked_temp.symlink_to(real_temp, target_is_directory=True)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(linked_temp))

    nudge = build_verify_on_stop_nudge(
        session_id="s1",
        changed_paths=[str(project / "src" / "app.ts")],
    )

    assert nudge is not None
    assert str(real_temp) in nudge
    assert str(linked_temp) not in nudge

def test_ad_hoc_pass_satisfies_no_suite_stop_loop(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / "package.json").write_text("{}", encoding="utf-8")
    changed = str(tmp_path / "src" / "app.ts")
    script = Path(tempfile.gettempdir()) / f"hermes-ad-hoc-stop-{tmp_path.name}.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    try:
        record_terminal_result(
            command=f"python {script}",
            cwd=tmp_path,
            session_id="s1",
            exit_code=0,
            output="ok",
        )
    finally:
        script.unlink(missing_ok=True)

    assert build_verify_on_stop_nudge(session_id="s1", changed_paths=[changed]) is None

def test_nudge_attempts_are_bounded(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    _node_project(tmp_path)
    changed = str(tmp_path / "src" / "app.ts")
    mark_workspace_edited(session_id="s1", cwd=tmp_path, paths=[changed])

    assert build_verify_on_stop_nudge(
        session_id="s1",
        changed_paths=[changed],
        attempts=2,
        max_attempts=2,
    ) is None


def test_piped_verification_run_satisfies_the_guard(tmp_path, monkeypatch):
    """A piped run counts once the shell's PIPESTATUS is recorded with it."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    _node_project(tmp_path)
    changed = str(tmp_path / "src" / "app.ts")
    mark_workspace_edited(session_id="s1", cwd=tmp_path, paths=[changed])
    record_terminal_result(
        command="pnpm test 2>&1 | tail -20",
        cwd=tmp_path,
        session_id="s1",
        exit_code=0,
        output="ok",
        pipeline_status=[0, 0],
    )

    assert build_verify_on_stop_nudge(session_id="s1", changed_paths=[changed]) is None


def test_nudge_explains_only_a_check_run_the_shell_could_not_attribute(tmp_path, monkeypatch):
    """The how-to-run advice names the hidden-status run, and only until a run is scored."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    _node_project(tmp_path)
    changed = str(tmp_path / "src" / "app.ts")
    mark_workspace_edited(session_id="s1", cwd=tmp_path, paths=[changed])

    def nudge() -> str:
        text = build_verify_on_stop_nudge(session_id="s1", changed_paths=[changed])
        assert text is not None
        return text

    no_run = nudge()
    record_terminal_result(command="pnpm test || true", cwd=tmp_path, session_id="s1", exit_code=0)
    hidden = nudge()
    record_terminal_result(command="pnpm test 2>&1 | tail -5", cwd=tmp_path, session_id="s1",
                           exit_code=0, pipeline_status=[1, 0])
    scored = nudge()

    assert "没有算数" not in no_run
    assert "你刚才那次检查（`pnpm test || true`）没有算数" in hidden  # 期望: 接了别的命令的检查不算数并说明原因
    assert "没有算数" not in scored

def test_nudge_drops_the_unscored_run_warning_once_hermes_verify_records(tmp_path, monkeypatch):
    """``hermes verify`` records from its own process: its newer failure is the latest check."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    _node_project(tmp_path)
    changed = str(tmp_path / "src" / "app.ts")
    mark_workspace_edited(session_id="s1", cwd=tmp_path, paths=[changed])
    record_terminal_result(command="pnpm test || true", cwd=tmp_path, session_id="s1", exit_code=0)

    subprocess.run(
        [sys.executable, "-c", "import sys; from agent.verification_evidence import record_verify_run; "
         "record_verify_run(root=sys.argv[1], session_id='s1', ok=False)", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[2], check=True,
    )
    nudge = build_verify_on_stop_nudge(session_id="s1", changed_paths=[changed])

    assert nudge is not None
    assert "hermes verify" in nudge and "did not count" not in nudge

# ---------------------------------------------------------------------------
# Fix C: documentation/prose edits carry no verifiable behavior and must never
# trip the nudge, even on an unverified workspace.
# ---------------------------------------------------------------------------

def test_mixed_doc_and_code_edit_still_nudges(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    _node_project(tmp_path)
    doc = str(tmp_path / "README.md")
    code = str(tmp_path / "src" / "app.ts")
    mark_workspace_edited(session_id="s1", cwd=tmp_path, paths=[code])

    nudge = build_verify_on_stop_nudge(
        session_id="s1", changed_paths=[doc, code]
    )
    assert nudge is not None
    # The doc path is filtered out of the reported set; the code path remains.
    assert code in nudge
    assert doc not in nudge


def test_nudge_for_maven_project_names_mvn_test(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / "pom.xml").write_text("<project/>", encoding="utf-8")
    changed = tmp_path / "src" / "A.java"
    mark_workspace_edited(session_id="s1", cwd=tmp_path, paths=[changed])

    nudge = build_verify_on_stop_nudge(session_id="s1", changed_paths=[changed])
    assert nudge is not None
    assert "`mvn test`" in nudge
    assert "没有自动识别出" not in nudge


def test_nudge_for_file_a_root_suite_does_not_cover_says_so(tmp_path, monkeypatch):
    """A workspace registers one verify command per manifest at its root (``pom.xml`` ->
    ``mvn test``). A test of a nested project in another language never appears in that run,
    however often it passes: the nudge must say the listed command may not cover the edited
    file instead of sending the agent to rerun an unrelated suite."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / "pom.xml").write_text("<project/>", encoding="utf-8")
    changed = tmp_path / "engine" / "tests" / "test_hook.py"
    mark_workspace_edited(session_id="s1", cwd=tmp_path, paths=[changed])

    nudge = build_verify_on_stop_nudge(session_id="s1", changed_paths=[changed])
    assert nudge is not None
    # The nudge names the edited file's own suite and never the unrelated one.
    assert "`mvn test`" not in nudge
    assert "覆盖不到" in nudge and "pytest" in nudge
    assert "写明" not in nudge
    assert "最多提示" in nudge and "次" in nudge


def _maven_root_with_nested_python_project(tmp_path: Path) -> tuple[Path, Path, Path]:
    """``(repo, nested cwd, its test file)``: ``pom.xml`` at the root, a Python project below it."""
    repo = tmp_path / "repo"
    (repo / "engine" / "tests").mkdir(parents=True)
    (repo / "pom.xml").write_text("<project/>", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=False)
    test_file = repo / "engine" / "tests" / "test_hook.py"
    test_file.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    return repo, repo / "engine", test_file


def test_passing_pytest_of_a_nested_project_satisfies_a_maven_rooted_stop_loop(tmp_path, monkeypatch):
    """``pom.xml`` at the root registers ``mvn test``; a nested project in another language never
    runs under it, so its own passing run is the only verification it can get. A pytest run
    that names one of its test files and passes is evidence: the stop loop ends."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    repo, cwd, _ = _maven_root_with_nested_python_project(tmp_path)
    changed = repo / "engine" / "atomatch" / "db" / "connection.py"
    mark_workspace_edited(session_id="s1", cwd=cwd, paths=[changed])

    record_terminal_result(
        command=".venv/bin/python -m pytest tests/test_hook.py -q -p no:cacheprovider",
        cwd=cwd, session_id="s1", exit_code=0, output="1 passed",
    )
    assert build_verify_on_stop_nudge(session_id="s1", changed_paths=[changed]) is None


def test_bare_pytest_never_stands_in_for_a_nested_project(tmp_path, monkeypatch):
    """``pytest`` with no target collects whatever the working directory holds: unreadable as
    evidence that the edited project's tests ran."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    repo, cwd, _ = _maven_root_with_nested_python_project(tmp_path)
    changed = repo / "engine" / "atomatch" / "db" / "connection.py"
    mark_workspace_edited(session_id="s1", cwd=cwd, paths=[changed])

    record_terminal_result(command="python -m pytest -q", cwd=cwd, session_id="s1", exit_code=0, output="")
    assert build_verify_on_stop_nudge(session_id="s1", changed_paths=[changed]) is not None


def test_pytest_on_a_file_outside_the_workspace_is_not_evidence(tmp_path, monkeypatch):
    """A test file that is not part of the workspace proves nothing about it."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    repo, cwd, _ = _maven_root_with_nested_python_project(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    stray = elsewhere / "test_stray.py"
    stray.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    changed = repo / "engine" / "atomatch" / "db" / "connection.py"
    mark_workspace_edited(session_id="s1", cwd=cwd, paths=[changed])

    record_terminal_result(command=f"python -m pytest {stray} -q", cwd=cwd, session_id="s1", exit_code=0, output="")
    assert build_verify_on_stop_nudge(session_id="s1", changed_paths=[changed]) is not None


def test_failing_pytest_of_a_nested_project_does_not_satisfy_the_stop_loop(tmp_path, monkeypatch):
    """Only a pass counts; a failing run leaves the loop open."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    repo, cwd, _ = _maven_root_with_nested_python_project(tmp_path)
    changed = repo / "engine" / "atomatch" / "db" / "connection.py"
    mark_workspace_edited(session_id="s1", cwd=cwd, paths=[changed])

    record_terminal_result(command="python -m pytest tests/test_hook.py -q", cwd=cwd, session_id="s1", exit_code=1, output="1 failed")
    assert build_verify_on_stop_nudge(session_id="s1", changed_paths=[changed]) is not None


def test_nudge_leaves_out_ad_hoc_script_and_scratch_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    _node_project(tmp_path)
    code = str(tmp_path / "src" / "app.ts")
    mark_workspace_edited(session_id="s1", cwd=tmp_path, paths=[code])
    script = Path(tempfile.gettempdir()) / f"hermes-verify-stop-{tmp_path.name}.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    scratch = str(tmp_path / ".hermes" / "cache" / "scratch" / "probe.py")
    try:
        nudge = build_verify_on_stop_nudge(session_id="s1", changed_paths=[code, str(script), scratch])
    finally:
        script.unlink(missing_ok=True)

    assert nudge is not None
    assert code in nudge
    assert str(script) not in nudge
    assert scratch not in nudge


def test_nudge_explains_masked_ad_hoc_run(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / "package.json").write_text("{}", encoding="utf-8")
    changed = str(tmp_path / "src" / "app.ts")
    script = Path(tempfile.gettempdir()) / f"hermes-ad-hoc-why-{tmp_path.name}.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    try:
        record_terminal_result(
            command=f"python {script} 2>&1 | grep -v noise; echo done",
            cwd=tmp_path, session_id="s1", exit_code=0,
        )
        nudge = build_verify_on_stop_nudge(session_id="s1", changed_paths=[changed])
    finally:
        script.unlink(missing_ok=True)

    assert nudge is not None
    assert "没有算数" in nudge
    assert "单独跑" in nudge
