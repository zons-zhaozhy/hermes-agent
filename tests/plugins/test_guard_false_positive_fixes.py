"""守卫误拦修复判据（红绿测试）：只读命令不得被写闸门拦下。

规则来源（独立期望，取自近 14 天拦截账本里的真实被拦命令）：
1. sed 不带 -i、没有文件操作数、输出也没有重定向到文件 = 管道里的只读过滤，不是写。
2. python 脚本体里的文本（例如正则字样）不是 shell 命令，不能触发就地编辑判定。
3. 本会话自己写过（write_file/patch）的文件，内容已知，再次修改前不必先读。
4. execute_code 里的目录字面量不是文件写入目标。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from plugins.guards import patch_first, pre_write, source_write
from plugins.guards.terminal_semantics import sed_writes_file

SID = "test-guard-false-positive"


# ── 1. sed 只读过滤 ────────────────────────────────────────────────────

def test_sed_stdout_filter_in_pipeline_is_read_only() -> None:
    for command in (
        "ps eww -o command= -p 1 | tr ' ' '\\n' | sed 's#postgresql+asyncpg://#postgresql://#' | head -1",
        "grep -E '^PG_' deploy/.env | sed 's/PASSWORD=.*/PASSWORD=***/'",
        "U=$(cat x.txt | sed 's#a#b#') && psql \"$U\" -Atc 'select 1'",
        "echo abc | sed \"s/b/x/\"",
    ):
        assert sed_writes_file(command) is False, command


def test_sed_real_write_forms_are_still_detected() -> None:
    for command in (
        "sed -i '' 's/a/b/' src.py",
        "sed 's/a/b/' src.py > out.txt",
        "cat list | sed 's/a/b/w copy.txt' | grep x",
        "sed -n '1,5w copy.txt' src.py",
    ):
        assert sed_writes_file(command) is True, command


def test_sed_substitution_with_file_operand_only_prints() -> None:
    """sed 不带 -i、不重定向、脚本无 w 标志时，无论有无文件操作数都只写标准输出。"""
    for command in (
        "sed 's/a/b/' src.py",
        "cat list | sed 's/a/b/' notes.md | grep x",
        "sed \"s#exec_2316.db#exec_v.db#\" $S/probe.py | python3 -",
    ):
        assert sed_writes_file(command) is False, command


# ── 2. python 脚本体不是 shell 命令 ─────────────────────────────────────

def test_python_heredoc_text_does_not_trigger_inplace_edit_guard() -> None:
    command = (
        "cd /tmp && python3 - <<'EOF'\n"
        "import re\n"
        "pattern = r\"\\bsed\\s+-i\"\n"
        "print(open('/Users/x/logs/agent.log', errors='replace').read().count(pattern))\n"
        "EOF"
    )
    assert source_write._detect_source_write(command) == (False, "")


def test_real_inplace_edit_still_blocks() -> None:
    blocked, reason = source_write._detect_source_write("sed -i 's/a/b/' src/app.py")
    assert blocked is True
    assert "in-place" in reason


# ── 3. 本会话写过的文件视为已知内容 ────────────────────────────────────

@pytest.mark.usefixtures("tmp_path_is_workspace")
def test_session_authored_file_can_be_patched_without_read(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PW_READ_PROBE_CACHE", str(tmp_path / "markers"))
    target = tmp_path / "draft.py"
    target.write_text("print('v1')\n", encoding="utf-8")
    pre_write._get_read_files(SID).clear()

    first = pre_write.on_pre_tool_call(
        session_id=SID, tool_name="write_file", args={"path": str(target), "content": "x"},
    )
    assert first is not None and first["action"] == "block"  # 未读过也未写过：仍然拦

    pre_write.on_post_tool_call(
        session_id=SID, tool_name="write_file", args={"path": str(target), "content": "x"},
    )
    pre_write._get_read_files(SID).discard(str(target))
    pre_write._get_read_files(SID).add(str(tmp_path / "other.py"))  # 保证放行来自「写过」而非残留已读
    again = pre_write.on_pre_tool_call(
        session_id=SID, tool_name="patch",
        args={"path": str(target), "old_string": "v1", "new_string": "v2"},
    )
    assert again is None


# ── 4. 目录字面量不是写入目标 ──────────────────────────────────────────

def test_directory_literal_is_not_a_write_target(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PW_READ_PROBE_CACHE", str(tmp_path / "markers"))
    pre_write._get_read_files(SID).clear()
    code = (
        "import os\n"
        f"base = '{tmp_path}'\n"
        f"for name in sorted(os.listdir('{tmp_path}')):\n"
        "    print(name)\n"
    )
    # 只读脚本本就不该被拦；加入真实写入调用后，目录字面量仍不得成为「未读目标」。
    code_with_write = code + f"open('{tmp_path}/report.txt', 'w').close()\n"
    verdict = pre_write.on_pre_tool_call(session_id=SID, tool_name="execute_code", args={"code": code_with_write})
    if verdict is not None:
        assert str(tmp_path) not in verdict["message"]


# ── 5. tee 只认命令位置 ──────────────────────────────────────────────────

def test_tee_letters_inside_a_word_are_not_a_tee_command() -> None:
    """``test_steer.py`` contains ``tee``; a read-only command naming such a path is not
    ``tee`` writing the next ``.py`` token."""
    for command in (
        "ruff check tests/agent/test_steer.py agent/interrupt_control.py",
        "git commit -m 'steer lands' -- tests/agent/test_steer.py",
        "grep -rn tee Cargo.toml",
        "echo committed | cat -n",
    ):
        assert source_write._detect_source_write(command) == (False, ""), command


def test_tee_as_a_pipeline_stage_still_blocks_a_source_target() -> None:
    for command in (
        "make | tee build.py",
        "ls | /usr/bin/tee -a notes.md; echo done",
        "tee out.py",
    ):
        blocked, _reason = source_write._detect_source_write(command)
        assert blocked is True, command


# ── 6. macOS 系统临时目录是安全写入位置 ─────────────────────────────────

def test_macos_system_temp_dir_is_a_safe_write_target() -> None:
    """独立期望来源：macOS 的系统临时目录真实路径是 /private/var/folders/…（不以 /var/ 开头），
    环境本身指定它存放临时文件；写进去的验证脚本与对照用副本不是仓库源码。"""
    for command in (
        "T=/private/var/folders/s_/9t/T\ncat > \"$T/hermes-verify-facts.py\" <<'EOF'\nprint(1)\nEOF",
        "git show HEAD:src/a.vue > /private/var/folders/s_/9t/T/hermes-verify-a-head.vue",
    ):
        assert source_write._detect_source_write(command) == (False, ""), command


def test_repo_temp_copy_outside_system_temp_still_blocks() -> None:
    blocked, _reason = source_write._detect_source_write("cat > /Users/me/repo/hermes-verify-facts.py <<'EOF'\nprint(1)\nEOF")
    assert blocked is True


# ── 7. sed 判定：脚本不被拆碎、重定向不算操作数、嵌入形态只认 -i+路径 ───────

def test_sed_read_only_filters_are_not_writes() -> None:
    """独立期望来源（近 7 天拦截账本里的真实被拦命令）：输出只进管道、屏幕或 /dev/null 的 sed 不写文件。"""
    for command in (
        "sed 's/a/b/' src.py",
        "sed -E 's#x#y#' config/app.yml",
        "sed \"s#exec_2316.db#exec_v.db#\" $S/probe_exec_2316.py | python3 -",
        "git grep -l -E '^@Service' -- 'aml-*/src/main/java' | sed -E 's#.*/##; s#\\.java$##'",
        "sed 's#.*/##' 2>/dev/null",
        "grep -o -E '^(export )?[A-Z_]*=' runtime.env | sed -E 's/^(export )?//; s/=$//' | tr '\\n' ' '",
        """echo "n: $(grep 'x' "$G" | awk '{print $1}' | sed 's/:.*//' | sort -u | wc -l | tr -d ' ')" """.rstrip(),
        "python3 - <<'EOF'\nif c.count(\"sed\") : flags.append(\"sed -i\")\nEOF",
    ):
        assert sed_writes_file(command) is False, command


def test_sed_real_writes_are_still_detected() -> None:
    for command in (
        "sed -i '' 's/a/b/' src.py",
        "sed 's/a/b/' > out.txt",
        "sed 's/a/b/w copy.txt' src.py",
        "sed -n '1,5w copy.txt' src.py",
        "sudo sed -i 's/a/b/' src.py",
        "sed --in-place 's/a/b/' src.py",
        'echo "$(sed -i s/a/b/ src.py)"',
        'subprocess.run(["sed", "-i", "s/a/b/", "src.py"])',
    ):
        assert sed_writes_file(command) is True, command


def test_execute_code_temp_file_write_is_not_a_blocked_write() -> None:
    """独立期望来源：验证码图片落到 /tmp，不是修改仓库文件；patch-first 管的是修改通道。"""
    code = (
        "d = json.loads(urllib.request.urlopen(\"http://127.0.0.1:8080/captchaImage\").read())\n"
        "open(\"/tmp/captcha.png\", \"wb\").write(base64.b64decode(d[\"img\"]))"
    )
    assert patch_first._is_sed_write("execute_code", {"code": code}) is False


def test_execute_code_repo_file_write_still_blocks() -> None:
    code = "path = \"/repo/tools/ci/exemptions.txt\"\nopen(path, \"w\").write(json.dumps(final))"
    assert patch_first._is_sed_write("execute_code", {"code": code}) is True
