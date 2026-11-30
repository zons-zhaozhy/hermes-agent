"""Regression: read_file 成功载荷携带 is_binary/not_found 键（值恒 False），
ToolSafety 的子串判定曾把每次成功读取误判为空/错误，计数永不清零，
同路径第 4 次读取被误拦（分页阅读大文件的正常用法被切断）。
契约：成功读取必须清零计数；真错误（error 键/值为 True 的 is_binary/not_found/空内容）仍计数。
"""
import json

import pytest

from plugins.discipline import tool_safety


def _ok_read_result(content: str = "line_01 aaaa\nline_02 bbbb\nline_03 cccc") -> str:
    """复刻 read_file 成功返回的载荷形态（含恒在的 is_binary/not_found 键）。"""
    return json.dumps(
        {
            "content": content,
            "total_lines": 22,
            "file_size": 404,
            "truncated": True,
            "is_binary": False,
            "is_image": False,
            "not_found": False,
        },
        ensure_ascii=False,
    )


def test_successful_read_payload_is_not_classified_empty():
    got = tool_safety._is_empty_or_error_result(_ok_read_result(), "ok")
    assert got is False  # 期望: False——成功读取不得计入失败（is_binary 键值恒 False，键名非失败信号）


def _pre(command: str):
    return tool_safety.on_pre_tool_call(
        session_id="test-catastrophic-delete", tool_name="terminal", args={"command": command}
    )


@pytest.mark.parametrize(
    "command",
    [
        "git log --format='%ad' --date=short -- . | sort | uniq -c | tail -15",
        "git -C /Users/me/repo log -3 --format=%h/%ci/%s",
        "curl -sSf https://example.com -o out.html --profile dev",
        "uv run --profile dev pytest -q",
    ],
)
def test_option_words_with_r_and_f_letters_are_not_a_delete(command):
    """独立期望来源：只有命令位的 ``rm`` 才是删除；``--format``/``-sSf`` 只是含 r、f 字母的选项词。"""
    assert _pre(command) is None  # 期望: 纯查看/下载命令不得报「灾难性删除」


def test_delete_of_root_or_home_is_still_blocked():
    for command in ("rm -rf ~", "sudo rm -rf /", 'rm -rf "$HOME"', "rm -rf ~/"):
        out = _pre(command)
        assert out is not None and "灾难性删除" in out["message"]  # 期望: 真删根/家目录必拦


def test_delete_of_a_missing_home_subpath_is_allowed(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    assert _pre("rm -rf ~/.hermes/cache/scratch/wt_head") is None  # 期望: 不存在的明确子路径放行,且不碰真实家目录


def test_fourth_read_after_successes_not_blocked():
    sid = "test-reset-s1"
    path = "/tmp/toolsafety_reset_probe.txt"
    for _ in range(3):
        tool_safety.on_post_tool_call(
            session_id=sid,
            tool_name="read_file",
            args={"path": path},
            result=_ok_read_result(),
            status="ok",
        )
    verdict = tool_safety.on_pre_tool_call(
        session_id=sid, tool_name="read_file", args={"path": path}
    )
    assert verdict is None  # 期望: None——每次成功读取清零计数，三次成功后计数为 0，第 4 次不拦


def test_genuine_failures_still_count():
    got = tool_safety._is_empty_or_error_result(json.dumps({"error": "File appears to be binary"}), "ok")
    assert got is True  # 期望: True——error 键存在即真失败
    got = tool_safety._is_empty_or_error_result(json.dumps({"is_binary": True}), "ok")
    assert got is True  # 期望: True——is_binary 值为 True 是真二进制
    got = tool_safety._is_empty_or_error_result(json.dumps({"not_found": True}), "ok")
    assert got is True  # 期望: True——not_found 值为 True 是文件不存在
    got = tool_safety._is_empty_or_error_result(json.dumps({"content": ""}), "ok")
    assert got is True  # 期望: True——空内容是真空读
    got = tool_safety._is_empty_or_error_result("", "error")
    assert got is True  # 期望: True——status=error 一票判失败


def test_read_tool_never_blocks_even_at_retry_threshold():
    sid = "test-noblock-s1"
    path = "/tmp/toolsafety_noblock_probe.txt"
    for _ in range(4):
        tool_safety.on_post_tool_call(
            session_id=sid,
            tool_name="read_file",
            args={"path": path},
            result=json.dumps({"error": "TCC denied"}),
            status="error",
        )
    verdict = tool_safety.on_pre_tool_call(
        session_id=sid, tool_name="read_file", args={"path": path}
    )
    assert verdict is None  # 期望: None——读是幂等无副作用操作,达到阈值也只留日志不拦截
