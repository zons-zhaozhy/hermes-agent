"""Tests for plugins/skill_diff_echo v2: unified diff of what a skill_manage write changed.

The "before" text is the one the tool read before writing (``take_pre_write_text``), so
every test runs the real skill_manage write path in a temp skills dir and the diff stage
must never resolve a skill name itself.
"""

import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

from plugins.skill_diff_echo import transform_tool_result
from tools import skill_manager_tool as sm

_CONTENT = """---
name: demo
description: A demo skill.
---

# Demo

Step 1. Do the thing.
"""


@contextmanager
def _skills(tmp_path: Path):
    with patch("tools.skills_tool.SKILLS_DIR", tmp_path), \
         patch("agent.skill_utils.get_all_skills_dirs", return_value=[tmp_path]):
        yield


@pytest.fixture(autouse=True)
def _empty_store():
    sm._pre_write_text.clear()
    yield
    sm._pre_write_text.clear()


def _write(**kwargs) -> str:
    """The tool's real result string for a successful write."""
    raw = sm.skill_manage(**kwargs)
    assert json.loads(raw).get("success"), raw
    return raw


@contextmanager
def _no_skill_lookup():
    with patch.object(sm, "_find_skill", side_effect=AssertionError("skill lookup in the diff stage")), \
         patch.object(sm, "_find_skills", side_effect=AssertionError("skill lookup in the diff stage")):
        yield


def test_patch_result_gains_the_unified_diff(tmp_path):
    args = {"action": "patch", "name": "demo", "old_string": "Step 1", "new_string": "Step 2"}
    with _skills(tmp_path):
        _write(action="create", name="demo", content=_CONTENT)
        raw = sm.skill_manage(**args)
        with _no_skill_lookup():
            out = transform_tool_result("skill_manage", args, raw)
    assert out is not None and out.startswith(raw)  # 期望: 原结果保留
    assert "@@" in out and "-Step 1" in out and "+Step 2" in out  # 期望: 磁盘前后对照
    assert sm._pre_write_text == []  # 期望: 登记被取干净


def test_the_called_name_is_enough_without_a_lookup(tmp_path):
    args = {"action": "patch", "name": "display-name", "old_string": "Step 1", "new_string": "Step 2"}
    with _skills(tmp_path):
        _write(action="create", name="dir-name", content=_CONTENT.replace("name: demo", "name: display-name"))
        raw = sm.skill_manage(**args)
        with _no_skill_lookup():
            out = transform_tool_result("skill_manage", args, raw)
    assert out is not None and "@@" in out and "fallback" not in out
    # 期望: 目录名与调用名不同也出对照, 因为原文按调用名登记


def test_batch_ops_count_in_header(tmp_path):
    args = {"operations": [
        {"action": "patch", "name": "demo", "old_string": "Step 1", "new_string": "Step 2"},
        {"action": "write_file", "name": "demo", "file_path": "references/x.md", "file_content": "h1\nh2"},
    ]}
    with _skills(tmp_path):
        _write(action="create", name="demo", content=_CONTENT)
        raw = sm.skill_manage(action="operations", name="", operations=args["operations"])
        with _no_skill_lookup():
            out = transform_tool_result("skill_manage", args, raw)
    assert out is not None and "[skill_diff] 2 op(s):" in out  # 期望: 计数=操作数
    assert "-Step 1" in out and "+h1" in out and "+h2" in out  # 期望: 逐操作对照都来自磁盘
    assert sm._pre_write_text == []


def test_new_file_shows_every_line_as_added(tmp_path):
    args = {"action": "write_file", "name": "demo", "file_path": "references/new.md", "file_content": "hello"}
    with _skills(tmp_path):
        _write(action="create", name="demo", content=_CONTENT)
        raw = sm.skill_manage(**args)
        out = transform_tool_result("skill_manage", args, raw)
    assert out is not None and "@@" in out and "+hello" in out and "-hello" not in out


def test_no_record_falls_back_to_args_echo():
    args = {"action": "patch", "name": "ghost", "old_string": "a", "new_string": "b"}
    out = transform_tool_result("skill_manage", args, json.dumps({"success": True}))
    assert out is not None and "fallback args echo" in out  # 期望: 无登记时退回参数回显
    assert "-a" in out and "+b" in out


def test_a_record_is_used_once(tmp_path):
    args = {"action": "patch", "name": "demo", "old_string": "Step 1", "new_string": "Step 2"}
    target = tmp_path / "SKILL.md"
    target.write_text("Step 2. Do the thing.\n", encoding="utf-8")
    sm._pre_write_text.append(("demo", "SKILL.md", str(target), "Step 1. Do the thing.\n"))
    first = transform_tool_result("skill_manage", args, json.dumps({"success": True}))
    out = transform_tool_result("skill_manage", args, json.dumps({"success": True}))
    assert first is not None and "@@" in first  # 期望: 第一次取到登记出磁盘对照
    assert out is not None and "fallback args echo" in out  # 期望: 同一份原文只出一次对照


def test_failed_result_untouched():
    bad = json.dumps({"success": False, "error": "nope"})
    out = transform_tool_result("skill_manage", {"action": "patch", "name": "x"}, bad)
    assert out is None  # 期望: 失败结果不附 diff


def test_other_tool_passthrough():
    out = transform_tool_result("write_file", {"path": "/tmp/x", "content": "y"}, json.dumps({"success": True}))
    assert out is None  # 期望: 仅 skill_manage 触发


def test_no_textual_change_marker(tmp_path):
    args = {"action": "write_file", "name": "demo", "file_path": "references/x.md", "file_content": "same\n"}
    with _skills(tmp_path):
        _write(action="create", name="demo", content=_CONTENT)
        _write(**args)
        raw = sm.skill_manage(**args)
        out = transform_tool_result("skill_manage", args, raw)
    assert out is not None and "no textual change" in out  # 期望: 磁盘无变化显式标注


def test_remove_file_marker():
    args = {"action": "remove_file", "name": "s1", "file_path": "references/old.md"}
    out = transform_tool_result("skill_manage", args, json.dumps({"success": True}))
    assert out is not None and "file removed" in out  # 期望: 删除操作有标注
