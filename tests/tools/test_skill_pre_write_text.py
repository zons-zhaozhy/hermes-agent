"""A successful skill write leaves the text it replaced for a result transformer to take once.

The tool already reads a target before writing it; that read is the only source of the
"before" text, so a result transformer never resolves a skill name itself.
"""

import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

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


def _call(**kwargs) -> dict:
    """Through the public entry, the way the model's tool call reaches it."""
    result = json.loads(sm.skill_manage(**kwargs))
    assert result.get("success"), result
    return result


def test_patch_leaves_the_replaced_text_to_take_once(tmp_path):
    with _skills(tmp_path):
        _call(action="create", name="demo", content=_CONTENT)
        before = (tmp_path / "demo" / "SKILL.md").read_text(encoding="utf-8")
        _call(action="patch", name="demo", old_string="Step 1", new_string="Step 2")
        taken = sm.take_pre_write_text("demo")
    assert taken == (tmp_path / "demo" / "SKILL.md", before)  # 期望: 工具写之前读到的那份原文
    assert sm.take_pre_write_text("demo") is None  # 期望: 只能取一次


def test_new_file_leaves_an_empty_before(tmp_path):
    with _skills(tmp_path):
        _call(action="create", name="demo", content=_CONTENT)
        _call(action="write_file", name="demo", file_path="references/x.md", file_content="hello\n")
        taken = sm.take_pre_write_text("demo", "references/x.md")
    assert taken == (tmp_path / "demo" / "references" / "x.md", "")  # 期望: 新文件之前不存在


def test_failed_write_leaves_nothing(tmp_path):
    with _skills(tmp_path):
        _call(action="create", name="demo", content=_CONTENT)
        failed = json.loads(sm.skill_manage(action="patch", name="demo",
                                            old_string="not in the file", new_string="x"))
        assert not failed.get("success")
        assert sm.take_pre_write_text("demo") is None  # 期望: 没写成就不登记


def test_take_matches_the_called_name_not_the_directory(tmp_path):
    display = _CONTENT.replace("name: demo", "name: display-name")
    with _skills(tmp_path):
        _call(action="create", name="dir-name", content=display)
        _call(action="create", name="other", content=_CONTENT)
        _call(action="operations", name="", operations=[
            {"action": "write_file", "name": "display-name", "file_path": "references/shared.md",
             "file_content": "mine\n"},
            {"action": "write_file", "name": "other", "file_path": "references/shared.md",
             "file_content": "theirs\n"},
        ])
        taken = sm.take_pre_write_text("display-name", "references/shared.md")
    assert taken == (tmp_path / "dir-name" / "references" / "shared.md", "")
    # 期望: 按调用时的名字+文件取, 目录名不同也能对上, 不串到别的技能
    assert sm.take_pre_write_text("other", "references/shared.md") == (
        tmp_path / "other" / "references" / "shared.md", "")


def test_two_writes_of_one_file_are_taken_oldest_first(tmp_path):
    with _skills(tmp_path):
        _call(action="create", name="demo", content=_CONTENT)
        original = (tmp_path / "demo" / "SKILL.md").read_text(encoding="utf-8")
        _call(action="operations", name="", operations=[
            {"action": "patch", "name": "demo", "old_string": "Step 1", "new_string": "Step 2"},
            {"action": "patch", "name": "demo", "old_string": "Step 2", "new_string": "Step 3"},
        ])
        first = sm.take_pre_write_text("demo")
        second = sm.take_pre_write_text("demo")
    assert first == (tmp_path / "demo" / "SKILL.md", original)
    assert second is not None and "Step 2" in second[1]  # 期望: 第二次取到两次写之间的内容
    assert sm.take_pre_write_text("demo") is None


def test_a_large_hand_placed_file_is_capped_at_the_write_limit(tmp_path):
    limit = sm.MAX_SKILL_CONTENT_CHARS
    with _skills(tmp_path):
        _call(action="create", name="demo", content=_CONTENT)
        (tmp_path / "demo" / "SKILL.md").write_text("x" * (limit * 3), encoding="utf-8")
        _call(action="edit", name="demo", content=_CONTENT)
        taken = sm.take_pre_write_text("demo")
    assert taken is not None and len(taken[1]) == limit  # 期望: 手放进来的大文件登记时截断到上限


def test_a_new_call_does_not_inherit_untaken_text(tmp_path):
    with _skills(tmp_path):
        _call(action="create", name="demo", content=_CONTENT)
        _call(action="write_file", name="demo", file_path="references/x.md", file_content="v1\n")
        _call(action="write_file", name="demo", file_path="references/x.md", file_content="v2\n")
        taken = sm.take_pre_write_text("demo", "references/x.md")
    assert taken == (tmp_path / "demo" / "references" / "x.md", "v1\n")
    # 期望: 取到本次调用写之前的那份, 上一次调用没取走的不串进来
    assert sm.take_pre_write_text("demo", "references/x.md") is None
