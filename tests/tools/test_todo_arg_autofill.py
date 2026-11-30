"""待办工具参数自动补齐判据（红绿测试）。

规则来源（独立期望，取自近 14 天拦截账本里 todo_list 的 105 次被拒）：
- 缺编号（50 次）：编号可由系统按顺序生成，不该退回模型重写。
- 缺状态（6 次）：状态缺省就是待办。
- 只给编号和状态（9 次）：这是“把某条标为完成”的更新，内容应沿用旧条目。
- 清单被写成竖线分隔的文本行或裸字符串（20 次）：应转成条目对象。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.arg_coercion import coerce_tool_args
from tools.todo_tool import TodoStore, todo_tool
from tools.tool_search_validation import validate_deferred_call_args


def _store_with_two():
    store = TodoStore()
    store.write([
        {"id": "t1", "content": "调查现状", "status": "completed"},
        {"id": "t2", "content": "修复缺陷", "status": "in_progress"},
    ])
    return store


# ── 编号自动生成 ───────────────────────────────────────────────────────

def test_missing_ids_are_generated_in_order() -> None:
    store = TodoStore()
    items = store.write([{"content": "甲"}, {"content": "乙", "status": "completed"}])
    assert [item["id"] for item in items] == ["t1", "t2"]
    assert items[1]["status"] == "completed" and items[0]["status"] == "pending"


def test_generated_ids_do_not_collide_with_explicit_ones() -> None:
    store = TodoStore()
    items = store.write([{"content": "甲"}, {"id": "t1", "content": "乙"}])
    assert sorted(item["id"] for item in items) == ["t1", "t2"]


def test_merge_appends_id_less_items_instead_of_dropping_them() -> None:
    store = _store_with_two()
    items = store.write([{"content": "新增一项"}], merge=True)
    assert [item["content"] for item in items] == ["调查现状", "修复缺陷", "新增一项"]


# ── 只给编号和状态 = 状态更新 ───────────────────────────────────────────

def test_status_only_item_keeps_existing_content() -> None:
    store = _store_with_two()
    items = store.write([{"id": "t1", "status": "pending"}, {"id": "t2", "content": "修复缺陷", "status": "completed"}])
    assert items[0] == {"id": "t1", "content": "调查现状", "status": "pending"}
    assert items[1]["status"] == "completed"


def test_item_with_neither_id_nor_content_is_rejected_with_clear_message() -> None:
    store = TodoStore()
    try:
        store.write([{"status": "completed"}])
    except ValueError as exc:
        assert "content" in str(exc)
    else:
        raise AssertionError("空条目必须被拒绝")


# ── 字符串形态的清单 ───────────────────────────────────────────────────

def test_multiline_record_string_becomes_items() -> None:
    raw = "1|复核遗留项|completed\n2|定位根因|completed\n3|修复并提交|in_progress"
    out = coerce_tool_args("todo_list", {"todos": raw})
    assert out["todos"] == [
        {"id": "1", "content": "复核遗留项", "status": "completed"},
        {"id": "2", "content": "定位根因", "status": "completed"},
        {"id": "3", "content": "修复并提交", "status": "in_progress"},
    ]


def test_bare_string_and_scalar_items_become_content() -> None:
    out = coerce_tool_args("todo_list", {"todos": ["汇报结果", 5]})
    assert out["todos"] == [{"content": "汇报结果"}, {"content": "5"}]


def test_pipe_inside_content_is_preserved() -> None:
    out = coerce_tool_args("todo_list", {"todos": "对照 a|b 两处|completed"})
    assert out["todos"] == [{"content": "对照 a|b 两处", "status": "completed"}]


def test_well_formed_items_are_untouched() -> None:
    source = {"todos": [{"id": "t1", "content": "甲", "status": "pending", "parent": "t9"}], "merge": True}
    out = coerce_tool_args("todo_list", dict(source))
    assert out == source


# ── 中转校验放行 ───────────────────────────────────────────────────────

def test_bridge_validation_accepts_items_without_id_or_status() -> None:
    assert validate_deferred_call_args("todo_list", {"todos": [{"content": "甲"}]}) is None
    assert validate_deferred_call_args("todo_list", {"todos": "1|调查|completed"}) is None


def test_todo_tool_end_to_end_generates_ids() -> None:
    result = todo_tool(todos=[{"content": "甲"}, {"content": "乙", "status": "completed"}], store=TodoStore())
    assert '"t1"' in result and '"t2"' in result
