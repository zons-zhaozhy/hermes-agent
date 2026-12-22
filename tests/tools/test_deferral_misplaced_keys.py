"""tool_call bridge: diagnose misplaced keys instead of a bare "missing" rejection.

Request dumps from this deployment (30 days) show two malformed forms the
bridge rejected without saying what went wrong, so the model re-sent the same
payload:

* ``{"calls": [{"arguments": {...}}], "name": "todo_list"}`` — the tool name
  sits at the outer level beside ``calls``; the rejection only said
  ``calls[0] requires a 'name'``.
* ``{"calls": [{"name": "process_manage", "action": "poll", "arguments": {...}}]}``
  — a tool parameter sits at the entry level beside ``arguments``; the stray
  key was silently dropped and the rejection only said ``missing required
  argument(s): action``.

Both must name the misplaced key, say where it belongs, and echo the corrected
payload.
"""

import pytest

from tools.deferral import resolve_underlying_call
from tools.registry import discover_builtin_tools


@pytest.fixture(autouse=True)
def _tools_discovered():
    """The bridge reads the served schema from the registry; a bare import has not discovered it."""
    discover_builtin_tools()


class TestOuterLevelName:
    def test_name_beside_calls_is_diagnosed(self):
        _, _, err = resolve_underlying_call({"calls": [{"arguments": {"todos": []}}], "name": "todo_list"})
        assert err is not None
        assert "outer level" in err
        assert "'todo_list'" in err
        assert '"calls":[{"name":"todo_list","arguments":' in err

    def test_name_only_inside_entry_is_unchanged(self):
        name, args, err = resolve_underlying_call({"calls": [{"name": "todo_list", "arguments": {}}]})
        assert (name, args, err) == ("todo_list", {}, None)


class TestEntryLevelArgument:
    def test_known_parameter_beside_arguments_is_diagnosed_with_corrected_payload(self):
        payload = {"calls": [{"name": "todo_list", "arguments": {}, "todos": [{"content": "x", "status": "pending"}]}]}
        _, _, err = resolve_underlying_call(payload)
        assert err is not None
        assert "'todos'" in err
        assert 'inside "arguments"' in err
        assert '"arguments":{"todos":[' in err

    def test_unknown_key_beside_arguments_is_rejected_by_name(self):
        payload = {"calls": [{"name": "todo_list", "arguments": {}, "action": "poll"}]}
        _, _, err = resolve_underlying_call(payload)
        assert err is not None
        assert "'action'" in err
        assert "not a parameter of 'todo_list'" in err

    def test_clean_entry_still_resolves(self):
        name, args, err = resolve_underlying_call(
            {"calls": [{"name": "todo_list", "arguments": {"todos": []}}]}
        )
        assert err is None
        assert name == "todo_list"
        assert args == {"todos": []}
