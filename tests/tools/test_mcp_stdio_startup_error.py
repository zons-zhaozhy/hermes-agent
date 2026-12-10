"""Deterministic stdio MCP startup failures must park instead of retrying."""

from contextlib import asynccontextmanager

import pytest

from tools.mcp import connection
from tools.mcp.errors import StdioStartupFileMissingError, _classify_mcp_failure, stdio_startup_error


def test_missing_child_entrypoint_is_extracted_and_permanent():
    stderr = (
        "/repo/.venv/bin/python: can't open file '/repo/missing/server.py': "
        "[Errno 2] No such file or directory\n"
    )

    error = stdio_startup_error(stderr)

    assert isinstance(error, StdioStartupFileMissingError)
    assert "/repo/missing/server.py" in str(error)
    assert _classify_mcp_failure(error) == "permanent"


def test_unrecognized_startup_stderr_stays_none():
    assert stdio_startup_error("ordinary diagnostics") is None


@pytest.mark.asyncio
async def test_stdio_transport_promotes_missing_entrypoint_from_child_stderr(monkeypatch):
    """A child that exits before MCP wraps only 'Connection closed'; Hermes must preserve the cause."""
    stderr_tail = (
        "/repo/.venv/bin/python: can't open file '/repo/missing/server.py': "
        "[Errno 2] No such file or directory\n"
    )

    class CapturedStderr:
        sink = object()

        def __init__(self, _log_fh):
            pass

        def close(self, timeout: float = 2.0) -> str:
            return stderr_tail

    @asynccontextmanager
    async def failing_stdio_client(_params, errlog):
        raise RuntimeError("Connection closed")
        yield  # pragma: no cover - making this an async context manager matters

    async def preflight(_name, command, args):
        return command, args

    monkeypatch.setattr("tools.context.require_host_feature", lambda *_a, **_k: None)
    monkeypatch.setattr(connection, "_ensure_mcp_sdk", lambda: True)
    monkeypatch.setattr(connection, "StdioServerParameters", lambda **_kwargs: object())
    monkeypatch.setattr(connection, "stdio_client", failing_stdio_client)
    monkeypatch.setattr(connection, "_connect_inputs", lambda _name, _config: (["python", set(), None], set()))
    monkeypatch.setattr(connection, "_preflight_stdio_command", preflight)
    monkeypatch.setattr(connection, "_write_stderr_log_header", lambda _name: None)
    monkeypatch.setattr(connection, "_StderrTee", CapturedStderr)
    monkeypatch.setattr("tools.mcp.runtime._snapshot_child_pids", set)
    monkeypatch.setattr("tools.mcp.runtime._filter_mcp_children", lambda pids: set())
    monkeypatch.setattr("tools.mcp.runtime._kill_orphaned_mcp_children", lambda: None)

    with pytest.raises(StdioStartupFileMissingError, match="/repo/missing/server.py"):
        await connection.MCPServerTask("srv")._run_stdio(
            {"command": "python", "args": ["/repo/missing/server.py"]})
