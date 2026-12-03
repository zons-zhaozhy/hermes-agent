"""Memory-bounded recycling: a language server that never goes idle must not grow without bound.

Several sessions take turns editing in one workspace, so the idle reaper never fires, and the server
process keeps every type it has ever loaded (a multi-GiB pyright on a large monorepo).  A client whose
process exceeds ``max_rss_mb`` is replaced on the next sweep — but only while no caller holds it.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from agent.lsp import manager as manager_mod
from agent.lsp.manager import DEFAULT_MAX_RSS_MB, LSPService
from agent.lsp.servers import SERVERS, ServerContext, ServerDef, SpawnSpec
from agent.lsp.workspace import clear_cache

MOCK_SERVER = str(Path(__file__).parent / "_mock_lsp_server.py")


@pytest.fixture
def mock_pyright():
    idx = next(i for i, s in enumerate(SERVERS) if s.server_id == "pyright")
    original = SERVERS[idx]

    def _spawn(root: str, ctx: ServerContext) -> SpawnSpec:
        return SpawnSpec(command=[sys.executable, MOCK_SERVER], workspace_root=root, cwd=root,
                         env={"MOCK_LSP_SCRIPT": "errors"}, initialization_options={})

    SERVERS[idx] = ServerDef(
        server_id="pyright", extensions=original.extensions, resolve_root=lambda fp, ws: ws,
        build_spawn=_spawn, seed_first_push=False, description="mock pyright",
    )
    clear_cache()
    yield
    SERVERS[idx] = original
    clear_cache()


def _service(max_rss_mb: float = DEFAULT_MAX_RSS_MB) -> LSPService:
    return LSPService(enabled=True, wait_mode="document", wait_timeout=3.0, install_strategy="manual",
                      idle_timeout=600.0, max_rss_mb=max_rss_mb)


def _project(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "x.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()  # the workspace trust gate requires a project root
    return tmp_path


def _sweep(svc: LSPService) -> None:
    svc._loop.run(svc._reap_idle_once(), timeout=10.0)


def test_oversized_unheld_client_is_replaced_and_respawns(mock_pyright, tmp_path, monkeypatch):
    root = _project(tmp_path)
    svc = _service()
    try:
        assert svc.get_diagnostics_sync(str(root / "x.py"), delta=False), "a spawned server must report"
        (key,) = svc._clients
        proc = svc._clients[key]._proc
        monkeypatch.setattr(manager_mod.LSPClient, "rss_bytes", lambda self: 2 * 1024 ** 3)

        _sweep(svc)

        assert key not in svc._clients and key not in svc._last_used
        assert proc.returncode is not None, "oversized server process must have exited"
        assert svc.get_diagnostics_sync(str(root / "x.py"), delta=False), "next use must respawn"
        (key2,) = svc._clients
        assert svc._clients[key2]._proc is not proc
    finally:
        svc.shutdown()


def test_oversized_client_held_by_a_caller_survives_the_sweep(mock_pyright, tmp_path, monkeypatch):
    root = _project(tmp_path)
    svc = _service()
    try:
        assert svc.get_diagnostics_sync(str(root / "x.py"), delta=False), "a spawned server must report"
        (key,) = svc._clients
        client = svc._clients[key]
        proc = client._proc
        monkeypatch.setattr(manager_mod.LSPClient, "rss_bytes", lambda self: 2 * 1024 ** 3)

        client._active += 1
        _sweep(svc)
        assert svc._clients.get(key) is client, "a client a caller is working on must not be recycled"

        client._active -= 1

        async def _arm_pending() -> asyncio.Future:
            fut = asyncio.get_running_loop().create_future()
            client._pending[999] = fut
            return fut

        svc._loop.run(_arm_pending())
        _sweep(svc)
        assert svc._clients.get(key) is client, "a client with a request in flight must not be recycled"
        assert proc.returncode is None

        client._pending.clear()
        _sweep(svc)
        assert key not in svc._clients, "once released it is recycled on the next sweep"
    finally:
        svc.shutdown()


def test_client_under_the_limit_is_kept(mock_pyright, tmp_path, monkeypatch):
    root = _project(tmp_path)
    svc = _service()
    try:
        assert svc.get_diagnostics_sync(str(root / "x.py"), delta=False), "a spawned server must report"
        (key,) = svc._clients
        proc = svc._clients[key]._proc
        monkeypatch.setattr(manager_mod.LSPClient, "rss_bytes", lambda self: 64 * 1024 ** 2)

        _sweep(svc)

        assert svc._clients.get(key) is not None and proc.returncode is None
    finally:
        svc.shutdown()


def test_limit_zero_disables_recycling(mock_pyright, tmp_path, monkeypatch):
    root = _project(tmp_path)
    svc = _service(max_rss_mb=0.0)
    try:
        assert svc.get_diagnostics_sync(str(root / "x.py"), delta=False), "a spawned server must report"
        (key,) = svc._clients
        proc = svc._clients[key]._proc
        monkeypatch.setattr(manager_mod.LSPClient, "rss_bytes", lambda self: 2 * 1024 ** 3)

        _sweep(svc)

        assert svc._clients.get(key) is not None and proc.returncode is None
    finally:
        svc.shutdown()


def test_rss_of_a_dead_process_is_unknown_not_zero():
    from agent.lsp.client import LSPClient

    client = LSPClient(server_id="pyright", workspace_root="/nonexistent", command=["true"])
    assert client.rss_bytes() is None
    assert client.quiescent() is True


@pytest.mark.parametrize("raw, expected_mb", [
    ("2048", 2048.0),
    (None, DEFAULT_MAX_RSS_MB),
    ("not-a-number", DEFAULT_MAX_RSS_MB),
    (-5, -5.0),  # passed through; the constructor clamps negatives to 0 (= off)
])
def test_config_limit_parsing(monkeypatch, raw, expected_mb):
    import hermes_cli.config as hc

    captured: dict = {}

    def _capture(self, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(hc, "load_config_readonly",
                        staticmethod(lambda: {"lsp": {} if raw is None else {"max_rss_mb": raw}}))
    monkeypatch.setattr(LSPService, "__init__", _capture)
    LSPService.create_from_config()
    assert captured["max_rss_mb"] == expected_mb
