"""Shared fixtures for guard tests."""

from __future__ import annotations

import pytest


@pytest.fixture
def tmp_path_is_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Treat every ``tmp_path`` target in this test as a workspace file.

    pytest's ``tmp_path`` lives in the OS temp dir, which the guards classify as a
    throwaway location and exempt from the investigation contract and from
    read-before-write. Tests about those two contracts use ``tmp_path`` as a stand-in
    for a workspace file, so they pin the classification; tests about the throwaway
    exemption itself do not request this fixture and get the real classifier.
    """
    import plugins.guards.terminal_semantics as semantics_module
    import plugins.read_think_gate.gate as gate_module
    import plugins.read_think_gate_terminal as terminal_module
    from plugins.guards import pre_write

    not_scratch = lambda _path: False  # 一行否定谓词,无需具名
    monkeypatch.setattr(semantics_module, "path_is_scratch", not_scratch)
    monkeypatch.setattr(terminal_module, "_target_is_scratch", not_scratch)
    monkeypatch.setattr(gate_module, "_target_is_scratch", not_scratch)
    monkeypatch.setattr(pre_write, "_target_is_scratch", not_scratch)
