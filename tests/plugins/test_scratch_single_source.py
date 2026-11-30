"""One definition of a throwaway location, shared by every guard that needs it.

Guards differ in *policy* (the investigation gate exempts throwaway targets only; the
source-write guard also exempts generated directories), but they must not differ in the
*base set*: the shell scratch prefixes, the OS temp dir and this profile's cache/scratch.
Two hand-maintained copies of that set already drifted (one missed /dev/shm and
symlink-resolved temp paths).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from plugins.guards.source_write import _is_safe_path
from plugins.guards.terminal_semantics import path_is_scratch
from plugins.read_think_gate_terminal import _target_is_scratch

THROWAWAY = (
    "/tmp/probe_ledger.py",
    "/dev/shm/run/out.log",
    os.path.join(tempfile.gettempdir(), "hermes-verify-x.py"),
    os.path.join(os.environ["HERMES_HOME"], "cache", "scratch", "probe.py"),
    "/tmp/../tmp/probe_ledger.py",
)


def test_throwaway_locations_share_one_definition() -> None:
    for path in THROWAWAY:
        assert path_is_scratch(path) is True, path
        assert _target_is_scratch(path) is True, path
        assert _is_safe_path(path) is True, path


def test_workspace_paths_are_not_throwaway() -> None:
    for path in ("", "   ", "/repo/work/src.py", "/var/log/app.log", os.path.join(os.environ["HERMES_HOME"], "config.yaml")):
        assert path_is_scratch(path) is False, path
        assert _target_is_scratch(path) is False, path


def test_a_symlink_into_the_temp_dir_is_throwaway(tmp_path: Path) -> None:
    real = tmp_path / "real.py"
    real.write_text("x = 1\n", encoding="utf-8")
    link = tmp_path / "link.py"
    link.symlink_to(real)

    assert path_is_scratch(str(link)) is True


def test_source_write_keeps_its_wider_generated_directory_exemption() -> None:
    assert _is_safe_path("/repo/build/out.py") is True
    assert path_is_scratch("/repo/build/out.py") is False
