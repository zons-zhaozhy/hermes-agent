"""The per-file subprocess keeps the caller's NO_PROXY entries beside the loopback ones.

The runner used to overwrite NO_PROXY with the three loopback hosts. On a dev box
whose system proxy is down, a caller who exports ``NO_PROXY='*'`` so that the
pm tests' real ``uv sync`` can reach PyPI directly had that intent discarded, and
every ``test_plugins_*`` file that installs a temp project errored in setup —
which read as "these tests cannot run here" instead of "the runner dropped the
caller's setting".
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_RUNNER_PATH = REPO_ROOT / "scripts" / "run_tests_parallel.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_tests_parallel", _RUNNER_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_loopback_hosts_are_always_present() -> None:
    runner = _load_runner()
    value = runner.loopback_no_proxy(None)
    assert {"127.0.0.1", "::1", "localhost"} <= set(value.split(","))


def test_caller_entries_survive_and_duplicates_collapse() -> None:
    runner = _load_runner()
    value = runner.loopback_no_proxy("*, localhost, .corp.example ,")
    assert value.split(",") == ["127.0.0.1", "::1", "localhost", "*", ".corp.example"]
