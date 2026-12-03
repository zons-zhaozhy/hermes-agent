"""guards.scratch_value 子护栏（用户 2026-12-03 点名）回归测试。

用户原话：「不要滥用临时目录，容易被清理掉，有些脚本程序、可复用的、后续有价值的，不应该
随意写在临时目录下」「每次试图写临时目录时要考虑清楚，是否真的没有复用的价值」。

现状（实测）：框架三处把临时目录一律当豁免区（pre_write.py:338 / batch_write.py:22 /
duplicate_check.py:128），零处反问「这文件有没有复用价值」；而 scratch 目录按闲置时长自动
清理（hermes_constants.SCRATCH_MAX_IDLE_HOURS）。~/.hermes/cache/scratch/ml_s8/run_187_smoke.sh
自带「用法：run_187_smoke.sh <运行线> <标签>」说明，是设计成反复用的脚本，却放在 24h 清理区。

契约：写工具（write_file/patch）目标在临时区且为脚本后缀（.py/.sh/.sql）时，做一次语义判定
「这是带参数/用法/业务逻辑的可复用脚本，还是一次性探针」：
  - 判可复用 → advisory 提醒落点改到仓库，并点名当前目录会被自动清理；
  - 判一次性 / 判不出 / 非脚本后缀 / 目标不在临时区 → 不出声。
「可复用与否」是开放集语义，禁止后缀+关键词词表猜（用户 0915/1028/1203 三次否决枚举）。
"""

import pytest

from plugins.guards import scratch_value as sv


_SCRIPT = "#!/usr/bin/env bash\n# 187 环境冒烟\n# 用法：run_187_smoke.sh <运行线> <标签>\nset -uo pipefail\ncd repo\npython x.py \"$1\"\n"
_PROBE = "import sqlite3\nprint(sqlite3.connect(':memory:').execute('select 1').fetchone())\n"


def _judge(monkeypatch, reusable: bool):
    from plugins import _llm_judge
    from plugins._llm_judge import TypedDecision

    monkeypatch.setattr(
        _llm_judge, "llm_decision_typed",
        lambda **kw: TypedDecision(reusable, probability=0.95, confidence="high"),
    )


def test_reusable_script_in_scratch_is_flagged(tmp_path, monkeypatch) -> None:
    """带用法说明的脚本写进 scratch → 拦下提醒落点，点名自动清理。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sv, "_scratch_dir", lambda: str(tmp_path / "cache" / "scratch"))
    _judge(monkeypatch, reusable=True)
    target = str(tmp_path / "cache" / "scratch" / "ml_s8" / "run_187_smoke.sh")
    r = sv.check_write("write_file", {"path": target, "content": _SCRIPT})
    assert r is not None
    assert r["action"] == "block"
    assert "自动清理" in r["message"] and "scripts/" in r["message"]


def test_one_off_probe_in_scratch_stays_silent(tmp_path, monkeypatch) -> None:
    """一次性探针写进 scratch → 不出声（探针是临时区的合法用途）。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sv, "_scratch_dir", lambda: str(tmp_path / "cache" / "scratch"))
    _judge(monkeypatch, reusable=False)
    target = str(tmp_path / "cache" / "scratch" / "probe_db.py")
    assert sv.check_write("write_file", {"path": target, "content": _PROBE}) is None


def test_non_script_file_in_scratch_stays_silent(tmp_path, monkeypatch) -> None:
    """日志/JSON/截图等非脚本后缀 → 不判定、不出声。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sv, "_scratch_dir", lambda: str(tmp_path / "cache" / "scratch"))
    keys: list = []
    from plugins import _llm_judge
    from plugins._llm_judge import TypedDecision

    def spy(**kw):
        keys.append(kw.get("true_key"))
        return TypedDecision(True, probability=0.9, confidence="high")

    monkeypatch.setattr(_llm_judge, "llm_decision_typed", spy)
    for name in ("runs.log", "out.json", "shot.png", "notes.md"):
        target = str(tmp_path / "cache" / "scratch" / name)
        assert sv.check_write("write_file", {"path": target, "content": "x"}) is None
    assert keys == []


def test_script_in_repo_stays_silent(tmp_path, monkeypatch) -> None:
    """目标在仓库内 → 不是本护栏的事，不判定。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sv, "_scratch_dir", lambda: str(tmp_path / "cache" / "scratch"))
    _judge(monkeypatch, reusable=True)
    repo_script = str(tmp_path / "repo" / "scripts" / "run_smoke.sh")
    assert sv.check_write("write_file", {"path": repo_script, "content": _SCRIPT}) is None


def test_judge_unavailable_stays_silent(tmp_path, monkeypatch) -> None:
    """判定通道故障（None）→ 不出声（advisory 护栏 fail-open）。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sv, "_scratch_dir", lambda: str(tmp_path / "cache" / "scratch"))
    from plugins import _llm_judge
    from plugins._llm_judge import TypedDecision

    monkeypatch.setattr(_llm_judge, "llm_decision_typed", lambda **kw: TypedDecision(None))
    target = str(tmp_path / "cache" / "scratch" / "s" / "run.sh")
    assert sv.check_write("write_file", {"path": target, "content": _SCRIPT}) is None
