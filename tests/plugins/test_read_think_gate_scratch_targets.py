"""read_think_gate 误拦回归：临时目录写入与「分析已写却被清零」。

独立期望来源：
- 临时目录（Hermes 缓存目录、系统 /tmp）里的一次性脚本不是工作成果，没有「目标代码现状」
  可调查；terminal 写这些路径早已豁免（``_scrub_scratch_log_targets``），write_file/patch
  与变量形态 ``tee $T/x.log`` 却没有——同一事实两种口径。
- 分析字数按「本轮写过的最长一段」计：调查证据（只读次数、搜索、四轴）都是本轮累积的，
  只有分析按单条消息算，被拦后补一次读取再来的那一轮就要重写整段分析。
"""
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

AXES = (
    "[根因]|plugins/gate.py:1 → plugins/gate.py:2; 原意图<先调查>: 保持\n"
    "[影响与风险]|agent/turn.py:run:1; 最坏场景+触发; 回滚: revert\n"
    "[方案]|改判定条件，备选与否决理由\n"
    "[验证]|scripts/run_tests.sh tests/plugins/test_x.py 全绿\n"
)
LONG_ANALYSIS = AXES + "目标代码当前逻辑是按单条消息统计字数，相关既有做法是本轮累积，方案对比后取本轮最长。" * 3


def _load_guard() -> ModuleType:
    repo = Path(__file__).resolve().parents[2]
    path = repo / "plugins" / "read_think_gate" / "gate.py"
    spec = importlib.util.spec_from_file_location("read_think_gate_scratch_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["read_think_gate_scratch_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def _fresh_gate(guard: ModuleType, name: str):
    gate = guard.ReadThinkGate(
        guard.ReadThinkGateConfig.from_mapping({
            "use_llm_judge": False, "use_llm_intent_classifier": False,
            "complexity_adaptive": False,
        }),
        session_id=name,
    )
    gate.reset_for_turn("改：修一个判定条件", None)
    gate._intent = guard.INTENT_MODIFY
    return gate


def test_scratch_write_file_needs_no_investigation():
    guard = _load_guard()
    gate = _fresh_gate(guard, "scratch-write")
    scratch = Path(os.environ["HERMES_HOME"]) / "cache" / "scratch" / "probe_a.py"
    blocked = gate.check_batch("先写个只读探针", ["write_file"], [{"path": str(scratch), "content": "print(1)\n"}])
    assert blocked is None  # 期望: 缓存目录里的一次性脚本不是工作成果，不设调查门槛
    assert gate._reasoning_rounds == 0  # 期望: 也不消耗推理轮数


def test_workspace_write_in_same_batch_is_still_blocked_under_its_own_name():
    guard = _load_guard()
    gate = _fresh_gate(guard, "mixed-batch")
    scratch = Path(os.environ["HERMES_HOME"]) / "cache" / "scratch" / "probe_b.py"
    blocked = gate.check_batch(
        "动手",
        ["write_file", "patch"],
        [
            {"path": str(scratch), "content": "print(1)\n"},
            {"path": "/repo/work/src.py", "old_string": "a", "new_string": "b"},
        ],
    )
    assert blocked is not None  # 期望: 工作区文件的修改照拦
    assert "'patch'" in blocked  # 期望: 被拦的是工作区那个工具，不是同批的临时文件


def test_read_only_request_still_refuses_scratch_write():
    """临时位置豁免的只是调查门槛；用户明确只要求只读时，写临时文件同样被拒。"""
    guard = _load_guard()
    gate = _fresh_gate(guard, "scratch-read-only")
    gate._intent = guard.INTENT_READ_ONLY
    scratch = Path(os.environ["HERMES_HOME"]) / "cache" / "scratch" / "probe_c.py"
    blocked = gate.check_batch("随手写个文件", ["write_file"], [{"path": str(scratch), "content": "print(1)\n"}])
    assert blocked is not None  # 期望: 只读意图下写任何文件都拒，临时位置不例外


def test_read_only_terminal_after_a_writing_one_is_not_gated():
    """terminal 只有命令本身写文件时才受控；此前写入一次后整轮只读命令也进拦截判定。"""
    guard = _load_guard()
    gate = _fresh_gate(guard, "terminal-not-sticky")
    assert gate.check_batch("动手", ["terminal"], [{"command": "echo hi > /repo/work/out.txt"}]) is not None
    assert "terminal" in gate._gated_tools  # 期望: 写命令把 terminal 纳入受控集合（分发路径依赖）
    assert gate.check_batch("看一下", ["terminal"], [{"command": "ls /repo/work"}]) is None  # 期望: 只读命令不受控


def test_new_workspace_file_still_needs_investigation():
    guard = _load_guard()
    gate = _fresh_gate(guard, "workspace-new-file")
    blocked = gate.check_batch("动手", ["write_file"], [{"path": "/repo/work/new.py", "content": "print(1)\n"}])
    assert blocked is not None  # 期望: 新建工作区文件仍要走调查


def test_terminal_writing_only_scratch_targets_is_not_a_write_channel():
    guard = _load_guard()
    scratch_log = str(Path(os.environ["HERMES_HOME"]) / "cache" / "scratch" / "out.txt")
    writes = guard._terminal_writes_file
    assert writes(f"python3 /x/probe.py > {scratch_log}") is False  # 期望: 输出落缓存目录不算写通道
    assert writes("T=/tmp/run9; ./run.sh | tee $T/out.log") is False  # 期望: 变量形态的临时日志同享豁免
    assert writes("echo hi > out.txt") is True  # 期望: 工作区重定向仍计写
    assert writes("echo hi > /repo/work/out.txt") is True  # 期望: 绝对路径指向仓库仍计写
    assert writes("sed -i 's/a/b/' src.py") is True  # 期望: 就地编辑不受影响


def test_variable_assigned_scratch_path_redirect_is_not_a_write_channel():
    """``L=<scratch>`` 赋值后 ``> "$L"`` 的目标可解析为 scratch，不再误判写通道。"""
    from plugins.read_think_gate_terminal import _terminal_writes_file

    scratch = Path(os.environ["HERMES_HOME"]) / "cache" / "scratch"
    cmd = (
        "cd /work/ibp-ui; L=" + str(scratch / "build_prod_$(date +%H%M%S)") + ".log; "
        'echo "LOG=$L"; node build > "$L" 2>&1; echo "BUILD_RC=$?"'
    )
    assert _terminal_writes_file(cmd) is False  # 期望: 变量内联后目标是 scratch，不判写


def test_variable_assigned_workspace_path_still_counts_as_write():
    """变量指向工作区路径时不内联豁免，保守判写不变。"""
    from plugins.read_think_gate_terminal import _terminal_writes_file

    cmd = 'cd /repo; L=/repo/work/build.log; node build > "$L" 2>&1'
    assert _terminal_writes_file(cmd) is True  # 期望: 工作区目标照判写


def test_unresolved_variable_redirect_keeps_conservative_verdict():
    """没有可解析赋值的变量重定向维持保守判写（fail-closed）。"""
    from plugins.read_think_gate_terminal import _terminal_writes_file

    cmd = 'node build > "$OUT" 2>&1'
    assert _terminal_writes_file(cmd) is True  # 期望: 未知目标照判写


def test_analysis_written_earlier_in_the_turn_still_counts():
    guard = _load_guard()
    gate = _fresh_gate(guard, "analysis-carry")
    gate.check_batch(LONG_ANALYSIS, ["read_file"], [{"path": "/repo/work/src.py"}])
    gate.check_batch("再看一眼调用方", ["search_files"], [{"pattern": "run(", "path": "/repo"}])
    blocked = gate.check_batch("调查够了，动手", ["write_file"], [{"path": "/repo/work/src.py", "content": "x\n"}])
    assert blocked is None  # 期望: 本轮已写过的分析不因换了一条消息而清零
