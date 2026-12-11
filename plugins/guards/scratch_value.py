"""guards.scratch_value — 可复用脚本不得落在自动清理的临时区（advisory）。

规则来源：用户 2026-12-03 原话「不要滥用临时目录，容易被清理掉，有些脚本程序、可复用的、
后续有价值的，不应该随意写在临时目录下」「每次试图写临时目录时要考虑清楚，是否真的没有
复用的价值」。

实测背景：框架三处把临时目录一律当豁免区（pre_write / batch_write / duplicate_check 的
scratch 豁免），零处反问「这文件有没有复用价值」；而 scratch 按闲置时长自动清理
（hermes_constants.SCRATCH_MAX_IDLE_HOURS）。~/.hermes/cache/scratch/ml_s8/run_187_smoke.sh
自带「用法：run_187_smoke.sh <运行线> <标签>」，是设计成反复用的脚本，却放在清理区。
用户此前把同一条规则写进记忆，当天即复发——只写规则文字不机制化必塌，故做成本护栏。

判定边界：
  - 只看写工具（write_file / patch）目标在临时区、且为脚本后缀（.py/.sh/.sql）的调用；
  - 「可复用还是一次性探针」是开放集语义，走一次 LLM 判定，禁止关键词词表猜
    （用户 0915/1028/1203 三次否决枚举式意图判断）；
  - 判可复用 → 提醒（并入 _ADVISORY_SUB_GUARDS，不否决调用）；判不出 → 不出声。
  - 临时区的定义复用 terminal_semantics.path_is_scratch（唯一定义，不重述）。

Contract:
  Preconditions: plugin 系统提供 pre_tool_call 钩子，kwargs 携带 tool_name/args。
  Postconditions: 命中「临时区脚本 + 判可复用」→ 返回 {"action":"block",...}（由 guards
    总入口按 advisory 定级并入工具结果，不否决）；其余一律 None；绝不 raise。
  Invariants: 永不对临时区之外的目标出声；永不因后缀 alone 出声。
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from plugins.guards.terminal_semantics import path_is_scratch

logger = logging.getLogger(__name__)

_SCRIPT_SUFFIXES = (".py", ".sh", ".sql")
# 真机实测（2026-12-04 00:31，zai glm-5.3-flash）：首次判定 8.8s（进程内一次性的 logprobs 探测
# 回退，两次调用），稳态 0.8~1.1s。取 12s 与 auxiliary.reply_side_guards.timeout 对齐，
# 覆盖首次调用；超时按判不出（fail-open），不拦。
_JUDGE_DEADLINE_SECS = 12.0

_JUDGE_SYSTEM = (
    "你是脚本价值审查员。下面是将要写入临时目录的一个脚本文件。判断它是「可复用脚本」"
    "还是「一次性探针」。可复用脚本的特征：带命令行参数或用法说明、封装了某个环境的"
    "启动/冒烟/构建/部署/数据修复流程、引用了具体仓库或业务模块、后续同类任务还会再跑。"
    "一次性探针的特征：查一个值就完、只为回答当前这一个问题、没有参数、不会再用。"
    "只回答 JSON：{\"reusable\": true} 或 {\"reusable\": false}"
)


def _scratch_dir() -> str:
    """本 profile 的 scratch 目录（仅用于提醒文案里点名会被清理的目录）。

    Contract:
      Postconditions: 返回绝对路径字符串；解析失败返回空串；绝不 raise
    """
    try:
        from hermes_constants import get_scratch_dir

        return str(get_scratch_dir(prune=False))
    except Exception:
        logger.warning("guards.scratch_value: scratch dir 解析失败", exc_info=True)
        return ""


def _judge_reusable(content: str) -> Optional[bool]:
    """一次「可复用 / 一次性」语义判定。

    Contract:
      Preconditions: content 非空
      Postconditions: True/False/None（判不出或超时为 None）；绝不 raise
    """
    from concurrent.futures import ThreadPoolExecutor
    from concurrent.futures import TimeoutError as FutureTimeout
    from contextvars import copy_context

    from plugins._llm_judge import llm_decision_typed

    def _once():
        return llm_decision_typed(
            task="reply_side_guards", system=_JUDGE_SYSTEM, text=content[:4000], true_key="reusable",
        )

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scratch-value-judge")
    try:
        # submit 不带上下文：多配置档主机上判定线程会丢掉配置档绑定而取不到密钥。
        decision = pool.submit(copy_context().run, _once).result(timeout=_JUDGE_DEADLINE_SECS)
    except FutureTimeout:
        logger.warning("guards.scratch_value: 可复用判定超时，按判不出处理")
        return None
    except Exception:
        logger.warning("guards.scratch_value: 可复用判定异常", exc_info=True)
        return None
    finally:
        pool.shutdown(wait=False)
    return getattr(decision, "verdict", None)


def check_write(tool_name: str, args: Any) -> Optional[dict[str, Any]]:
    """写调用入口：临时区脚本且判可复用 → 提醒；其余 None。

    Contract:
      Preconditions: tool_name 为工具名；args 为该调用参数（通常为 dict）
      Postconditions: 非 write_file/patch、目标不在临时区、非脚本后缀、判不出 → None；
                      判可复用 → {"action":"block","message":...}；绝不 raise
    """
    if tool_name not in ("write_file", "patch") or not isinstance(args, dict):
        return None
    path = str(args.get("path", args.get("file_path", "")) or "")
    if not path or not path.endswith(_SCRIPT_SUFFIXES) or not path_is_scratch(path):
        return None
    content = str(args.get("content", args.get("new_string", "")) or "")
    if not content.strip():
        return None
    reusable = _judge_reusable(content)
    if reusable is not True:
        return None
    name = os.path.basename(path)
    where = _scratch_dir() or "临时目录"
    logger.warning("guards.scratch_value: 临时区脚本判可复用 → 提醒改落点 [%s]", path)
    return {
        "action": "block",
        "message": (
            f"[scratch-value] {name} 是会反复用的脚本，却写在会被自动清理的临时区"
            f"（{where}，闲置到期即删；此前 perm-scan-v2.py 等三个脚本已这样丢过）。"
            f"一次性的探针放这里没问题；要留的脚本放进对应仓库：通用工具进 scripts/ 或 tools/，"
            f"与某次验证绑定的脚本和基准快照进该仓库 sources/ 并注明来源。"
            f"本次调用照常执行——若你判断它确实是一次性的，忽略本条；否则请移到仓库后再用。"
        ),
    }


def _on_pre_tool_call(**kwargs: Any) -> Optional[dict[str, Any]]:
    """pre_tool_call 钩子。

    Contract:
      Preconditions: kwargs 含 tool_name/args
      Postconditions: 等价于 check_write(tool_name, args)；任何异常放行并记日志
    """
    try:
        return check_write(str(kwargs.get("tool_name", "")), kwargs.get("args"))
    except Exception:
        logger.warning("guards.scratch_value: 检查异常，放行", exc_info=True)
        return None


def register(ctx) -> None:
    """注册 pre_tool_call 钩子（guards 总入口按子护栏名调用）。"""
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    logger.info("guards.scratch_value registered——临时区可复用脚本落点提醒就绪")
