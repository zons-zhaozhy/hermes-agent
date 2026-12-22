"""guards —— L2 写入质量护栏套件（收拢统一入口）。

前身 6 个独立插件目录(tool-blacklist / four-axis-guard / pre-write-guard /
duplicate-check / source_code_write_guard / coding-standards-guard)收拢为
单一套件:一个 plugin.yaml、config 里一个开关 ``guards``。子模块职责:

  write_run_split 改完先检查——带语法错误的文件不拿去跑(运行类命令 block)
  post_write_run 改完必跑+契约先行——改过的源码没跑过点名它的检查就换文件时提醒;
                  首次写源码而会话里没写过测试也没跑过测试时提醒(均提醒级)
  tool_blacklist  L0 必败工具机械黑名单(codegraph 非 hermes 仓→gitnexus、
                  memory 批量 op→逐条)
  four_axis       四轴闸门副防线(marker 与主闸门 ReadThinkGate 对齐)
  pre_write       先读后写门禁(write/patch/execute_code 前必须 read_file)
  test_probe      写测试前先探测门禁(测试导入的仓库内模块须在本会话跑成功过)
  branch_gate     分支/工作树创建门禁(登记表 docs/BRANCH_REGISTRY.yaml 未启用则零行为)
  duplicate_check 新建文件前置查重
  source_write    terminal 绕过 patch 直写源码拦截(sed -i/cat >/python -c)
  patch_first     修改通道纪律拦截(terminal/execute_code 中的 sed 写与
                  Python open 写形态,无论目标是否源码)
  coding_standards AST 编码规范事前拦截(R001~R022) + preflight.py 写前预检
  scope_gate      新增产物授权闸门(仓库内新开目录树须当轮用户原话授权)
  skill_pruned_gate 技能剪枝机械拦截(skill_view 查得 [SKILL_PRUNED] 占位符
                  且未重载全文期间拦写通道)+在岗状态行(注入段可见 import 失败名单)

包内非护栏模块(不在 _SUB_GUARD_NAMES,无 pre_tool_call 注册):
  terminal_semantics 重定向写语义唯一事实源(供各守卫复用判定)
  session_policy   会话→platform 与 cron 豁免判定唯一事实源
  dynamic_tips    动态提示段渲染器(消费拦截账本生成高频教训段)

分层依据与裁定规则见 docs/guard-system-architecture.md。

Contract:
  Preconditions: plugin system 提供 pre_tool_call / post_tool_call 钩子。
  Postconditions: 每个子模块的 register 被调用一次;任一子模块 import
    失败仅记录日志,不拖垮其余子模块(独立降级)。
  Invariants: 子模块代码为纯移动,检测逻辑与迁移前逐字一致。
"""

import importlib
import logging
from typing import Any, Mapping

from plugins._advisory import advisory_ctx
from plugins.guards import session_policy

logger = logging.getLogger(__name__)

# 逐个导入: 任一子模块 import 失败仅记录日志并跳过(独立降级,见模块 Contract)——
# 单条 from-import 会让一个 ImportError 连坐全套守卫(2026-10-21 审计发现)。
# 常量供导入循环与在岗状态行共用(单一事实源)。
_SUB_GUARD_NAMES = ("tool_blacklist", "four_axis", "pre_write", "duplicate_check", "source_write",
                    "patch_first", "coding_standards", "diff_debt", "casebook_gate", "batch_write",
                    "scope_gate", "groundbreaking_gate", "slow_search", "db_target_audit",
                    "plain_vocab", "experience_gate", "skill_pruned_gate", "watch_pattern",
                    "scratch_value", "branch_gate", "test_probe", "write_run_split", "post_write_run")
_LOADED: list[tuple[str, Any]] = []
for _name in _SUB_GUARD_NAMES:
    try:
        _LOADED.append((_name, importlib.import_module(f"plugins.guards.{_name}")))
    except Exception:
        logger.warning("guards: 子模块 %s import 失败,独立降级跳过", _name, exc_info=True)

_SUB_GUARDS = tuple(_LOADED)

# 按效果/授权/可撤回定性:下列子检查防的是工作习惯或文本长相,写错可改回——检查照跑、
# 结论并入工具结果,不再否决调用(见 plugins._advisory)。写库、对外请求、授权闸门类不在其中。
_ADVISORY_SUB_GUARDS = frozenset({
    "tool_blacklist", "four_axis", "pre_write", "duplicate_check", "source_write", "patch_first",
    "coding_standards", "diff_debt", "casebook_gate", "batch_write", "groundbreaking_gate",
    "slow_search", "plain_vocab", "experience_gate", "skill_pruned_gate", "watch_pattern",
    "scratch_value", "test_probe", "post_write_run",
})

# 事前注入段:六个子护栏与必败黑名单此前只有拦截、无前置提示——实测同一轮里
# 反复被拦(每拦一次=一轮 API 白跑)。段文本已外置为段库 prompt_sections/sections.json
# (单一事实源, 见 plugins/prompt_sections.py):渲染器每次读盘取最新, 故段文本修改
# 对新会话立即生效, 对在跑的会话由 section_reinjection 通道按版本指纹补注。
# 段文本与子护栏实现逐条同源:判据、阈值、豁免、后果一一对应, 检错逻辑零改动。

# 子代理与批处理会话无写代码主循环,段体诱导空转——按 platform 跳过(同
# scientific-programming-guard 口径)。
_EXCLUDED_PLATFORMS = frozenset({"subagent", "batch"})


def _guards_status_line() -> str:
    """在岗状态行——子护栏 import 失败从「仅日志」升级为「注入段可见」。

    Contract:
      Postconditions: 全员在岗返回一行确认；有缺失返回缺失名单+后果提示；
        渲染异常返回空串(fail-open, 不影响段本体)。
    """
    try:
        loaded = {name for name, _ in _LOADED}
        missing = [n for n in _SUB_GUARD_NAMES if n not in loaded]
        if missing:
            return (
                f"\n[guards 在岗 {len(loaded)}/{len(_SUB_GUARD_NAMES)}] 缺失子护栏: "
                f"{', '.join(missing)}（import 失败已独立降级,对应拦截本会话不生效,"
                f"被问守卫状态时必须如实报告此名单）"
            )
        return f"\n[guards 在岗 {len(loaded)}/{len(_SUB_GUARD_NAMES)}] 全部子护栏已加载"
    except Exception:
        logger.warning("guards: status line render failed", exc_info=True)
        return ""


def _render_preflight_section(session_info: Mapping[str, Any]) -> str:
    """渲染写前功课段（读段库取最新；排除平台返回空段）。

    Contract:
      Preconditions: session_info 为 core 冻结的只读映射,含 platform 键。
      Postconditions: 常规会话返回段库内 guards_preflight 文本+在岗状态行
        +动态提示段（拦截账本聚合,fail-open）；排除平台返回 ""。
    """
    if str(session_info.get("platform") or "") in _EXCLUDED_PLATFORMS:
        return ""
    from plugins.prompt_sections import load_section  # 延迟导入: 仅段渲染路径需要

    # 动态提示段: 近 7 天高频拦截签名→一句话正解（双保险闭环——事后拦截
    # 的教训回流事前提示,新会话第一次就做对）。任何数据面故障返回空串。
    from plugins.guards import dynamic_tips

    return (
        load_section("guards_preflight")
        + _guards_status_line()
        + dynamic_tips.render(session_info)
    )


def _render_blacklist_section(session_info: Mapping[str, Any]) -> str:
    """渲染必败调用黑名单段（读段库取最新；排除平台返回空段）。

    Contract:
      Preconditions: session_info 含 platform 键。
      Postconditions: 常规会话返回段库内 tool_blacklist 文本；排除平台返回 ""。
    """
    if str(session_info.get("platform") or "") in _EXCLUDED_PLATFORMS:
        return ""
    from plugins.prompt_sections import load_section

    return load_section("tool_blacklist")


def register(ctx: Any) -> None:
    """套件入口——逐子护栏注册 + 注册文件型段(单个失败不连坐)。"""
    session_policy.register(ctx)
    for name, mod in _SUB_GUARDS:
        try:
            # 习惯类子检查走提醒代理:pre_tool_call 仍执行,拦截结论并入工具结果。
            target = advisory_ctx(ctx, guard_name=name) if name in _ADVISORY_SUB_GUARDS else ctx
            mod.register(target)
        except Exception:
            logger.warning("guards: sub-guard %s failed to register", name, exc_info=True)
    try:
        ctx.register_system_prompt_section("guards_preflight", _render_preflight_section)
        ctx.register_system_prompt_section("tool_blacklist", _render_blacklist_section)
    except Exception:
        logger.warning("guards: prompt section failed to register", exc_info=True)


def preflight(paths):
    """写前预检便捷入口(等价 preflight.py CLI)。"""
    from plugins.guards.preflight import main

    return main(["preflight", *paths])
