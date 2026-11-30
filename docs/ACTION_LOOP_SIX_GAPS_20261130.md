# 行动循环六缺口改造：规划与落地记录（2026-11-30）

目标：把「感知够用 → 定向单列 → 行动 → 外部硬核实、动手前写判据、目标入环」从
规则文字升级为机器机制。改造重心在 harness/接口层，不在提示词层。
本文是当轮改造的架构规划（SSOT=代码与测试，本文只记录决策与判据）。

## 规划原则

1. 能机械改写的就自动改写，不拦（架构文档既有规矩）——拦下来的每一类先看
   「修正方式能否从被拦内容直接推出」，能推出就改成自动补齐后放行。
2. 原意图不变：改闸门只修误判，不放松真写拦截（例：sed 无文件操作数=只读过滤
   放行，带文件操作数或重定向照拦）。
3. 提醒优先于拦截：目标层/判据层的缺口用非阻断注入，封顶防噪；停不停由模型
   结合用户意图判断。
4. 核心文件改动先写失败用例再改（先红后绿）。
5. 每条新判据都有正负例测试，负例进护栏负例覆盖棘轮（test_guards_negative_coverage）。

## 六项落地对照表

| # | 缺口（近 14 天账本证据） | 落点 | 改法 | 判据（如何核验） |
|---|---|---|---|---|
| 一 | 同回合重复拦截 224 次，被拦内容可机械修正却退回模型 | plugins/guards/terminal_semantics.py、source_write.py、pre_write.py | 修 4 处误拦：①sed 只读过滤（无文件操作数且无文件重定向）放行；②就地编辑匹配前抹掉 python 脚本体（脚本内正则字样不再是命令）；③本会话写过的文件免重读（写入返回值即内容）；④execute_code 目录字面量不计入写入目标 | tests/plugins/test_guard_false_positive_fixes.py 先红后绿；账本同回合重复拦截数下降 |
| 二 | todo_list 578 次调用 105 次被拒（缺编号 50/缺状态 6/缺内容 9/文本形态 20） | tools/todo_tool.py、tools/arg_coercion.py | 条目必填清空（存储层校验兜底）；缺编号按 t1、t2… 顺序自动生成；只给编号+状态=沿用旧内容的状态更新；参数转换层按 schema 属性对号：竖线记录→对象、多行→多条、裸标量→内容 | tests/tools/test_todo_arg_autofill.py 先红后绿；账本 todo 被拒趋近 0 |
| 三 | 架构文档写回调超时 30→5，实际配置仍 30（从未落过） | ~/.hermes/config.yaml | hermes config set plugins.hook_callback_timeout 5 | hermes config get 返回 5 |
| 四 | 「预计结果和成功判据」只是规则文字，无机器检查 | plugins/brief_before_act/__init__.py | 亮牌注入文本补第四要素「判据」（做到什么算成/看到什么算错/最后一步怎么核实），缺了提醒一次不拦 | tests/plugins/test_brief_before_act.py |
| 五 | 无任何机制质疑目标本身 | plugins/discipline/goal_recheck.py（新） | 同一 user 任务窗口 ≥3 个含拦截/报错痕迹的工具回合、且窗口内无「判据」复盘 → 非阻断注入重述目标要求；每会话 cap 2 | tests/plugins/test_goal_recheck.py 正负例 7 条 |
| 六 | ①后台/子代理结果未消费即收尾；②被拦时账目留内存蒸发 | plugins/discipline/result_consumption_guard.py、blocked_debt_rescue.py（新） | ①proc_ id 出现在工具结果且此后无 assistant 引用 + 最近回复含完成措辞 → 注入先取回结果再收尾；②有拦截痕迹+口头挂账+窗口无 todo 快照 → 注入当轮落账或当轮处置 | tests/plugins/test_result_and_debt_rescue_guards.py 正负例 10 条 |

## 已核实不动的部分

- todo_debt（finish_guard/todo_debt.py）覆盖「模型自己登记进 todo_list 的账」的
  跨会话消费——保留，本轮只补「被拦账目从未落盘」的捞回（blocked_debt_rescue）。
- persistence_enforcer / lazy_blocker 的「继续做」方向保留，goal_recheck 是它的
  停阀（反向），二者共存。
- 拦截里的不可机械修正项（语义类，如病例库未查、四轴缺失）维持拦截，不自动放行。

## 边界与后续核验口径

- 账本验证口径（改后观察窗口）：outcomes.db 近 14 天 blocked 中同回合重复数、
  todo_list 被拒数；命令：sqlite3 ~/.hermes/outcomes.db（tool_outcomes 表）。
- result_consumption_guard 只覆盖 proc_ 前缀后台进程 id；delegate 子代理结果
  的机械指纹（任务 id 形态）待首个真实样本后补，当前为未查证边界。
- tests/acp_adapter、tests/gateway 等 57 个收集错误为环境缺依赖（acp、lark_oapi
  未安装），与本轮改动无关，基线核对见会话记录（HEAD 干净 worktree 同样失败）。
