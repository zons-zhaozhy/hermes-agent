# 门禁「按词判事」全量审计与替换方案

状态：进行中（2026-12-01 起）。本文是唯一真相源，每完成一个门禁在此更新。
用户令（2026-12-01）：「不是只限于 goal 门禁，是整个电脑上、hermes 体系内的所有门禁体系，都不能用按词判事」。

## 一、定义

**按词判事**（要杜绝的）：拿自然语言文本——模型回复、用户消息、提示词、提交信息、文档正文——用子串、关键词表或正则去**推断意图或认定证据存在**。例：回复里有「要不要我…？」就认定在推责；有「影响面」三个字就认定写了四轴；有「已修复」就认定宣告完成。

**不算按词判事**（保留）：
1. 机器事实核对：文件是否存在、本轮是否调用过读文件、退出码、路径集合、数据库、进程启动时间。
2. 结构化声明解析：只认行首固定前缀的独立行，按键严格解析，再核事实（归约记录是范例）。
3. 判定模型按判据判意图：`plugins/_llm_judge.llm_judge_bool`（缓存、单飞、失败放行并记日志）。
4. 对形式文本做语法级解析：源码语法树、统一差异格式的块头、命令输出格式、命令按 shell 语法切词后的命令名分类。

命令文本匹配（补丁优先、源码直写守卫、灾难删除拦截等）属第 4 类的粗糙实现：它匹配的是命令不是自然语言，但用子串而非语法切词，可被语法改写绕过。列为第二梯队，方案见第五节。

## 二、检测工具

`/Users/stan/.hermes/githooks/word_gate_scan.py`（语法树扫描）：对变量名或形参名落在自然语言名单（final_response、reply、text 等）的文本做子串、正则、前缀匹配即记一处。自测夹具 3/1/0 与预期一致。局限：只认变量名，换名即漏——所以它是下界，必须配合关键词表反查与人工读判定函数。

## 三、盘点（门禁范围）

扫描范围：`~/.hermes/plugins`、`~/.hermes/githooks`、fork 仓 `plugins/`、`hermes_cli/`、`agent/`，共 1848 个文件，命中 542 处；其中门禁范围内（插件与提交前扫描器）约 130 处。带守卫标签的核心插件 23 个，用户目录插件 10 个，提交前扫描器 9 个。

近 7 天工具层拦截量（数据库全量，按首标签）：PreWriteGuard 75、patch-first 64、SourceCodeWriteGuard 53、NO-GUESSING 33、ToolSafety 21、PERSISTENCE-ENFORCER 17、DBSafety 13、CasebookGate 11、TOOL-BLACKLIST 7、ErrorDiscipline 4。

### 3.1 已核实：判定方式正确（保留）

| 门禁 | 判定方式 |
|---|---|
| builder_gate | 判定模型判「提案式收尾」；完成证据用提交哈希等机械事实 |
| yinyang-restate-guard、devil-advocate-audit、guards/scope_gate | 用户消息四维度合并判定，一次调用共享缓存 |
| guards/coding_standards（测试断言级别）、scientific-programming-guard（网络代码识别） | 对写入的源码内容做静态检查，非意图推断 |
| guards/experience_gate（分页缺失） | 对写入的工具说明文本做结构检查 |
| PreWriteGuard、CasebookGate、DBSafety、TOOL-BLACKLIST、dao-recurring-error-guard | 事实核对（本轮是否读过、是否查过病例库、是否确认过表结构、工具名） |
| block_escalation | 升级标记由插件自己注入、调度器按固定前缀识别（结构化标记，非推断） |

### 3.2 已核实：按词判事（要改）

| # | 门禁 | 位置 | 现在怎么做 | 类型 | 替换 |
|---|---|---|---|---|---|
| 1 | reduction-engine-gate | ~/.hermes/plugins | 关键词表判开山与收割 | 证据 | **已完成**：归约记录声明 + 脸编号查结构库 + 回填查本轮改动（v2.0.0，提交 14b390fc） |
| 2 | discipline/no_pushback | plugins/discipline/no_pushback.py:32-40 | 七条正则找「要不要我…？」「请确认一下」「需不需要」，命中即改写回复并拦提问工具 | 意图 | 并入构建者门禁已有的判定（同一件事），删正则 |
| 3 | finish_guard/lazy_blocker | lazy_blocker.py:10-31,57-64 | 拖延词表命中且无「已用/替代通道」等词 → 判偷懒 | 意图 | 判定模型 |
| 4 | guards/four_axis | guards/four_axis.py | 回复里找「影响面/原意图/根因/风险」四个词当证据 | 证据 | 固定前缀的四行声明（`影响面: …` 等），逐行要求非空 |
| 5 | guards/diff_debt | diff_debt.py:64-72,85-87 | 除差异块头外，还认「old_string/前后对照/改动前」等词当差异证据 | 证据 | 只认结构证据：差异围栏、块头、统计行；删词表 |
| 6 | brief_before_act | brief_before_act/__init__.py:33,82-84 | 数「理解/方案/决策/动作」「亮牌」出现次数 | 证据 | 四要素固定前缀声明 |
| 7 | enterprise-quality-gate | __init__.py:37-43,183 | 「企业级/可交付/验收完成」等词 → 认定声称达标 | 意图 | 判定模型判「是否宣称达到交付标准」+ 计分卡文件事实 |
| 8 | pre-response-review | __init__.py:94-123 | 「正则✓」「改前验证✓」等字样与真实工具调用对账 | 证据 | 自检改为声明行，核对改为对改动文件做语法树事实核对 |
| 9 | goal-evidence-gate | ~/.hermes/plugins/goal-evidence-gate/__init__.py:131-161 | 回复含完成字样且无降档字样 → 分类为「宣告完成」 | 意图 | 宣告与否交判定模型；证据状态仍走台账事实 |
| 10 | read_think_gate | gate.py:247-250,419,557-599 | 判定模型为主，不可用时用「修改词表/否决提示词表」兜底判意图 | 意图（兜底） | 兜底改为判定不可用即放行并记日志，删词表兜底 |
| 11 | discipline/persistence_enforcer | persistence_enforcer.py:161 | 「复杂任务」按内容关键词认定 | 意图 | 判定模型或按工具调用数事实触发（已有计数，去掉关键词预筛） |

### 3.3 待读定性（未查证）

discipline 的 jspace_guard、result_consumption_guard、blame_shield、no_guessing 的规则匹配部分；用户目录的 fork-guard、hindsight、hermes-session-reset-policy；核心的 deep-test-gate、engine-invariants、modify_guard、pipeline-guard、quality_auditor、ux-design-guard、terminology-guard、reply-certainty-checker；提交前扫描器里对提交信息做判断的 exaggeration_scan、appname_iron_rule_check（`[appname-review]` 跳过标记属结构化豁免）。

### 3.4 第二梯队：命令文本匹配

patch-first、SourceCodeWriteGuard、ToolSafety、DBSafety 的命令识别部分：对终端命令做子串匹配。方向：按 shell 语法切词（shlex）取命令名与重定向目标后分类，子串匹配仅作提示层。本梯队改动面大，放在 3.2 全部完成之后。

## 四、统一替换机制

**意图类**：统一走 `llm_judge_bool`（已有缓存、单飞、失败放行）。判定不可用时的行为是放行并记警告，**不得**退回词表。
**证据类**：统一为「行首固定前缀的声明 + 事实核对」。声明行必须是独立一行、行首是指定前缀、冒号后内容非空；正文别处出现同样的词不算数。提示词同步改成写明格式，否则没人知道要写。
**回归防线**：`word_gate_scan.py` 作为提交前检查接入，门禁目录内自然语言文本上的子串/正则命中数只许降不许升（棘轮），基线在 3.2 全部完成后记录。

## 五、进度

- [x] 盘点、定义、扫描器
- [x] #1 reduction-engine-gate v2
- [x] #2 no_pushback（正则与否定语境补丁全删，两层钩子改走判定模型 reply_side_guards 通道，fail-open；测试改判定注入语义，26/26 绿；孤儿模块 _text_context.py 一并删除）
- [ ] #3 lazy_blocker
- [ ] #4 four_axis
- [ ] #5 diff_debt
- [ ] #6 brief_before_act
- [ ] #7 enterprise-quality-gate
- [ ] #8 pre-response-review
- [ ] #9 goal-evidence-gate
- [ ] #10 read_think_gate 兜底
- [ ] #11 persistence_enforcer
- [ ] 3.3 待读项逐个定性
- [ ] 扫描器接入提交前检查并记基线
- [ ] 第二梯队方案与实施
