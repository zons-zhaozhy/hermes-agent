# 账本归属逐文件审计（2026-12-09）

## 目的与方法

机器账本 468 条登记路径此前只验证过「覆盖一致」（fork-guard audit PASS），未逐文件验证内容归属。
本次对每条路径比对三方 blob：分叉点 `8fe94adb87`、fork `HEAD`（e1a96b4591）、上游 `upstream/main`（d84593ea90），
并统计 fork 侧非 merge 提交数，归入三类：

- **A 类·当前与上游尖端一致**：内容已与上游完全相同，下次合并直接取上游，无裁决成本。
- **B 类·fork 定制且上游未动**：上游自分叉点未改该文件，合并零冲突，保定制即可。
- **C 类·两侧都动（冲突候选）**：真正的合并裁决工作量所在。

## 实测结果

| 类别 | 数量 | 其中有 fork 非 merge 提交 | 其中零 fork 提交（历史 merge 裁决触碰） |
|---|---|---|---|
| A | 2 | 2 | 0 |
| B | 167 | 155 | 12 |
| C | 299 | 272 | 27 |
| 合计 | 468 | 429 | 39 |

（468 = 2 + 167 + 299，与 fork-guard audit 登记数一致。）

## 关键清单

### A 类（2 条，内容已回到上游尖端）
- apps/desktop/e2e/boot-failure.spec.ts
- apps/desktop/e2e/interim-messages.spec.ts

### B 类零 fork 提交（12 条，裁决触碰、上游未动——归属为「merge 时粘贴/融合的产物」，非独立定制）
agent/subagents/resumable.py、browser/session_lifecycle.py、hermes_cli/left_core_migration/homes.py、
persistence/sqlite/authority/_runtime_picks.py、persistence/sqlite/conversation/_store/local_lineage.py、
tests/agent/subagents/test_delegate_sibling_cache.py、tests/agent/subagents/test_subagent_worktree.py、
tests/contracts/housekeeping/test_session_retention.py、tests/gateway/test_session_policy_receipt_schema.py、
tests/persistence_sqlite/core/test_cross_vm_fs_wal_refusal.py、tests/persistence_sqlite/core/test_deleted_wal_generation_guard.py、
tests/persistence_sqlite/core/test_guest_durability_barriers.py

### C 类零 fork 提交（27 条，上游重构后 fork 经 merge 携带的上游版本，无独立定制语义）
persistence/sqlite 拆分族 7 条、tools/mcp/* 7 条、tests/tools/mcp/* 3 条、tests/hermes_cli/test_left_core_* 5 条、
agent/subagents/progress.py、browser/session.py、speech/transcription/local.py、tests/browser/test_browser_launcher.py、
tools/context.py、tools/delegate_task_tool.py

## 对合并工序的意义

1. 299 个冲突候选中 27 个无独立定制语义（纯携带），实际需逐个人工裁决的约 272 个；其中 locales/tests 机械类居多，核心运行面（gateway/agent/tools/hermes_cli）仍是工作量大头。
2. 167 个 B 类文件合并时零冲突，但「保定制」语义只对 155 个有 fork 提交的成立；12 个零提交条目是历史裁决的粘贴产物，合并时按当前内容保留即可。
3. 上次手工对账的两处口径偏差已由本次实测修正：①「冲突候选 295」漏掉了 fork 独改且上游未动的 B 类（合并零冲突但属定制面，账本必须登记以防误删）；②tests/tools/mcp 的 test_mcp_tool 是漏账而非陈旧账。

## 未验证边界

- 本审计验证「内容归属分类」，未验证每个 B 类定制的业务正确性（那是合并裁决与测试的职责）。
- blob 比较基于 git 对象哈希，模式位（可执行位）变化未单列。
