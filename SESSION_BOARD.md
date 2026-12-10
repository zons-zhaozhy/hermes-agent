# SESSION_BOARD — 多会话并发认领板

规矩：动文件前先在此认领（写清范围与开始时间）；做完或放弃时把状态改为「已完成」或「已释放」。
只追加、不改别人已写的条目。

## 2026-12-10 13:58 认领 — 会话 local-b0b70f9a…（吉量）

- 范围：v1.0.0 合并遗留的 MCP 包对账，全部文件——
  - `tools/mcp/`（`handlers.py` 覆盖区已删、`transport.py` 覆盖区与 `_core` 别名、`models.py`、`policy.py`）
  - 调用方：`gateway/run_turn.py`、`gateway/run_plugin_rewire.py`、`gateway/session_tui_reads.py`、
    `agent/tool_dispatch_helpers.py`、`tui_gateway/methods_tools.py`、`tui_gateway/entry.py`、
    `hermes_cli/mcp_config.py`、`hermes_cli/web_server_mcp.py`、`hermes_cli/plugins_activation_live.py`、
    `hermes_cli/plugin_catalog_presence.py`、`hermes_cli/profiles.py`
  - 测试：`tests/` 下引用 `tools.mcp.{client,config,dashboard_oauth,discovery,lifecycle,liveness,loop,node_abi,oauth,oauth_manager,registration,scope}` 的 36 个文件
  - 文档：`apps/docs/…/mcp-config-reference.md`、`website/docs/user-guide/features/mcp.md`、
    `docs/2026-11-16-mcp-sensitive-tools-risk-gating.md`、`docs/UPSTREAM_SYNC_LEDGER.md`
- 做法：调用方按官方父 d84593ea90 的同名函数对齐；fork 独有不变量移植到官方新结构；不复活任何已删模块。
- 已定裁决：`sensitive_tools` 退役（官方信任门已覆盖，本机配置未用）；`read_only_tools` 移植（本机 `glm-vision` 在用）。
- 取证与裁决依据：`work/merge_override_zone_mcp_findings_1340.md`。
- 状态：进行中——源码对账与三项移植已完成并验证（检查点提交），剩余 23 个 fork 测试文件的迁移。
