# TASK_STATE — Hermes turn lease / stalled session diagnosis (2026-11-17)

Updated: 2026-11-17 22:26 Asia/Shanghai
Checkpoint: /Users/stan/code/ai/github/fork/hermes-agent/work/TASK_STATE.md
Task identity: hermes-agent / interrupted session `local-c286ce0c…`

## Goal & acceptance
- User goal (latest, authoritative): 调查清楚 Hermes 这次到底发生了什么；解释持续中断、
  `Session turn lease could not be refreshed; stopping to protect the transcript.`、长时间无输出、
  消息排队/显示异常，并用日志与代码证明根因、影响范围和恢复判断。
- User preference preserved: 中文；先读错误和日志原文；不猜配置、不重复试验；诊断阶段不改 Hermes
  源码、不碰用户业务仓库、不暴露凭据；保留已有未提交改动。
- Acceptance: 明确区分 `local-d960b7e…`（无关/早结束）与实际异常会话 `local-c286ce0c…`；
  给出精确时间线、第一失败点、共享资源瓶颈、代码调用路径、当前进程/租约状态，并说明哪些结论
  已实测、哪些仍未验证。

## Current progress
- ROOT CAUSE PROVED: macOS slept in Clamshell Sleep from 21:20:47 to 21:35:24
  (877 seconds). `LEASE_TTL_SECONDS` is 300 seconds. The periodic scheduler cannot run while
  the process is suspended. After wake, the refresher's first callback for c286 ran at
  21:35:50 and for 4158 at 21:36:20. Both found `_authority_deadline` already past and called
  `_stop_on_exhausted_authority()` without attempting a renewal. This is why there are no
  preceding "SQLite lock; will retry" lines: the misleading "stayed locked" message was emitted
  on a deadline precheck, not after any observed lock failure.
- The 21:35 provider `APIConnectionError` burst is a wake/network symptom, not the lease cause.
  Read-pool pressure and gateway event-loop DB reads are downstream/background findings and are
  superseded as the incident root cause.
- Done: read `log-first-diagnosis`; checked Git; identified the pasted transcript in `state.db`;
  inspected logs, session/lease tables, model/retry records, lease refresher, periodic scheduler,
  shared SQLite writer path, read-pool fallback, and live process/file descriptors.
- Scope correction: `local-d960b7e…` is not the session shown in the pasted transcript. It started
  09:35:16, ended `cli_close` at 18:49:14, 274 stored messages. The exact transcript belongs to
  `local-c286ce0ccccb202c3774a7d60d3b8b31455b54d5bf05556d22b5408ae3ae0aef`
  (PID 23494, started 18:21:31), still open with 2,300 stored messages as of 22:20.
- First observed failure: at 21:35:26 the model-lab replay tool hit Oracle
  `ORA-03113: database connection closed by peer` during reconciliation. Replay before that had
  completed: `REPLAY-OK 1225`; this was a 187-link/network failure, not a Hermes persistence failure.
- Hermes failure immediately after: both live sessions lost their turn lease in the same window:
  - 21:35:50 `local-c286ce0c…`: `Session turn lease refresh stayed locked through its lifetime`;
    hard interrupt reason `session_turn_lease_lost`; turn ended
    `interrupted_during_api_call(session_turn_lease_lost)`.
  - 21:36:20 `local-4158fe01…`: same lease expiration and hard interrupt.
- Both sessions had healthy model responses at nearly the same moment (c286 API call #85 at 21:35:39,
  latency 12.5s; other session #187 at 21:35:38, latency 893.1s), followed immediately by provider
  `APIConnectionError`. Provider/network trouble alone does not consume a 300s lease, so this was not
  sufficient to explain the lease loss.
- The lease refresher only renews every 60s and forcibly stops once no renewal can land before the
  300s authority deadline. Code:
  `agent/turn_facade_lease.py:26` (`LEASE_TTL_SECONDS = 300.0`),
  `agent/turn_facade_lease.py:201` (`refresh stayed locked` + protective interrupt),
  `agent/turn_facade_lease.py:206-263` (`refresh_tick`).
- Shared persistence was under abnormal pressure. `state.db` is 667MB, WAL currently reaches the
  64MiB cap, 110,202 messages contain ~74MB text + ~56MB tool-call JSON. Nine live Hermes processes
  and the gateway have the file open; PID 33911 shows many writer/read descriptors. No provider
  timeout can explain two independent sessions losing leases within 30s.
- Important diagnostic caveat: no `Session turn lease refresh hit a SQLite lock; will retry` or
  explicit foreign holder line appears for c286 before expiry. The failure may therefore be either
  (a) an in-process writer/read-pool starvation path that consumed the whole refresh window, or
  (b) the periodic scheduler not dispatching the refresher for >300s; must distinguish these before
  claiming the exact component. On Darwin `hermes_state_lockowners.py` cannot name lock owners
  (it is Linux `/proc/locks` only), so the final holder was not identified.
- Read-pool fallback is a concrete suspect: `hermes_state.py:939` `_read_ctx()` falls back to the
  single writer connection under `self._lock` when no pooled reader is available. At 21:36:01 the
  gateway logged an owner-loop violation from `gateway/run_goals.py` -> `session_automation.py` ->
  `session_local_recovery.py` -> `hermes_state_local.py:447 local_receipt()` -> `_read_ctx()`;
  a synchronous DB read on the event loop can block foreground progress. This is a hypothesis,
  not yet proof that it caused the preceding 300s lease stall.
- Current state: c286 and 4158 are still active and writing (last messages around 22:20); gateway PID
  33911 alive since 12 Nov. Their leases were reacquired after interruption and are currently valid.
  No evidence supports "Hermes process permanently wedged"; display/queue stale artifacts need
  separate UI-level confirmation.

## Key evidence / paths
- System sleep/wake (authoritative timing):
  `pmset -g log` shows `2026-11-17 21:20:47 Entering Sleep ... 877 secs`, then
  `2026-11-17 21:35:24 DarkWake` and `21:35:24 Wake`.
- Defective precheck and misleading message:
  `agent/turn_facade_lease.py:222-225` computes `patience` and calls
  `_stop_on_exhausted_authority()` when it is already non-positive;
  `agent/turn_facade_lease.py:199-203` logs "refresh stayed locked through its lifetime" without
  proving a lock was attempted or held.
- Scheduler uses monotonic time and cannot execute during machine sleep:
  `agent/periodic_scheduler.py:130` schedules with `time.monotonic()`;
  `agent/periodic_scheduler.py:157-164` waits on monotonic deadlines.
- Lease authority uses wall clock:
  `agent/turn_facade_lease.py:26` TTL is 300 seconds; `:52-54` stores a wall-clock deadline;
  `:229-233` is the renewal that the wake path declined to attempt.
- Raw errors:
  `/Users/stan/.hermes/logs/errors.log:22486` (c286 provider connection error),
  `/Users/stan/.hermes/logs/errors.log:22490` (c286 lease expiration),
  `/Users/stan/.hermes/logs/errors.log:22565` (4158 lease expiration).
- Turn/agent timeline:
  `/Users/stan/.hermes/logs/agent.log:38699` (c286 API response),
  `/Users/stan/.hermes/logs/agent.log:38705-38709` (lease expiration -> hard interrupt -> terminal
  reason), `/Users/stan/.hermes/logs/agent.log:38801-38806` (other session same failure).
- Oracle original: state.db message id `7014645`, timestamp 21:35:26, tool `terminal`; content begins
  `11月 17, 2026 9:35:26 下午 ... ORA-03113: database connection closed by peer`.
- Design/session transcript data: SQLite `/Users/stan/.hermes/state.db`, table `messages`,
  session `local-c286ce0ccccb202c3774a7d60d3b8b31455b54d5bf05556d22b5408ae3ae0aef`.
- Lease rows: `/Users/stan/.hermes/state.db`, table `session_turn_leases`.
- Refresher/scheduler:
  `agent/turn_facade_lease.py:39-99`, `agent/periodic_scheduler.py:1-155`.
- SQLite shared writer:
  `hermes_state.py:500-521`, `hermes_state.py:1026-1135`,
  `hermes_state_write.py:30-118`, `hermes_state_lockowners.py:115-139`.
- Read fallback on event loop:
  `hermes_state.py:939-992`, `gateway/run_goals.py:354-368`,
  `gateway/session_local_recovery.py:119-179`, `hermes_state_local.py:447`.
- Full repo: `/Users/stan/code/ai/github/fork/hermes-agent`; branch `main`; only this checkpoint is
  modified (`git status --short --branch`: `## main...origin/main`, ` M work/TASK_STATE.md`).

## Verification performed
- `sqlite3 -readonly state.db '.tables'/.schema ...` -> schema confirmed before querying.
- Session/message queries matched the user's pasted phrases exactly:
  `ORA-03113`, `REPLAY-OK 1225`, `Session turn lease could not be refreshed`, design-proposal path.
- Process check: c286 PID 23494 started 18:21; 4158 PID 42331 started 18:38; gateway PID 33911 alive.
- `lsof` shows shared `state.db`, 64MiB `-wal`, and `-shm` open by multiple Hermes processes.
- `sample 33911` was read; `py-spy dump` is blocked on macOS without root, so no current Python stack
  from py-spy. The mac `sample` run showed active SQLite reads but no instantaneous writer lock.
- No source edits, no service restart, no DB write, no credential exposure.

## Next executable action
- If the user authorizes source changes, add a RED wake/expiry regression: set the holder lease
  deadline in the past while its row still names the same holder, invoke `refresh_tick()`, and
  require one recovery UPDATE plus no interrupt; then reset the row to another holder and require
  interruption. Success criterion: RED on current code, GREEN with a bounded post-wake recovery
  path, plus targeted lease/scheduler regressions and `scripts/check`.
  Failure boundary: do not mask a genuine takeover; only recover when the holder-qualified row is
  still ours.

## Risks / blockers / unverified
- Scope now has a proved root cause. No source fix has been applied because the preserved task
  scope is diagnosis only.
- A sleep can legitimately outlive a cross-process lease. A correct fix must attempt a
  holder-qualified renewal after wake and stop only if that row was reclaimed/changed; blindly
  treating every expired local deadline as recoverable would violate the transcript-safety fence.
- Exact in-process lock holder at 21:30-21:36 was not captured; macOS lacks equivalent lock-owner
  telemetry. This is no longer needed to explain this incident.
- UI queue display order (`45 queued`, duplicate goal messages, stale “work in progress”) has not yet
  been traced through the frontend/automation queue; DB itself shows duplicate internal continuation
  rows and long-running turns.
- Provider was also unstable (Z.ai `APIConnectionError`, very long 893.1s API call); its causal role
  is second-order unless later evidence shows it held a persistence transaction.
- No source fix or test has been made in this diagnosis task.

---

# TASK_STATE — Hermes CLI `zai` quota diagnosis (2026-11-17)

Updated: 2026-11-17 16:28 Asia/Shanghai
Checkpoint: /Users/stan/code/ai/github/fork/hermes-agent/work/TASK_STATE.md
Task identity: hermes-agent / default CLI custom-provider `zai` failure

## Goal & acceptance
- User reported: `hermes` CLI fails with `named custom provider 'zai' has no selectable API key...`.
- Acceptance: identify the actual failure from logs and code, verify the default route's current state,
  and provide a tested recovery/workaround without exposing credentials or changing unrelated work.

## Current progress
- Done: read the `log-first-diagnosis` skill, current branch/worktree, `hermes_cli/AGENTS.md`, CLI errors,
  credential-pool state, the exact raise site, and the model-cooldown implementation.
- Root cause: the provider accepted credentials but returned HTTP 429 code 1308 at 16:21:53:
  the 5-hour Z.ai usage window is exhausted until 2026-11-17 16:48:28. Both pooled `zai` credentials
  are model-cooled; the resolver then fails closed before sending placeholder authentication.
- Reproduction: `hermes -z 'Reply exactly DEFAULT_ROUTE_CHECK'` → exit 2 with the reported error.
- Workaround verification: `hermes --safe-mode --provider openrouter -m nvidia/nemotron-3.5-lightning:free -z 'Return exactly CLI_OK' --usage-file /tmp/hermes-cli-openrouter-usage.json`
  → exit 0, stdout `CLI_OK`.
- No repository source files or user provider settings were changed.

## Next executable action
- After 2026-11-17 16:48:28 Asia/Shanghai, run `hermes auth reset zai`, then
  `hermes -z 'Reply exactly POST_RESET_CHECK'`; success criterion is exit 0 and `POST_RESET_CHECK`.
  If the provider still returns 429, preserve that response as quota evidence and use the tested
  OpenRouter free-model override until the next quota window.

## Risks / unverified
- The Z.ai 5-hour window is provider-side; resetting local cooldown before 16:48:28 cannot restore quota.
- The OpenRouter workaround was verified with a minimal one-shot, not a full interactive session.

---

# TASK_STATE — A2UI / Hermes GenUI / Codex page-quality evaluation

Updated: 2026-11-17 15:27 Asia/Shanghai
Checkpoint: /Users/stan/code/ai/github/fork/hermes-agent/work/TASK_STATE.md
Task identity: hermes-agent / Codex + Hermes generative UI evaluation

## Goal & acceptance
- Goal: 回答第二篇 `json-render` 文章的价值；盘点优秀组件库、视觉参考和当前武装缺口；继续完成 Hermes GenUI 隔离 A/B 与 Codex 页面质量实验。
- Acceptance: 明确推荐组件库/参考站及适用场景；Codex 与 Hermes 都具备可执行的前端页面生产规范；Hermes 实验 profile 可安装并启用 `hermes-genui` 并得到渲染证据；Codex 页面实验产出参考版/优化版、桌面/移动截图和对比结论；不污染默认 profile，不提交生成物。

## Constraints & decisions
- 不把 A2UI 接进 Hermes 核心；先验证现有 `hermes-genui`，只有需要跨平台/互操作时再做 A2UI 适配层。
- Hermes 视觉实验与用户主 profile 隔离，独立 profile 不复制 messaging channels。
- 用户偏好与执行约束：中文交流；先读日志原文；只修改任务范围；保留未提交改动；不污染默认 profile；不提交实验生成物；完成前必须以真实命令输出验证。
- A2UI 不等于自动审美提升；普通页面质量仍按设计 token、参考图、真实浏览器多尺寸截图和迭代验证。
- 不新增 core tool，不修改 Hermes 核心/系统提示；遵循 `plugins/AGENTS.md` 与 prompt-cache 约束。
- `json-render` 定位补充：适合 Hermes Web/Desktop 的可控 JSON 组件渲染；A2UI 偏跨 Agent/跨平台协议；两者都不替代视觉审美流程。

## Environment / repo facts
- `git status --short --branch` → `main...origin/main [ahead 424]`，仅 `work/TASK_STATE.md` 修改。
- Hermes: `v0.23.2+647.g083e806dfc.dirty (2026.9.24)`，Python 3.14.7。
- `genui-eval` profile 已创建，Gateway 正在运行；插件仍未安装。
- 参考文件: `plugin-catalog/hermes-genui.yaml:1`；`plugin-catalog/genui.yaml:1`；`plugins/AGENTS.md:7`。
- 页面实验目录规划: `work/ui-eval/`，产物与检查点均不提交。
- Hermes Desktop 已用 React 19 + Tailwind 4 + Radix UI + CVA + Lucide + Motion；具备承接 shadcn/json-render 类组件目录的栈基础。来源：`apps/desktop/package.json`。
- Hermes 已有 30+ frontend/creative 技能，包括 `stunning-app-pipeline`、`vision-in-the-loop`、`popular-web-designs`、`frontend-design`、`anti-ai-slop-ui-gate`。
- Codex 当前只有 `playwright` / `playwright-interactive` 与通用 skills；没有常驻的设计系统、组件库选型、视觉参考或页面质量门槛 skill。
- `json-render` 官方 README 实测：Apache-2.0；React/Vue/Svelte/Solid/React Native/Remotion/PDF/email/TUI/3D renderer；36 个 shadcn/ui 组件；支持 progressive streaming、Zod catalog、codegen。GitHub star 19,734（抓取 2026-11-17）。
- 第二篇微信文章核心判断与官方 README 基本一致，但“直接写 React 一定危险/随缘”是营销化表述，不等于所有页面生成都应改为 JSON DSL。
- 第三篇微信文章（`TRbpBbr...`）列出 `ui-ux-pro-max`、`taste-skill`、`huashu-design` 等设计 Skill；文章只给排名/宣称，未在文中给出可核验仓库 URL，不能直接按星数采信。当前可用来源与本地已装技能需分别核验。
- 当前本地已有 Hermes `creative/frontend-design`、`popular-web-designs`、`frontend/anti-ai-slop-ui-gate`、`vision-in-the-loop`；Codex 侧仍无对应设计 skill。

## Verification log
- 三套第三方设计 Skill 已武装（2026-11-17）：一手仓库与许可均核验为 MIT；`ui-ux-pro-max` v2.5.0（commit `e59ff376a41f7ca47b7541ad5c116495cbade3ee`）经作者自带 Codex 安装器写入 `~/.agents/skills/ui-ux-pro-max`，`taste-skill` v2.5.1（commit `f6b76575f949707b4e3c37cd86cb44b0b98643e8`）与 `huashu-design` v3.3.0（commit `e8d1148a80d5a281d4247cffe320add3df017928`）经 Codex skill-installer 写入 `~/.codex/skills/`；三者均同步到 `~/.hermes/skills/frontend/`。
- `taste-skill` 原版 `hooks:` 是 Claude 专用 frontmatter，Codex quick_validate 拒绝、Hermes 初始也不展示；仅移除两端安装副本的 hooks 块，保留全部 scripts/body/assets。修复后三套 `quick_validate.py` 均输出 `Skill is valid!`，两端 SKILL.md `cmp` exit 0。
- 功能实跑：`ui-ux-pro-max/scripts/search.py` 成功生成 Ops/AI dashboard design-system、CSS tokens 和表单错误 UX 规则；`taste-skill/scripts/gate.mjs` 正常返回 `GATE: OFF (no build active)`；`huashu-design/scripts/design_lint.py --help` 与 `capabilities.py` 均 exit 0（检测 Node/ffmpeg/npx 可用）。
- `hermes skills list --source local` 与 `hermes -p genui-eval skills list --enabled-only` 均显示 `design-taste-frontend`、`huashu-design`、`ui-ux-pro-max` 为 enabled；genui-eval 通过 `frontend/` 下三个 symlink 复用默认 profile 技能，未复制或污染 profile 数据。
- Codex CLI `codex debug prompt-input 'test'` 被既有 `~/.codex/config.toml:49 [features.token_budget]` 类型错误阻断，未能用该命令回显技能清单；仓库侧以安装路径、三份官方 validator、脚本实跑和两端 Hermes 发现结果作为验证证据。未修改该既有 Codex 配置。
- 用户追问“效果怎么样”时的低成本复核：`hermes -p genui-eval plugins list --plain --no-bundled` → exit 0，`hermes-genui` 仍为 enabled；双端 `ui-arsenal` 均存在且 `cmp` exit 0，91 行/6935 字节；`find work -maxdepth 3 -type f` → 仅 `work/TASK_STATE.md`，确认仍无页面截图、参考版/优化版或 GenUI board 产物。结论：流程与安装效果已验证，成品视觉质量尚未实测。
- 双端 `ui-arsenal` 官方校验：`uv run --with pyyaml -- python .../quick_validate.py <path>` → exit 0，两端均输出 `Skill is valid!`；2026-11-17。
- `cmp -s /Users/stan/.codex/skills/ui-arsenal/SKILL.md /Users/stan/.hermes/skills/frontend/ui-arsenal/SKILL.md` → exit 0；两份各 86 行、5974 字节；2026-11-17。
- `hermes skills list | rg -i 'ui-arsenal|frontend'` → exit 0；`ui-arsenal` 在 `frontend` 类 enabled；2026-11-17。
- 第三篇原文已从本地会话记录恢复并读全：`https://mp.weixin.qq.com/s/TRbpBbr2QTG8tDvu-1DhuQ`；其方法主张为“一份头部通用技能 + 一份品味纠偏技能”“先定字体/配色/版式再写代码”“无障碍与响应式检查”，但仓库名、star 数没有在正文给出可点击证据；2026-11-17。
- GitHub 一手核验（2026-11-17）：`nextlevelbuilder/ui-ux-pro-max-skill` MIT、150,558 star；`Leonxlnx/taste-skill` MIT、117,100 star；`alchaincyf/huashu-design` MIT、29,676 star。文章中的 90.4k/41.4k/24.2k 已过期；实际 SKILL 分别提供本地设计数据搜索、真实浏览器 finish gate、三方向初稿与截图打磨。
- Anthropic 官方 `anthropics/skills/skills/frontend-design/SKILL.md` 已读取：要求先写紧凑 color/type/layout/principles 方案，对照 brief 排查通用 AI 默认样式，再编码；要求响应式、键盘焦点、reduced motion、截图自审。
- 双端 `ui-arsenal` 已据一手来源补入“通用基线 + 单一审查层”“编码前通用默认审计”“1024/768/320、a11y/tap target/reduced motion、自动检查作为 release gate”；再次官方校验均 exit 0，`cmp` exit 0，共 91 行/6935 字节。
- `hermes -p genui-eval plugins install hermes-genui --ref 43de4cdb... --yes-deps --enable` → 插件 checkout 成功（HEAD 与 catalog SHA 一致），但清华 PyPI 镜像返回 403，依赖求解失败，插件保持 disabled；默认 profile 未变。
- `env UV_INDEX_URL=https://pypi.org/simple hermes -p genui-eval plugins enable hermes-genui --no-allow-tool-override` → exit 0；依赖解析/安装和 enable 成功，运行中隔离 Gateway 已加载 transforms/hooks，system prompt/tools 延后到下一会话。
- `hermes -p genui-eval config set tools.tool_search.enabled off` → exit 0；profile 值为 `off`，默认 profile 仍为 `auto`。
- `hermes -p genui-eval plugins list --plain --no-bundled` → exit 0，`enabled catalog:community@43de4cdb 0.2.0 hermes-genui`。
- `hermes -p genui-eval plugins doctor <plugin-dir>` → exit 0；runtime discovery、manifest parsing、import、registration 全部通过，4 tools / 2 hooks。
- Desktop/CLI render probe: `hermes -p genui-eval chat -Q ...` → exit 0，`show_blocks` 在 CLI 正确返回“此界面不能绘制 blocks”并降级为 Markdown，未伪造 board id。
- Desktop 第一次启动：`hermes -p genui-eval desktop --skip-build ...` → Electron argv 带 `--profile genui-eval`；但会话创建早于 backend mount，WebSocket 随后断开未重连，UI 卡在“会话运行中”，无 board JSON。
- Desktop 第二次启动隔离审计：Electron argv 仍带 profile，但 child backend 为 `python -m hermes_cli.main serve --host 127.0.0.1 --port 0`，实测其 `HERMES_HOME=/Users/stan/.hermes`（默认 profile）；日志另有 `404 Session not found` 和若干旧 profile 的 `resumable_subagents` 503。已 Ctrl-C 关闭该 Desktop 实例，未把这次结果当 A/B 证据。
- Desktop 启动规范核对：`apps/desktop/src/AGENTS.md:9` 规定本地执行属于 canonical gateway，正常本地 primary/pooled launch 应调用 `hermes gateway ensure --json`，并且每个 lifecycle/status/settings REST 调用都要带 profile scope；不允许用独立 local serve owner 绕过运行时能力。
- 代码定位入口（已 rg，尚未逐段阅读）：`apps/desktop/electron/connection-config.ts:639` 定义 `HERMES_DESKTOP_ISOLATED_BACKEND=1` 的 singleton opt-out；`connection-config.ts:808-927` 讨论 pooled backend 与 `HERMES_HOME` scoping；`local-gateway.ts:22-25` 的 spawn 显式传 `HERMES_HOME: home`；`backend-env.ts:218` 构造 child backend env。
- `git status --short --branch` → `## main...origin/main [ahead 424]`，仅 `work/TASK_STATE.md` 修改；本轮未改仓库源码，也未提交生成物。
- `hermes plugins list | rg -i 'genui|a2ui'` → no output — 当前未安装；2026-11-17
- A2UI official spec fetch → current v1.0 — `a2ui.org/specification/v1.0-a2ui/`; 2026-11-17
- OpenAI official frontend workflow fetch → screenshots + design system + Playwright across breakpoints; 2026-11-17
- `hermes profile create genui-eval --description ...` → exit 0 — created `/Users/stan/.hermes/profiles/genui-eval`, 54 bundled skills, shared API keys; 2026-11-17
- `hermes profile list | rg genui-eval` → exit 0 — profile present and gateway running; 2026-11-17
- `jq` on `apps/desktop/package.json` → React 19, Tailwind 4, Radix UI, CVA, Lucide, Motion present; 2026-11-17
- `curl raw.githubusercontent.com/vercel-labs/json-render/main/README.md` → exit 0 — Apache-2.0 and package matrix confirmed; 2026-11-17

## Current status & next steps
- Done: 已核对当前仓库/profile/插件；已创建 `genui-eval`；已完成 A2UI/json-render/第三篇设计 Skill 文章核验、组件库和现有 skill 盘点；双端 `ui-arsenal` 已写入、经由一手来源增强、内容一致、官方校验通过；`hermes-genui` 已在隔离 profile 安装、启用并通过 doctor，tool search 已关闭；CLI fallback 已实测；`ui-ux-pro-max`、`taste-skill`、`huashu-design` 已在 Codex/Hermes 默认 profile 与 genui-eval 启用并完成脚本冒烟。
- In progress: 解决 Desktop 启动未把隔离 profile 传入 child backend 的问题，再生成并截图真实 GenUI board；随后做页面 A/B 与 Codex 参考版/优化版多尺寸截图实验。
- Next (one action): 读取 `apps/desktop/AGENTS.md`、`apps/desktop/src/AGENTS.md` 和 `apps/desktop/electron/local-backend-lifecycle.ts`，确认受支持的 `HERMES_HOME` / `HERMES_DESKTOP_ISOLATED_BACKEND` 启动契约 — success: 找到能使 child backend 的 `HERMES_HOME=/Users/stan/.hermes/profiles/genui-eval` 且只服务该 profile 的官方入口；失败则记录 Desktop 阻塞，改用 Hermes API/插件渲染器做隔离验证。

### Resume action (single, exact)
- 运行 `sed -n '620,940p' apps/desktop/electron/connection-config.ts`，再读 `sed -n '1,280p' apps/desktop/electron/backend-env.ts` 与 `sed -n '1,80p' apps/desktop/electron/local-gateway.ts`。成功后得到 profile scope 与 spawn env 的准确调用链；若证据显示 `-p profile desktop` 本应传隔离 home，则先复现并定位回归，再决定是否修改 Desktop/CLI 代码。

## Completion ledger
- 已完成：第三篇文章全文恢复与一手来源核验；双端 `ui-arsenal` 创建、增强、同步和校验；`genui-eval` 隔离 profile 中 `hermes-genui` 安装/启用/doctor；CLI fallback 证据。
- 未完成：真实 Desktop GenUI board、桌面/移动截图、Hermes A/B 三任务、Codex 参考版/优化版页面与对比结论。
- 阻塞/未验证：Desktop profile home 泄漏；没有可信 board id、board JSON 或截图。Desktop 入口在没有证明 child `HERMES_HOME` 前不得继续作为隔离实验。
- 后续注意：当前 workspace 不在本任务源码修改范围；若修 Desktop 缺陷，先补行为契约测试并按 Desktop/source AGENTS 验证，未经用户明确要求不改核心。

## Open risks / blockers / unverified
- `hermes-genui` 依赖 Desktop/Webapp 渲染层；CLI 只得到 Markdown fallback，不能用 CLI 文本单独判断视觉效果。
- 当前 Gateway 为 multiplex running；创建 profile 可能即时被服务，需避免触发默认 profile 数据。
- 页面实验是主观视觉评估，必须有截图和明确验收维度，不能只以“能打开”冒充质量验证。
- 第三篇文章的 star 数/仓库链接不可作为安全或质量证明；外部 Skill 安装前必须检查仓库、许可证、脚本与提示词内容。
- Desktop profile 泄漏已确认但尚未代码定位：不要再用当前 `hermes -p <profile> desktop` 结果作隔离证据；重启前必须用 child process env/API profile 证明实际 home。

---

# TASK_STATE — Push 3360-commit sync to origin (2026-11-16)

Checkpoint: /Users/stan/code/ai/github/fork/hermes-agent/work/TASK_STATE.md

## Goal & acceptance
- 用户问“还有没提交推送合并的吗 / 为什么右侧很多变更”。
- 事实：本地 main 领先 origin/main 3360、落后 0（11-15 upstream 大同步未推送）→ 右侧 review 面板显示海量 diff。
## Done / in progress
- 已恢复两个半截删除（ruff.pre-commit.toml、usagePanel.test.ts：上游 11-15 后续 252 提交里的删除，缺配套改动）。
- 首次 push 被 pre-push `scripts/check` 挡住：owner-loop-io（run_notifications_restart.py read_text）、
  ruff F841（mcp_tool_handlers.py stdio_child_exited partial 未用）、health（status.py F811×5 + 4 个 FILE_LINES）。
- 已修：MCP 派发 tuple 改用 stdio_child_exited partial（同时修复 read-only 重放门真实缺陷）；
  status.py 去重导入；read_text 走 asyncio.to_thread；turn_recovery 拆出 turn_recovery_pool.py（1982 行）；
  test_redact 拆出 test_redact_config_key_redos.py（1937 行）；test_feishu 拆出
  test_feishu_identity_and_indicators.py（2357 行）；redact.py 按既有先例登记 FILE_LINES 豁免（2100 行，+149 来自上游）。

## Result (2026-11-16 10:56 Asia/Shanghai)
- 提交 `451b2a8af13` 已推送到 origin/main（`c54ffb107f..451b2a8af1`），本地与远端 0 差异；
  仅 work/TASK_STATE.md 按惯例保持未提交。
- 验证：`scripts/check --only ruff` exit 0；`--only owner-loop-io` exit 0；两次全量 pre-push 检查
  `scripts/check: 21 checks, ok`（health 0 blocking / 5 advisory）；9 个相关测试文件 551 passed / 0 failed / 7 skipped。
- 首次 push 上传大包时 SSH 被远端断开一次（exit 141）；带 ServerAlive 保活重试后成功。

## Notes
- upstream/main 领先本地 252、本地领先 upstream 628：下一次完整 upstream 同步是独立任务（上次合并需 12 项冲突裁决）。

---

# TASK_STATE — Godot 首案：GDD + 2D 垂直切片 (2026-11-15)

Checkpoint: /Users/stan/code/ai/github/fork/hermes-agent/work/TASK_STATE.md

## Goal & acceptance
- 用户已回复“同意”，确认按调研方向启动首案：写一页 GDD，并搭一个 2D Godot 垂直切片。
- 方向：Godot 4.x、2D、银河恶魔城式能力门控（可玩的核心循环），为后续合作玩法留架构口。
- 验收：项目目录内有一页 GDD；Godot 工程可打开/运行；包含移动/跳跃/冲刺门控/目标完成的最小循环；
  尽量用本机 Godot headless 做导入与冒烟验证。

## 当前进度（2026-11-15 11:43 Asia/Shanghai）
- 已确认本机 PATH 中无 godot；gh 查到最新 Godot 版本为 4.7.2-stable，有 macOS.universal.zip 资产。
- 已加载技能：brainstorming（用户已批准意图）、router（新项目默认 Godot）、godot-master（架构与规范）。
- 待读 godot-master 指定参考：project-foundations、metroidvania patterns、2D movement recipes。
- 已创建项目 /Users/stan/code/games/echo-drift：一页 GDD、README、project.godot、EventBus/Progression autoload、
  玩家/碎片/裂缝门/出口场景与脚本、单房 vertical_slice 场景、headless smoke_test。
- 静态验证通过（exit 0）：project.godot 关键键存在、.tscn 引用的 res:// 资源全部存在、
  .gd 均含 extends 且无 CRLF。
- Godot 下载受阻：GitHub 直连一次 34 分钟后中断、一次 SSL_ERROR_SYSCALL；gh 两次 EOF；
  brew cask 元数据请求也 exit 35。当前已换 `curl --http1.1 --ipv4 --retry-all-errors` 后台重试（session 30762）。
- 项目已初始化 Git 并提交：`2ca5e7a Create Echo Drift metroidvania vertical slice`（17 files, +526）。
- Godot 运行验证最终受阻：aria2 走 HTTP 代理握手失败、直连 0B 挂起；curl 直连可用但仅约 35-80KB/s
  （162MB 预计 >30 分钟），已按“失败两次必须换策略/停止”纪律终止，未继续重试。
- 未验证范围：Godot headless 导入、场景加载、玩家手感、门控交互、导出构建。

## 下一步（单一可执行动作）
- 交付结论：项目与 GDD 已完成并提交；运行验证因 Godot 下载网络阻塞暂未执行。
  下一个动作是网络恢复后安装 Godot 4.7.2，然后运行 README 中的两条验证命令；
  若 smoke_test 报错，按错误原文修复场景/脚本后再提交。

## 2026-11-15 13:08 用户明确要求“装 Godot”
- 网络复测：brew API 200/1.0s；GitHub 资产支持 Range（实测 206，总大小 170,622,178 字节），
  单流 socks 代理约 72.9KB/s、http 代理约 53KB/s。
- 16 段并行 Range 下载失败：对 release-assets.githubusercontent.com 的并发连接全部
  `LibreSSL SSL_connect: SSL_ERROR_SYSCALL`；4 并发探针同样全失败，已停止该路线。
- 正在执行：`gh release download` 单流下载（稳定），13:20 实测 20MB/162MB，约 4MB/min，
  预计还需 ~35 分钟。下载完成后校验 zip、解压 Godot.app、去除 quarantine、
  运行 `--version` / `--headless --import` / smoke_test。

## 安装与验证结果（2026-11-15 13:36）
- 下载完成：`gh release download` exit 0；文件大小 170,622,178 字节（与 GitHub Range 头一致）。
- zip 完整性：`unzip -tq` → "No errors detected"，exit 0。
- 安装位置：/Users/stan/code/games/tools/Godot.app（已去除 quarantine）。
- 版本：`--headless --version` → `4.7.2.stable.official.ed1daf0bf`，exit 0。
- 项目导入：`--headless --path /Users/stan/code/games/echo-drift --import` → exit 0，无脚本错误。
- 冒烟测试：`--script res://tests/smoke_test.gd` → 输出 `SMOKE_OK`，exit 0。
- 主场景启动：`--headless --quit` → exit 0，无运行时错误。
- Godot 生成的 8 个 `.gd.uid` 已提交：`61bbf09 Commit Godot script UID files`；
  echo-drift 工作区 clean。项目共 2 个本地提交，未配置远端。

## 2026-11-15 13:40 用户反馈“太简单了” → 已加难
- 新增：3 点生命 + 受伤无敌帧/击退 + 死亡回起点（保留冲刺）；两组尖刺（4 个 SpikeTrap）；
  一个左右巡逻敌人 Patroller（速度 130、范围 ±130）；HUD 生命值与死亡提示。
- GDD 已同步更新范围与验收标准。
- 验证（均 exit 0）：`--import` 无脚本错误；`smoke_test.gd` 输出 `SMOKE_OK`（覆盖新场景）；
  `--quit` 主场景启动无运行时错误。
- 提交：`cdaafdb Add health, hazards, and patroller challenge`（12 files, +172/-4）；
  echo-drift 工作区 clean，本地共 3 个提交，未配置远端。

---

# TASK_STATE — 游戏产业调研 + 武装 hermes/codex (2026-11-15)

Checkpoint: /Users/stan/code/ai/github/fork/hermes-agent/work/TASK_STATE.md

## Goal & acceptance
- 用户目标：涉足游戏产业。先完成调研，再给 hermes 与 codex 安装游戏开发相关技能（“武装好”）。
- 验收：输出有来源的市场/品类/引擎/发布调研结论；Codex 侧装好精选游戏开发技能并在 ~/.codex/skills 可见；Hermes 侧装好或创建游戏开发技能并在 ~/.hermes/skills 可见。
- 用户明确要求暂停/不再继续 lab_standalone 目标相关操作。

## 当前进度（2026-11-15 11:34 Asia/Shanghai）
- 调研数据已收集（来源 Newzoo / SUPERJUMP State of Indie 2026 引用 Gamalytic / gamesindustry.biz）：
  2025 全球游戏市场 $197B、同比 +7.5%（mobile $108B / console $45B / PC $43B）；Steam 2025 收入约 $17.7B，
  独立游戏约占 25%（≈$4.5B）；Steam 独立游戏中位数收入 $347（五年 -44%，至少 1/3 作品 <$100，
  90 分位 ≈$3.3 万、99 分位 ≈$120 万、99.9 分位 ≈$1800 万）；带合作标签游戏收入约为平均 4 倍；
  品类首年销量过百份比例：银河恶魔城 ≈78%、平台跳跃 <50%。Godot 采用率 ~5% vs Unity ~30%，
  Godot 迭代更快/更轻（~164MB vs ~20GB），Unity 功能更多；适合个人/小团队切入仍是 Godot 或 Web(Phaser/Three.js)。
- Codex 候选技能（skills.sh 安装量）：openai/skills@develop-web-game (1.1K)、
  gamedev-skills/awesome-gamedev-agent-skills@router (12.1K)、jwynia/agent-skills@godot-best-practices (2.1K)、
  thedivergentai/game-dev-agentic-skills@godot-master (5.3K)。
- Hermes 侧事实：用户技能目录 = get_hermes_home()/skills（hermes_constants.py:1343，实测 ~/.hermes/skills）；
  official 可选技能目前仅 gaming/minecraft-modpack-server 与 gaming/pokemon-player，没有游戏开发技能。
- 已装 Codex（~/.codex/skills）：router、godot-best-practices、godot-master（均含 SKILL.md，来源 skills.sh，
  安全评估 Gen Safe / Socket 0 alerts / Snyk Low Risk）。
- 已装 Hermes（~/.hermes/skills）：game-industry-bootstrap（自建，含调研数据与来源）、godot-best-practices、
  godot-master（由 Codex 侧复制）。

## 下一步（单一可执行动作）
- 向用户交付中文调研报告 + 安装清单（已完成事实核验）；如需继续，下一步是用户确认后启动 Godot 首案规划
  （写 1 页 GDD 并搭垂直切片）。不再自动推进。

## 关键文件
- work/TASK_STATE.md（本文件）
- /Users/stan/.codex/skills（Codex 技能根，实测含 playwright、security-best-practices 等）
- /Users/stan/.hermes/skills（Hermes 用户技能根）
- /Users/stan/code/ai/github/fork/hermes-agent/optional-skills/gaming/（现有官方游戏类技能）

## 验证
- git status：main...origin/main [ahead 3360]，仅 work/TASK_STATE.md 有未提交改动。
- `npx skills find "game development"` 与 `"godot unity game"` 均返回大量候选（exit 0）。
- openai/skills 精选列表（list-skills.py --format json）不含游戏开发类，故 Codex 游戏技能走 skills.sh 生态。
- Codex 三个技能目录均含 SKILL.md：OK；Hermes 三个技能目录均含 SKILL.md：OK。

## 风险 / 阻塞
- skills.sh 为第三方社区技能，未经官方审计；但用户已明确要求“武装好”，按授权继续，装完后简要说明来源与用途。
- Hermes 侧无现成游戏开发技能：需二选一——从 hub 安装社区技能，或按 skills/AGENTS.md 标准自建到 ~/.hermes/skills（自建无需改仓库）。
- 尚待把调研结论写成中文报告交付用户；报告需引用 Newzoo/Gamalytic/State of Indie 来源。

---

# TASK_STATE — lab_standalone goal gates repaired (2026-11-15)

Checkpoint: /Users/stan/code/ai/github/fork/hermes-agent/work/TASK_STATE.md

## Goal & acceptance
- Same as the section below: live `local-43961c...` goal carries a completion contract plus 4
  deterministic gates, managed only through the gateway `session.automation` path; no ontox
  business files are edited by this control-plane work.

## Current status (verified 2026-11-15 ~11:16 Asia/Shanghai)
- The goal was resumed after the 11-14 update; gate 1 ran and failed with exit 127
  (`/bin/sh: .venv/bin/python: No such file or directory`), so the goal paused via
  `quality gate exhausted 3 retries`. The gate/stop mechanism worked: it did not fake-pass.
- Root cause: earlier gates 1/3 referenced a per-app `.venv/bin/python`, but the monorepo's only
  venv is `/Users/stan/code/ai/cnb/ontox/.venv` (two levels above the session cwd
  `/Users/stan/code/ai/cnb/ontox/apps/lab_standalone`). lab_standalone has no `.venv` and no
  pyproject; it is a monorepo app run from the repo root (README + setup.cfg use
  `../../.venv/bin/python`).
- Fixed through `GatewayConnection` + `GatewayGoalManager` (`session.automation`) while the target
  session reported `idle`: cleared and re-added all 4 gates. Gates 1 and 3 now use
  `cd ../.. && .venv/bin/python ...` with repo-root `apps/lab_standalone/...` paths; gates 2 and 4
  were kept verbatim. All gates are back to attempts=0, exit=None; goal remains `paused`.

## Verification
- Read-only DB inspection + live `session.active_list`: status `paused`, paused_reason as above,
  gate1 attempts=4/exit127, gates 2-4 attempts=0, active row `idle`.
- Corrected gate 1 pytest path collects 833 non-E2E tests, exit 0 (repo-root venv).
- Corrected gate 3 pytest path collects 72 E2E tests, exit 0 (repo-root venv).
- From the session cwd, `sh -c 'cd ../.. && test -x .venv/bin/python ...'` exits 0;
  `tools/devops/family_login.py`, `docs/evidence/grafana_lab.{json,top,bottom}.png` and
  `docs/evidence/bench_impact.py` all exist.
- Gate-fix RPC: exit 0; refreshed state shows 4 gates with attempts=0/exit=None and status
  `paused`.

## Next action
- Report to the user: the goal paused itself on a broken gate path, the four gate commands are now
  repaired, and the next `/goal resume` will re-run gate 1 with the correct interpreter. Do not
  auto-resume the goal without the user's say-so (resuming would consume quota and execute the
  A/B/C work). If a gate fails again on resume, the stored contract requires repairing the real
  failure or stopping with the passed/failed gates listed — never degrading to a fake pass.

---

# TASK_STATE — Hermes goal state audit (2026-11-14)

Checkpoint: /Users/stan/code/ai/github/fork/hermes-agent/work/TASK_STATE.md

## Goal & acceptance
- Goal: user approved converting the `local-439...` three-gap objective into a completion contract with deterministic gates.
- Acceptance: persisted goal continuation carries its own concise outcome/verification/constraints; key A/B/C checks run as gates; live goal state is verified through the supported gateway `session.automation` path without editing ontox business files.

## Findings
- Live goal is `state_meta["goal:local-43961c5918331f530081d96a2795dbb42acb88a27b346310e713ce52edc4f9ca"]`: active, `turns_used=1/200`, empty contract/subgoals/gates, `last_verdict=continue`.
- Judge reason says the blueprint-wide open-ended goal was not complete; the assistant's “无未验证项” applied only to the port-script subtask.
- Code behavior is expected: `hermes_cli/goals.py:1961` increments after a completed goal turn; `:2027-2075` only marks done or continues based on judge; `hermes_cli/goals_status.py:22,59` renders the observed line.
- Real setup risk: the stored goal is only a mutable path reference, while the referenced prompt explicitly requires pasting the full separator text and says constraint changes must change the goal text itself. After goal creation, the referenced file was committed-modified at 16:03/16:04 and currently has further uncommitted edits in the ontox repo.
- At 16:30 there were three recent active rows; consumption/concurrency governors evaluate at turn completion, and the newest in-flight goal had not yet been evaluated.

## Applied control-plane update (16:44 Asia/Shanghai)
- Updated `local-43961c...` through `GatewayConnection` + `GatewayGoalManager` (`session.automation` owner path), while `session.active_list` reported the target `idle`.
- New goal: `完成 lab_standalone 三缺口 A/B/C：性能、可观测性、浏览器 E2E 全部可重复验证。`
- Persisted completion contract covers A benchmark thresholds, B live metrics/404/Prometheus/Grafana, C real-token Playwright E2E, core pytest, constraints, boundaries and blocked-stop behavior.
- Added 4 gates in the session cwd `/Users/stan/code/ai/cnb/ontox/apps/lab_standalone`: non-E2E pytest; live metrics + `/lab/metrics` 404 + Prometheus `up` + Grafana artifacts; authenticated E2E; 60s×20 impact benchmark with P95/P99/errors assertions.
- Resulting status: `⊙ Goal (active, 0/200 turns, contract, 4 gates)`.

## Verification
- SQLite read-only schema inspection + exact goal/session/message queries against `/Users/stan/.hermes/state.db` → exit 0.
- Read `hermes_cli/goals.py`, `hermes_cli/goals_status.py`, `hermes_cli/goal_command.py`, `gateway/run_goals.py`, prompt file, and ontox git history/status → exit 0.
- Diagnostic phase modified no production/live state; the later approved phase updated only the live goal control plane.
- Contract application RPC/script → exit 0; returned status/contract/all 4 gate commands.
- Pre-flight read-only checks → `/metrics` HTTP 200, gateway `/lab/metrics` HTTP 404, Prometheus target `up`, `family_login.py` exit 0 without printing the token.
- The four gates were configured but not executed as part of this control-plane update; they will run deterministically at the next goal evaluation.

## Next action
- Complete: report the persisted contract/gates and tell the user the next `/goal resume`/turn will execute them. If a gate fails, Hermes must repair or pause per the stored stop condition rather than consult the mutable blueprint.

---

# TASK_STATE — Z.AI 1302 transient throttle cooldown

Updated: 2026-11-12 18:52 Asia/Shanghai

## Goal & acceptance
- Goal: diagnose and fix "named custom provider 'zai' has no selectable API key" after Z.AI `429 / code 1302`, on BOTH auxiliary and main routes.
- Acceptance: behavior contracts prove `1302` is a short transient throttle, remains eligible for credential rotation, and does not persist a one-hour account-wide bench from either path; targeted tests and project checks pass.

## Constraints & decisions
- Do not print, copy, reset, or rotate user credentials; `auth.json` inspection is metadata-only.
- Preserve the existing dirty `work/TASK_STATE.md`; this section is additive.
- Recent fail-closed behavior (`14ad1d2a2e`) is correct: never send `no-key-required` to the remote endpoint.

## Environment / repo facts
- branch/upstream: `main...origin/main`, both at `14ad1d2a2e`; only `work/TASK_STATE.md` was modified before this task.
- `HERMES_HOME` unset; live profile is `/Users/stan/.hermes`, provider `zai`, model `glm-5.3`.
- `hermes auth list zai` → two keys, both `rate-limited (429)`, ~40m remaining at 23:21.
- Live pool metadata: both rows marked `429/1302` at 2026-11-11 23:02:19; no `last_error_reset_at`.
- Main and auxiliary routes all point at Z.AI; configured fallbacks are also Z.AI (`glm-5.3-flash`, `glm-5.2`), so same-provider cooling cannot recover immediately.
- `auxiliary.transient_retries: 0`, so aux failures rotate/bench the pool on the first Z.AI throttle.

## Key files & findings
- `hermes_cli/runtime_provider_custom.py:817` — emits the reported fail-closed `AuthError` when the pool yields no selectable key.
- `hermes_cli/runtime_provider_custom.py:577` — custom pool resolution skips every exhausted row and returns `None`.
- `agent/error_classifier.py:1260` — `1302` currently classifies as `rate_limit` but gets no reset hint.
- `agent/credential_pool.py:377` — multi-entry 429 default cooldown is 3600s; sole-entry transient cooldown is 60s.
- `agent/agent_runtime_helpers.py:1020` — aux path rotates on first 429 because `auxiliary.transient_retries` is 0.
- `agent/auxiliary_client.py:3597` — auxiliary pool recovery calls `mark_exhausted_and_rotate`; concurrent aux calls can therefore bench both Z.AI rows.
- `agent/auxiliary_client.py:3594` — auxiliary recovery now preserves the classifier's `reset_at` hint while retaining the original exception text.
- `tests/agent/test_auxiliary_error_classification.py:127` — existing `1302` test only asserts `rate_limit`, not the harmful one-hour cooldown.
- 2026-11-12 follow-up: live main-route `1302` at 18:28 still benched both keys for 3600s (55m remaining at 18:33), proving `cb6cad0c6c` covered aux only. Root cause: `agent/turn_recovery.py::_pool_error_context` returned the raw `extract_api_error_context` unchanged, dropping `classified.error_context.reset_at`.
- Fix: `_pool_error_context` now merges `classified.error_context` over the raw context (usage-window 402 branch unchanged); contract at `tests/agent/test_zai_rate_limit_primary_retry.py::test_main_route_1302_carries_short_reset_into_credential_pool`.

## Verification log
- `hermes auth list zai` → exit 0 — both key labels show `rate-limited (429)` with ~40m left (2026-11-11, masked labels only).
- metadata-only `jq` over `credential_pool.zai` → exit 0 — both rows are `429/1302`, marked at 23:02:19, no reset timestamp.
- `rg`/log inspection `/Users/stan/.hermes/logs/gateway.error.log` → matched `429 code 1302` from concurrent main/aux requests at 23:02; subsequent cron was blocked.
- `env -u UV_PYTHON_PREFERENCE scripts/run_tests.sh tests/agent/test_auxiliary_error_classification.py -q` → exit 1 before tests — isolated env rebuild failed because the configured index omitted `pilk==0.2.4` upload time; runner advises `https://pypi.org/simple`.
- `env -u UV_PYTHON_PREFERENCE UV_INDEX_URL=https://pypi.org/simple scripts/run_tests.sh tests/agent/test_auxiliary_error_classification.py -q` → exit 1, RED as expected — 9 passed, 1 failed: `KeyError: 'reset_at'`.
- Added the pool-boundary assertion to the RED contract, then reran it before the production edit → exit 1 — `KeyError: 'reset_at'`, proving classification alone did not reach the credential pool.
- `env -u UV_PYTHON_PREFERENCE UV_INDEX_URL=https://pypi.org/simple scripts/run_tests.sh tests/agent/test_auxiliary_error_classification.py -q` → exit 0 — 11 passed; includes a real temp-`HERMES_HOME` credential pool where only the failed Z.AI key is exhausted with a ≤60s reset window.
- Related regressions (`test_error_classifier.py`, `test_auxiliary_error_policy.py`, `test_auxiliary_client.py`, `test_credential_pool.py`, `test_credential_pool_routing.py`, `test_zai_rate_limit_primary_retry.py`) → exit 0 — 608 passed.
- `env -u UV_PYTHON_PREFERENCE UV_INDEX_URL=https://pypi.org/simple python scripts/check` → exit 0 — 18 checks ok; health reports 0 blocking, 0 advisory.
- 2026-11-12 RED: `scripts/run_tests.sh tests/agent/test_zai_rate_limit_primary_retry.py -q` → exit 1 — new main-path contract failed `ctx.get("reset_at") is None`; pool received only `{'reason': '1302', 'message': ...}`.
- 2026-11-12 GREEN: same file → exit 0 — 2 passed after `_pool_error_context` merge fix.
- 2026-11-12 related regressions (6 files: zai primary retry, codex token replay, route verdicts, billing carrythrough, pool revert, aux classification) → exit 0 — 44 passed, 0 failed.
- 2026-11-12 `env -u UV_PYTHON_PREFERENCE UV_INDEX_URL=https://pypi.org/simple python scripts/check` → exit 0 — 18 checks ok; health 0 blocking, 0 advisory.

## Current status & next steps
- Done (aux, `cb6cad0c6c`): reproduced the pool-wide bench, traced classifier + aux recovery, added the short `1302` Z.AI hint, preserved it across aux recovery, verified against a temp home.
- Done (main, 2026-11-12): RED→GREEN contract proving the main route hands the classifier's 60s `reset_at` to the credential pool; regressions + `scripts/check` green; diff reviewed (2 task files only).
- Done: committed `1c9bb90a5ae` ("fix(agent): carry Z.AI 1302 short cooldown on main route"), pushed to `origin/main` (`bf1872fa82..1c9bb90a5a`); pre-commit/pre-push `scripts/check` both green. Only `work/TASK_STATE.md` remains intentionally uncommitted.

## Open risks / blockers / unverified
- Need to verify whether the Z.AI API documents an exact 1302 reset interval; absent that, use a conservative short cooldown consistent with existing transient-throttle behavior.
- Existing live cooldown will not disappear from the current auth store merely because code is fixed; recovery options are wait, add an independent-account key, or switch provider.
- Running gateway (started 11:42 on 2026-11-12) already imports the classifier fix; the main-route fix requires the gateway to be restarted onto the new commit before it takes effect for new 1302 marks.
- Broader unrelated issues observed: configured fallback chain is entirely same-provider Z.AI, and some background auxiliary fallbacks pass GLM model names to DeepSeek; not part of this atomic fix unless required by tests.
- User-facing error text to preserve: `named custom provider 'zai' has no selectable API key for https://open.bigmodel.cn/api/coding/paas/v4; its credential pool may be cooling down after a rate limit. Check hermes auth list zai or configure providers.zai.api_key/key_env/key_cmd. Placeholder authentication was not sent remotely.`

---

# TASK_STATE — Goal consumption governors

Updated: 2026-11-11 11:42 Asia/Shanghai

## Goal & acceptance
- Goal: prevent the 2026-11-11 failure mode where 3 open-ended goals consumed the 5h quota in ~2h (measured 1,090 zai calls / 118.5M input tokens).
- Acceptance: per-goal API-call budget and concurrent-goal cap behave through `evaluate_after_turn`; new tests plus goal regressions and `python scripts/check` pass; only the two task files are committed and pushed.

## Constraints & decisions
- Do not re-investigate the 00:40–02:40 usage; diagnosis is accepted.
- `goals.max_api_calls` default 120, `goals.max_concurrent` default 2, 0 disables each.
- `done`/`blocked` verdicts are decided before governors, so completion is never stolen.
- Newest goals park when concurrency exceeds the cap; old goals keep slots. Only goals with recent `created_at`/`last_turn_at` count (1h window), avoiding dormant stale active rows.
- Legacy goals with no baseline lazily anchor at first evaluation; `/goal resume(reset_budget=True)` re-anchors. Quota auto-resume must use `reset_budget=False`.

## Files
- `hermes_cli/goal_consumption.py` — NEW topical sibling: governor config, SessionDB counter scan, concurrency scan, parking/budget mixin.
- `hermes_cli/goals.py` — state baseline field, manager kwargs/anchoring, continuation call sites; facade is 2,338 lines vs 2,345 baseline.
- `hermes_cli/goals_status.py` — owner status/introspection moved into the existing status sibling.
- `tests/hermes_cli/test_goal_consumption_governors.py` — 10 behavior tests.
- `website/docs/user-guide/configuration.md`, `website/docs/user-guide/features/goals.md`, `website/docs/reference/slash-commands.md` — config-key documentation.

## Verification so far
- RED: detached worktree at HEAD + only the new test file → 10 failed / 0 passed, exit 1 (`GoalManager` lacked governor kwargs).
- GREEN + regression: 24 goal-related files → 226 passed, 0 failed, 2 skipped, exit 0.
- Docs: `tests/ci/test_docs_drift.py` → 2 passed, exit 0.
- Target ruff: four Python task files + docs → all checks passed.
- `git diff --check` → exit 0.
- Health: task files clean; full health run still reports only the unrelated staged `agent/auxiliary_client.py` line-count issue.

## Current status
- Committed `9d308cea2e4` (`feat(goals): add consumption governors`).
- Isolated commit check: `env -u UV_PYTHON_PREFERENCE python scripts/check --commit HEAD` → 18 checks ok.
- Pushed to `origin/main`; pre-push hook also ran scripts/check successfully.
- Working tree still contains the separate staged aux work and this scratch state file; no task source files remain modified.

## Risks / notes
- Default 120 calls may pause legitimate long-running work; user can raise `goals.max_api_calls` or set 0.
- Tests must use `scripts/run_tests.sh`; user environment exports `UV_PYTHON_PREFERENCE=only-managed`, which must be unset.

---

# TASK_STATE — 2026-11-13 repo housekeeping (commit/push/merge)

Checkpoint: /Users/stan/code/ai/github/fork/hermes-agent/work/TASK_STATE.md

## Goal & acceptance
- Goal: 用户指令「该提交的提交、该推送的推送、该合并的合并」——清空本仓未推送/未合并遗留。
- Acceptance: 工作区干净；本地 `main == origin/main`；PR #11 状态 MERGED；`codex/doctor-actionable-summary` 并入 main；门禁检查通过。

## Progress (2026-11-13 23:32 Asia/Shanghai)
- 起点：工作区 0 变更；`main` ahead `origin/main` 2774 / behind 0。
- `codex/doctor-actionable-summary`（5 commits：gateway off-loop ×4 + doctor actionable summary）merge-tree 干净，待并入。
- `codex/fix-feishu-preauth`（PR #11，2 commits）merge-tree 冲突：仅 `plugins/platforms/feishu/adapter.py` 内容冲突；`tests/gateway/test_feishu.py` 自动合并。该分支把 webhook 安全拆到 `adapter_webhook_security.py` 并改为「先认证后配额」。
- `oauthlib-security-floor` detached worktree `9d431491a3` 已是 main 祖先，无遗留；`codex/read-think-gate-auth-flow` 为旧 main 指针，已并入。
- 推送门禁：`core.hooksPath=/Users/stan/.hermes/githooks/pre-push` 中继回仓内 `.git/hooks/pre-push`（lefthook → scripts/check）。
- 23:40 milestone：`codex/doctor-actionable-summary` 已并入 main（merge `99657f6ebdf`，pre-commit `scripts/check` 19 checks ok）。
- 23:4x milestone：期间 origin/main 被外部推进到 `7c36f81d1f`（原先 2774 个未推送提交已不在待办内；main 当时 ahead 6/behind 0）。
- 23:5x milestone：`codex/fix-feishu-preauth` 冲突已解（adapter.py 保留双 mixin：WebhookSecurity + SyntheticEvents；handler 采用 PR #11 的先认证后配额实现，HEAD 同类内联修复被其超集替代），merge commit `1671c35d680`。
- 验证：`env -u UV_PYTHON_PREFERENCE UV_INDEX_URL=https://pypi.org/simple scripts/run_tests.sh tests/gateway/test_feishu_webhook_security.py tests/gateway/test_feishu.py tests/gateway/test_local_create_staging_off_loop.py tests/hermes_cli/test_doctor_actionable_summary.py -q` → exit 0，4 files，80 passed / 0 failed / 7 skipped。
- 23:42 push 结果：本地 `git push origin main` 的 ref 更新输给并发自动推送（remote rejected: cannot lock ref），但 fetch 后核实 `main == origin/main == 1671c35d680`（0 ahead / 0 behind）；该次 push 的 pre-push `scripts/check` 已全绿（19 checks ok，health 0/0）。
- PR #11 实测：state=MERGED，mergeCommit=1671c35d680，mergedAt=2026-11-13T15:42:08Z。

## Next action
- 提交本检查点收尾 commit 并推送；成功判据 exit 0 或（若再遇并发推送竞态）fetch 后 `main == origin/main` 且工作区干净；失败则保留未推送 commit 并如实汇报。

---

# TASK_STATE — Z.AI 充值卡重置后清除本地冷却 (2026-11-16)

Checkpoint: /Users/stan/code/ai/github/fork/hermes-agent/work/TASK_STATE.md

## Goal & acceptance
- 用户确认 GLM 充值/重置卡已经重置 5 小时限额；目标是让 Hermes 立即恢复 `zai/glm-5.3`。
- 验收：本地 `zai` credential/model cooldown 清空，且一次最小真实 zai 请求成功。

## Result (2026-11-16 14:43 Asia/Shanghai)
- 根因：上游额度已由重置卡恢复，但 Hermes `auth.json` 仍持久化两个 `zai` 条目的
  `model_cooldowns["glm-5.3"]=2026-11-16 16:31:17 +08:00`，导致继续本地拒选。
- 执行 `hermes auth reset zai` → `Reset status on 2 zai credentials`，未读取/输出密钥。
- 元数据验证：清理前 model cooldown 项合计 4，清理后 0；两个条目均有 `status_cleared_at`。
- `hermes auth status zai` → `zai: logged in`。
- 最小真实请求：`hermes --provider zai -m glm-5.3 -z '只输出 OK'` exit 0，输出 `OK`。

## Next action
- 完成：直接重试原 Hermes 会话即可。若后续再次 429，先读最新日志原文确认新 reset 时间/错误码，
  不要在未确认前重复 reset。

## Follow-up UX fix (2026-11-16 14:49 Asia/Shanghai)
- 用户反馈本地冷却体验差。保留防重试风暴的冷却本身，但修正不可诊断/不可恢复的 UX：
  `hermes auth list` 现在显示 active `model_cooldowns`、剩余时间和外部额度重置后的
  `hermes auth reset <provider>` 提示；named custom provider 缺 key 错误也直接提示该恢复命令。
- TDD：新增 `test_auth_list_shows_active_model_cooldowns` 和错误文案断言；先实测 2 个目标测试红
  （auth list 无模型冷却、错误无 reset 提示），实现后目标测试绿。
- 验证：`scripts/run_tests.sh tests/hermes_cli/test_auth_commands.py
  tests/hermes_cli/test_runtime_named_custom_fail_closed.py -q` → 29 passed / 0 failed；
  `scripts/check --only ruff` → 1 check ok；全量 `python scripts/check` → 21 checks ok
  （health 0 blocking / 0 advisory）；`git diff --check` exit 0。
- 待办：审阅并提交 4 个任务文件后推送；`work/TASK_STATE.md` 继续按惯例不提交。

## Final result (2026-11-16 14:57 Asia/Shanghai)
- 首次 commit 被本地 contract hook 拦截：两个新增 helper 缺 Contract docstring；已补充后重试。
- 提交 `cade38041f` (`fix(auth): surface model cooldown recovery`)；commit hook 再次全量
  `scripts/check: 21 checks, ok`。
- 已推送 `origin/main`: `451b2a8af1..cade38041f`；pre-push 再次 `scripts/check: 21 checks, ok`。
- 工作区仅剩 `work/TASK_STATE.md` 未提交（按本任务惯例保留）。
# TASK_STATE — Hermes goal mode stall diagnosis (2026-11-17)

Updated: 2026-11-17 23:31 Asia/Shanghai
Checkpoint: /Users/stan/code/ai/github/fork/hermes-agent/work/TASK_STATE.md
Task identity: hermes-agent / user-reported goal mode stuck

## Goal & acceptance
- User goal (latest, authoritative): explain why Hermes goal mode is stuck and not progressing.
- Acceptance: identify the exact goal/session and its durable state; find the last real execution,
  error, governor, lease, or scheduler event; distinguish “actively running” from “queued/paused”
  and “UI stale”; cite logs, DB rows, process state, and code path. Diagnosis remains read-only.

## Current progress
- Restored the previous lease investigation and confirmed its separate root cause (877s macOS sleep
  vs 300s lease). That task is complete; this new goal-stall task supersedes it for current work.
- Disk check: branch `main...origin/main`, only `work/TASK_STATE.md` modified. Old gateway PID 33911
  is gone. A new likely gateway PID 70264 started at 22:55 and is CPU-active.
- Schema check: goal state is persisted in `state_meta`; queue/intents also appear in
  `conversation_generations` and `async_delegations`. No table named `goals`.
- ROOT CAUSE / STATE PROVED:
  - `goal:local-c286…` is paused: `goal API-call budget exhausted (154/120 calls since set)`.
  - `goal:local-003e…` is paused: `goal API-call budget exhausted (135/120 calls since set)`.
    Its already-admitted turn continued until 23:31:07 and returned a 418-char response; pause
    prevents the next automatic continuation, not an in-flight turn.
  - `goal:local-4158…` is active but `turns_used=0/200`; its first turn is still running.
    Logs show continuous API/tool progress through 23:31:15 (API #62, patch attempt). `turns_used`
    increments only in `GoalManager.evaluate_after_turn` (`hermes_cli/goals.py:1961-1963`), so 0/200
    during a long first turn is expected, not a stall.
  - `goal:local-fd4594…` is active, `turns_used=1/200`, one `goal_judge` transport failure
    (`APITimeoutError`); threshold is persistent consecutive failures, so one timeout does not pause it.
- Config fact: `/Users/stan/.hermes/config.yaml` sets only `goals.max_turns: 200`; the effective
  API-call cap remains the implementation default `120`. Pause logic is
  `hermes_cli/goal_consumption.py:124-137`.
- Latest live activity (read-only DB query): sessions 003e, 4158, and fd4594 had last activity
  23:30:11, 23:30:55, and 23:30:20 respectively; logs then showed 003 response at 23:31:07 and
  4158 API/tool work at 23:31:15. Therefore the active goals are not dead.
- Gateway PID 70264 is alive and CPU-active. A 3s macOS `sample` shows main-thread SQLite work,
  matching repeated `owner_loop_guard` warnings that synchronous SessionDB reads run on the event
  loop. This can make UI updates feel slow, but continuous log progress proves it is not the
  primary “not moving” state; the definite pause causes are API-call budgets and first-turn accounting.

## Next executable action
- Report the diagnosis. Optional user actions (not executed): run `/goal resume` on a paused goal to
  reset its API budget, or set `goals.max_api_calls: 0` / a higher value in config.yaml after review.
  For the two active goals, wait for the current long turns; `turns_used` updates only after they end.

## Risks / unverified
- Exact rendering in the user's visible UI window was not inspected; durable state and backend logs
  are authoritative for whether work is progressing.
- Synchronous event-loop DB reads are a real performance smell and can worsen perceived latency,
  but this diagnosis has not proven they caused the goal pause.
- No Hermes source/config/process state has been changed.

# TASK_STATE — Goal pause/interrupt repository wrap-up (2026-11-17)

Updated: 2026-11-18 00:03 Asia/Shanghai
Checkpoint: /Users/stan/code/ai/github/fork/hermes-agent/work/TASK_STATE.md
Task identity: wrap up uncommitted work left by paused/interrupted Hermes goals

## Goal & acceptance
- User goal (latest, authoritative): after goal pause or external termination, inspect residual
  uncommitted content and perform a safe, verified wrap-up.
- Acceptance: identify every affected repository; distinguish stable residue from files still being
  written by live goals; only commit/push coherent verified work; preserve unrelated user edits.

## Current progress
- Read `coding-conventions` skill (Git/file discipline). Read-only repo checks:
  - Hermes repo: branch `main...origin/main`; only scratch `work/TASK_STATE.md` modified.
  - atomatch repo: branch `main...origin/main`; clean.
  - model-lab repo: branch `codex/nextgen-model-lab...origin/codex/nextgen-model-lab`; one modified
    Java IT file with +10 lines (the earlier `git diff --stat` reflected a larger in-flight version).
- model-lab residual file:
  `backend/src/test/java/com/ist/lab/experiment/adapter/SuspiciousReconciliation187IT.java`,
  modified at 23:41:30. Logs prove live goals `local-fd4594…` and `local-4158…` were still patching
  and running tools through 23:41:30. Do NOT commit while these writers are active.
- Recheck at 23:44-23:45: model-lab goal completed its own wrap-up; commit `c3b3ce0` (23:42:39 +0800)
  is pushed on `codex/nextgen-model-lab`, and its working tree is clean/synced.
- New moving residue: atomatch `atomatch/index/searcher.py` is modified (+3/-3), mtime 23:43:50.
  Session rows tie active `local-4158…` to cwd
  `/Users/stan/code/项目/成都农商反洗钱/2026/amlspython/atomatch`; its log showed a patch at 23:43:50.
  `local-fd4594…` remains active in the model-lab/git working area.
- 23:45:49 recheck: model-lab is no longer clean; active `local-fd4594…` created staged/new
  `backend/src/test/java/com/ist/lab/experiment/ExperimentLifecycleE2e187IT.java` (+153 lines).
  Log shows write at 23:45:10, diff-debt guard clearance and another patch at 23:45:40.
- 23:47:35 milestone: atomatch goal completed its own wrap-up. Commit
  `2399086f323207aae80ada74453b6c516f3681d2` (23:46:45 +0800) is pushed; atomatch `main` is
  clean and equals `origin/main`.
- 23:48-23:50 monitoring: model-lab fd4594 remains active. The new IT is intent-to-add/working-tree
  content (index blob empty; worktree 155 lines after a 23:49:15 patch), not yet a real staged commit.
  Project `AGENTS.md` requires backend `mvn test` and forbids `git add -A`.
- 23:51-23:55 monitoring: fd4594 expanded the in-flight unit to 4 paths — modified
  `ExperimentController.java`, `ExperimentLifecycleService.java`, new `BridgeIds.java`, and the
  lifecycle IT (158 lines). Session context compression completed at 23:53:27 and execution resumed;
  patches continued through 23:55:14. This remains active work, not stable residue.
- 00:00:32 milestone: model-lab fd4594 completed its own wrap-up. Commit
  `4b44c1c2de6f3968520b092098b3bcbc43068a2f` (23:59:24 +0800) is pushed; branch
  `codex/nextgen-model-lab` is clean and equals `origin/codex/nextgen-model-lab`.
  Commit stats: 4 files, +225/-4 (`BridgeIds.java`, controller/service changes, lifecycle IT).
  Commit message records 187 real-machine E2E 0/1→1/1 and no-environment suite 167 green.
- 00:02:13 milestone: fd4594 also committed/pushed follow-up docs `2d60d0d` (design v0.33 and
  ignored work-ledger note); model-lab returned to clean/synced after that commit.
- Goal durable state: c286 and 003e are paused by API budget; fd4594 and 4158 remain active. This is
  why residue may continue changing even after an older goal is paused.

## Next executable action
- Deliver the final wrap-up report from this checkpoint. Success criterion: report exact commit
  hashes, clean/synced states, independent test result, the Java-version diagnostic, and the one
  intentional Hermes scratch-file modification. Failure boundary: do not claim active fd4594/4158
  sessions are terminated; report them as still capable of creating future work.

## Verification evidence
- `git status --short --branch` run separately in Hermes, model-lab, atomatch.
- model-lab diff initially showed a larger reconciliation/report change; later status/stat showed the
  file still changing and +10 lines at the check time. This inconsistency is explained by live writes.
- `rg` over `/Users/stan/.hermes/logs/agent.log` found fd4594 patch completion at 23:41:30 and 4158
  active API/tool work through 23:41:30.
- 23:44-23:45 checks: model-lab `git status --short --branch` clean/synced; latest pushed commit
  `c3b3ce0`; atomatch status showed only `M atomatch/index/searcher.py`; `git diff --stat` = +3/-3;
  session rows show 4158 cwd atomatch and fd4594 cwd model-lab/git, both without `ended_at`.
- 23:45:49 checks: atomatch still +3/-3; model-lab has new +153-line IT file; both session rows still
  lack `ended_at` and show last activity at 23:45:44/23:45:34 respectively.
- 23:47:35 checks: atomatch clean/synced after commit `2399086`; model-lab still has staged +154-line
  IT file and fd4594 remained active through at least 23:47:26.
- 23:50:22 checks: model-lab still only has the new 155-line lifecycle IT; HEAD remains pushed
  `c3b3ce0`; fd4594 was active through 23:50:18.
- 23:55:31 checks: model-lab diff = 3 tracked files +162/-4 plus untracked `BridgeIds.java`; HEAD
  remains pushed `c3b3ce0`; fd4594 active through at least 23:55:23.
- 00:00:32 checks: model-lab clean/synced at pushed `4b44c1c`; atomatch previously verified
  clean/synced at `2399086`; fd4594/4158 session rows still lack `ended_at` but no known dirty
  business repo remains.
- Initial independent model-lab backend `mvn test` used inherited Java 17 → exit 1 before tests:
  existing class files were Java 21 (`version 65.0`) and runtime supported only `61.0`;
  `pom.xml` declares `<java.version>21</java.version>`.
- Correct environment: `JAVA_HOME=/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home
  mvn test` in `backend/` → exit 0 at 00:01:18; `Tests run: 167, Failures: 0, Errors: 0,
  Skipped: 0`, build success in 8.244s. The environment-gated 187 IT is not included without
  `LAB_187_URL`; its real-machine result is from the goal/commit evidence, not independently rerun.
- 00:03:07 final checks: model-lab clean/synced at `2d60d0d`; atomatch clean/synced at `2399086`;
  Hermes clean with upstream except intentional `M work/TASK_STATE.md`; `git diff --check` passed
  in all three repositories after removing the checkpoint's trailing blank line.

## Risks / blockers
- No known business-repo residue remains. fd4594 and 4158 sessions were still active through
  00:02:56, so they may create future work after this snapshot; stopping them was not authorized.
- `work/TASK_STATE.md` is intentionally modified as the recovery checkpoint and is not a business
  code residue; do not commit it unless the user explicitly asks.
- No Hermes/model-lab/atomatch source or config was changed by this wrap-up task; model-lab test
  artifacts remained ignored under `backend/target/`.

# TASK_STATE — main 分支 scripts/check 红了（2026-12-01 16:00，会话 local-89e7214de7f9）

## 现象
合并官方上游的提交 `8b24d021d3` 之后，main 上任何提交都被 pre-commit 拦：`scripts/check` 24 项里 4 项失败
（tool-classification、agents-md、shims、backend-imports）。

## 实测归因（合并前父提交 145fd46f43 用独立工作区对照）
- tool-classification：合并前绿 → 合并后红（回归）。tools/results.py:1205、tools/terminal_tool.py:187 持有写工具名字面量。
- agents-md：合并前绿 → 合并后红（回归）。AGENTS.md 12139 > 12100；根+gateway 链 30606 > 30600。
- shims：合并前绿 → 合并后红（回归）。tools/browser_session.py 与 scripts/move/generate_shims.py 输出不一致，需重跑该脚本。
- backend-imports：合并前已红（rc=2），非本次合并引入。gateway/run_runtime_init.py:221、persistence/sqlite/_state/dbfile.py:589-590。

## 待办（归上游合并会话处理，本会话未动这些文件）
1. 修上面 3 项回归；backend-imports 单独决定修或加豁免。
2. 修完后被挡住的提交：tests/scripts/test_run_tests_parallel_no_proxy.py（新）、
   tests/hermes_cli/test_plugins_cmd_catalog.py（临时仓库提交加 `-c core.hooksPath=/dev/null`），已在暂存区，测试 84 条全绿。
