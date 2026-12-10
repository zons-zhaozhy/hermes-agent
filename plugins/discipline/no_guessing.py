"""
瞎猜根治闸门插件（用户 0826 拍板：纪律要机械强制，不要口头承诺）
=================================================================

针对的三种瞎猜（均有 0826 实锤案例）：
  1. 命令标识符未查证就使用——deploy.sh cloud loom / loom-frontend 连错两次，
     正名 loom-backend 在 build.sh --list 注册表里。规则：带服务名的 deploy/build
     命令，服务名必须出现在本会话成功执行过的 --list 输出里，否则 block 先查。
  2. 报错后原样重试——CDP 失联时同命令连发。规则：与上次失败命令相同的命令
     （归一化空白后逐字相同）→ block；同一命令累计失败 2 次后再发 → block 逼换策略。
  3. 「应该是/大概」当事实——由失败后 pre_llm_call 注入三条纪律提醒兜底
     （LLM 内部状态无法程序检测，只能失败时刻提醒）。

实现纪律：
  - 只用 shlex 切令牌 + 集合成员判断，无正则扫文本（防 CPU100% 陷阱）。
  - 状态经 plugins._shared_state 会话隔离，自动过期清理。
  - 只拦 terminal 工具；只读命令（--list/ps/ls/grep）永不拦。

Contract:
  Preconditions: plugin system provides pre_tool_call / post_tool_call hooks
                 with session_id, tool_name, args, result(exit_code).
  Postconditions:
    - identical-to-last-failed command blocked;
    - command failed twice blocked until its normalized form changes;
    - deploy/build service-name command blocked unless name appears in
      session's last successful --list output;
    - read-only commands never blocked.
  Invariants: plugin never raises out of hooks; never blocks --list itself.
"""

import json
import logging
import shlex
import sqlite3
from typing import Optional

from plugins._shared_state import get_session_state

logger = logging.getLogger(__name__)

_STATE_PREFIX = "no_guessing"

# ============ 累教不改升级机制（0826 用户拍板：三级惩罚阶梯） ============
# L1 默认: 拦截+正解提示
# L2 累犯(30天窗口内同规则>=3次): 拦截消息前置累犯警告+注入针对性上下文
# L3 顽劣(30天窗口内同规则>=8次): 收窄放行面, 14天无新违规降级
_VIOLATION_WINDOW_DAYS = 30
_DEMOTION_WINDOW_DAYS = 14
_L2_THRESHOLD = 3
_L3_THRESHOLD = 8
_L3_SLEEP_LIMIT = 3  # L3 时 R5 的 sleep 上限从 10s 收窄到 3s


def _db_path():
    """Contract: 返回 outcomes.db 路径（复用既有库, 不新建）。"""
    import os
    from pathlib import Path
    home = os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes"))
    return Path(home) / "outcomes.db"


def _ensure_violations_table(conn: sqlite3.Connection) -> None:
    """Contract: Postconditions: 表/列/索引就绪；首次建列后回填已 commit（幂等）。

    历史缺陷（2026-10-10 实证）：迁移曾在无 commit 的只读路径上执行——
    ALTER(DDL) 隐式提交持久化而回填 UPDATE(DML) 被 close 回滚，「列存在」
    幂等判据随之短路，回填永久丢失。现回填随列新建一次性执行并显式 commit。
    """
    conn.execute(
        "CREATE TABLE IF NOT EXISTS violations ("
        " id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " rule TEXT NOT NULL,"
        " command TEXT NOT NULL,"
        " level TEXT,"
        " session_id TEXT,"
        " timestamp TEXT NOT NULL,"
        " outcome TEXT NOT NULL DEFAULT 'block')"
    )
    # 回填按执法路径确定性推断：R6 全路径唯一出口是 modify（2026-09-20 起）、
    # R5 组合式唯一出口是 HINT 放行（2026-09-26 起），其余只走 block。
    cols = {row[1] for row in conn.execute("PRAGMA table_info(violations)")}
    if "outcome" not in cols:
        conn.execute("ALTER TABLE violations ADD COLUMN outcome TEXT NOT NULL DEFAULT 'block'")
        conn.execute(
            "UPDATE violations SET outcome='rewrite' WHERE rule='R6' "
            "AND timestamp >= '2026-09-20'")
        conn.execute(
            "UPDATE violations SET outcome='hint' WHERE rule='R5' AND level='L1' "
            "AND timestamp >= '2026-09-26' "
            "AND (command LIKE '%;%' OR command LIKE '%&&%')")
        conn.commit()
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_viol_rule_ts ON violations(rule, timestamp)"
    )


def _record_violation(rule: str, command: str, level: str, session_id: Optional[str],
                      outcome: str = "block") -> bool:
    """写入前科档。Contract: 失败静默(库不可用不阻断拦截), 返回是否成功。
    outcome: block=真拦截 / rewrite=机械改写救回 / hint=提醒放行（审计口径分列）。"""
    import datetime
    try:
        conn = sqlite3.connect(_db_path(), timeout=5)
        try:
            _ensure_violations_table(conn)
            conn.execute(
                "INSERT INTO violations (rule, command, level, session_id, timestamp, outcome) "
                "VALUES (?,?,?,?,?,?)",
                (rule, command[:500], level, session_id,
                 datetime.datetime.now().isoformat(timespec="seconds"), outcome),
            )
            conn.commit()
            return True
        finally:
            try:
                conn.close()
            except Exception:  # noqa: D5 — close 失败不掩盖 INSERT 结果
                logger.warning("no-guessing: violations 连接关闭失败", exc_info=True)
    except Exception as e:  # noqa: D5 — 档案失败不阻断拦截主流程
        logger.warning("no-guessing: violations 记档失败 %s", e)
        return False


def _violation_stats(rule):
    """查询规则前科。Contract: 返回 (window_count_30d, last_ts, days_since_last); 库不可用返回 (0,None,None)。"""
    import sqlite3
    import datetime
    try:
        conn = sqlite3.connect(_db_path(), timeout=5)
        try:
            _ensure_violations_table(conn)
            cutoff = (
                datetime.datetime.now()
                - datetime.timedelta(days=_VIOLATION_WINDOW_DAYS)
            ).isoformat(timespec="seconds")
            row = conn.execute(
                "SELECT COUNT(*), MAX(timestamp) FROM violations "
                "WHERE rule=? AND timestamp>=?",
                (rule, cutoff),
            ).fetchone()
            cnt, last = row[0] or 0, row[1]
            days = None
            if last:
                days = (
                    datetime.datetime.now()
                    - datetime.datetime.fromisoformat(last)
                ).days
            return cnt, last, days
        finally:
            conn.close()
    except Exception as e:  # noqa: D5
        logger.warning("no-guessing: violations 查档失败 %s", e)
        return 0, None, None


def _current_level(rule):
    """Contract: 返回 'L1'|'L2'|'L3'——L3 需 30 天窗口计数>=8 且最近一次违规在 14 天内。"""
    cnt, _last, days_since = _violation_stats(rule)
    if cnt >= _L3_THRESHOLD and days_since is not None and days_since <= _DEMOTION_WINDOW_DAYS:
        return "L3"
    if cnt >= _L2_THRESHOLD:
        return "L2"
    return "L1"


def _block_with_escalation(rule, command, base_message, session_id):
    """统一拦截出口：升级消息 + 记档 + L2 注入上下文。
    Contract: 总是返回 block dict; 副作用=violations 表新增一行。"""
    level = _current_level(rule)
    cnt, last, _days = _violation_stats(rule)
    _record_violation(rule, command, level, session_id)
    msg = base_message
    if level != "L1":
        msg = (
            f"⚠ [累犯升级 {level}] 规则 {rule} 30 天内第 {cnt + 1} 次违规"
            f"（上次: {last}）。再犯将收窄放行面——这条规则你已证明靠不住，"
            f"必须从源头改习惯。\n\n{base_message}"
        )
    out = {"action": "block", "message": msg}
    if level == "L2":
        out["context"] = (
            f"[累犯上下文] 规则 {rule} 已违规 {cnt} 次（30 天窗口），"
            f"最近一次 {last}。本次拦截为第 {cnt + 1} 次。"
        )
    return out


def _state(session_id):
    """Contract: 返回本插件命名空间的会话状态 dict。"""
    return get_session_state(session_id, namespace=_STATE_PREFIX)

_BLOCK_IDENTICAL = (
    "[NO-GUESSING BLOCK] 这条命令与上一次失败的命令逐字相同——禁止原样重试。\n"
    "先读上次报错全文，定位到 文件:行号 或明确拒绝原因，改完命令再发。"
)

_BLOCK_TWICE = (
    "[NO-GUESSING BLOCK] 这条命令本会话已失败 2 次——禁止第三次。"
    "换策略：改思路、换工具、或先跑只读命令拿事实。"
)

_BLOCK_UNVERIFIED_NAME = (
    "[NO-GUESSING BLOCK] 命令携带服务名 {names}，但本会话没有执行过 "
    "build.sh/deploy.sh --list 拿到注册表输出，无法证明该名字存在。\n"
    "瞎猜服务名已被实锤多次（loom/loom-frontend 均为错名）。"
    "先跑: bash deploy/build.sh --list （或对应 --list），确认正名后再部署。"
)

_REMINDER_AFTER_FAIL = (
    "[瞎猜纪律提醒] 刚才的工具调用失败了。先别急着再发命令，照下面四条检查一遍：\n"
    "1. 命令里用到的名字、路径、端口、账号、配置值，必须是这一轮工具输出里亲眼看到过的，"
    "不能凭记忆写。\n"
    "2. 同一条命令不要再发第二遍。先把报错从头读完，找到出错的地方；"
    "同一种错出现两次，就换办法。\n"
    "3. 没查过的就写「未查证」。不要把「应该是」「大概是」当事实，更不能拿它当命令参数。\n"
    "4. 下结论说「是因为某某」之前，先把环境方面的原因一个个排除掉"
    "（白名单没配、参数位置填错、IP 不在白名单之类）。"
    "要把结论记进记忆，必须连着写上失败的根因和能复现的命令。"
)

# 触发服务名核验的命令片段（按子串判断，集合小且稳定）
_NAME_CHECK_MARKERS = ("deploy.sh cloud", "cloud-svc-run", "build.sh", "deploy.sh local", "deploy.sh build")
# 永不拦截的只读标志
_READONLY_PASSES = ("--list", "-h", "--help")

# 规则4：长日志未预过滤——docker logs / docker compose logs 必须带 --tail / -f 配合 grep，
# 或本身含 grep/awk/head 管道。裸 docker logs 会把全量日志灌进上下文。
_BLOCK_RAW_LOGS = (
    "[NO-GUESSING BLOCK] docker logs 裸奔未预过滤——全量日志会撑爆上下文。\n"
    "先预过滤: docker logs {name} --tail 100 2>&1 | grep -E 'ERROR|WARN' | head -20\n"
    "或按关键词取根因行，禁止拉完整堆栈。"
)

# 规则5：纯 sleep 干等轮询（长任务铁律：>60s 或 network 一律 background+notify）
_BLOCK_SLEEP_LOOP = (
    "[NO-GUESSING BLOCK] 检测到纯 sleep 干等。铁律：长任务(>60s/含网络)一律 "
    "background=true + notify_on_complete=true，用 process wait/poll 管理，禁止 sleep 干等。"
)
# 2026-09-26 R5 处置（回退治理）：sleep>limit 且命令含「;后续检查」组合（如
# `sleep 90; grep -c OK log`）是轮询退化姿势——比 background 弱但非干等，
# 曾被一并 block 导致密度 7 天不降（2.39→2.78/千，violations 实测主力形态）。
# 组合式降级为注入提醒（不改写不阻断），纯 sleep（无后续动作）才 block。
_SLEEP_COMBO_HINT = (
    "[NO-GUESSING 提醒] sleep 后接检查命令是轮询退化姿势——长任务正解="
    "background=true + notify_on_complete + process wait/poll。本次放行，下次改姿势。"
)

# 规则6：诊断命令吞错——2>/dev/null 会把报错证据扔掉，违反 log-first 诊断纪律
# （仅处理诊断类命令；编译/构建输出重定向属正常用法不碰）。机械改写 2>&1，不 block。

# 规则8：跨架构本地构建——本机 arm64 上 docker build 默认产 arm64 镜像；云端 amd64
# 交付禁本地构建（QEMU 跨架构下原生扩展必崩，1023 booster rolldown/binding 实锤）。
# 显式 --platform 在场=明知故为，放行；本机自用 arm64 镜像也合法，故 HINT 提醒放行
# 不阻断（与 R5 组合式同档），记档 outcome=hint 保留习惯度量。
_CROSS_ARCH_HINT = (
    "[NO-GUESSING 提醒 R8] 本机为 arm64，docker build 未带 --platform。"
    "若该镜像用于云端 amd64 部署：禁本地构建——QEMU 跨架构下原生扩展（binding/"
    "二进制依赖）必崩，实测踩坑。正解=rsync 源码树上云原生构建。"
    "本次放行；确属本机自用 arm64 镜像可忽略本提醒。"
)

_SHELL_COMMAND_BOUNDARIES = ("&&", "||", ";", "|", "&", "do", "then", "else", "(", "{")


def _is_command_position(idx: int, tokens: list) -> bool:
    """Contract: tokens[idx] 是否处于独立命令起始位（首位或分隔符之后）。"""
    if idx == 0:
        return True
    return tokens[idx - 1] in _SHELL_COMMAND_BOUNDARIES


def _find_docker_build_call(tokens: list) -> bool:
    """Contract: tokens 中存在命令位 docker 之后接 build / compose build 时返回 True。"""
    for i, tok in enumerate(tokens):
        if tok != "build" or i == 0:
            continue
        prev = tokens[i - 1]
        if prev == "docker" and _is_command_position(i - 1, tokens):
            return True
        if prev == "compose" and i >= 2 and tokens[i - 2] == "docker" \
                and _is_command_position(i - 2, tokens):
            return True
    return False


def _check_cross_arch_build(command: str) -> bool:
    """Contract: docker build / docker compose build 且无 --platform 时返回 True。
    shlex token 判定子命令位，echo/注释/文档中的 docker build 字面量不触发。"""
    if "--platform" in command:
        return False
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return False
    return _find_docker_build_call(tokens)


def _is_diagnostic_command(command: str) -> bool:
    """Contract: 只判定诊断类命令（日志/健康/网络/DB 探测），编译构建不在此列。
    真机 0826 实锤误拦: grep 的 stderr 几乎无诊断价值（2>/dev/null 只防「文件不存在」噪声），
    grep/ls/cat 类常规检索不拦。"""
    diagnostic_markers = (
        "docker logs", "docker compose logs", "curl ", "psql", "redis-cli",
        "kubectl logs", "lsof ", "ps aux", "journalctl", "health",
    )
    return any(m in command for m in diagnostic_markers)


def _check_raw_logs(command: str):
    """规则4：docker logs 无 --tail 且无 grep/awk/head/tail 管道 → block。"""
    if "docker logs" not in command and "docker compose logs" not in command:
        return None
    if "--tail" in command or "--since" in command:
        return None
    if any(p in command for p in ("grep", "awk", "head", "tail -", "| tail")):
        return None
    return _BLOCK_RAW_LOGS


def _check_sleep_wait(command: str, sleep_limit: int = 10, is_background: bool = False) -> Optional[str]:
    """规则5：纯 sleep 干等。L3 时 sleep_limit 收窄到 _L3_SLEEP_LIMIT(3s)。
    允许: 短暂等待页面渲染(≤limit 且命令含其他实质操作)；
          background=true 的 sleep（合法长任务姿势, 由 process wait/poll 管理）。
    拦: 前台纯 sleep 干等（sleep 后无任何后续动作）；组合式注入提醒放行。

    Contract:
      Postconditions: 返回 None（放行）/"HINT"（组合式提醒放行标记）/_BLOCK_SLEEP_LOOP
    """
    if is_background:
        return None  # background 长任务是正解姿势，永不拦
    import re as _re
    m = _re.search(r"sleep (\d+)", command)
    if not m:
        return None
    secs = int(m.group(1))
    if secs <= sleep_limit and _re.search(r"(curl|js\(|goto|new_tab|fill|click|fetch)", command):
        return None  # 短等待+实质操作，放行
    if secs <= sleep_limit and "&&" in command:
        return None  # 组合命令里的短间隔，放行
    if secs <= sleep_limit:
        return None  # 短 sleep 本身无害（页面渲染等待等场景），放行
    # 超限 sleep：组合式（; 或 && 后仍有实质命令）=轮询退化→提醒放行；纯 sleep→block
    after = _re.split(r"sleep \d+", command, maxsplit=1)
    tail = after[1] if len(after) > 1 else ""
    has_followup = any(tok.strip() for tok in _re.split(r"[;&]+", tail))
    if has_followup:
        return "HINT"  # 组合式轮询退化：调用方注入提醒但不阻断
    return _BLOCK_SLEEP_LOOP


def _rewrite_swallowed_stderr(command: str) -> Optional[str]:
    """规则6：诊断类命令重定向 stderr 到 /dev/null → 改写为 2>&1（不吞错）。

    机械抓手（2026-09-20 根修）：R6 30 天 3000+ 次，block 拦不住 shell 惯性
    （探测可能不存在资源时顺手写 2>/dev/null）。与其 block 逼重写，不如直接
    改写命令——诊断命令里 2>/dev/null 永远错误（报错是定位根因第一证据），
    改写为 2>&1 保留错误流，治本且零 round-trip。

    2026-09-21 修：只改写真实的重定向 token（未被引号包裹）。echo 文案/注释里
    含 2>/dev/null 字样（如 echo "（无 2>/dev/null）"）不是真实重定向——shlex
    会把它合成一个带引号的 token，不单独出现 2>/dev/null；据此区分，避免误伤
    无害命令、也避免把 echo 文案腐坏成 2>&1。
    """
    if not _is_diagnostic_command(command):
        return None
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return None
    # 真实重定向 token 必须作为独立 token 出现（"2>/dev/null"，或 "2>" 与 "/dev/null" 相邻）
    has_real_redirect = (
        "2>/dev/null" in tokens
        or ("2>" in tokens and "/dev/null" in tokens)
    )
    if not has_real_redirect:
        return None
    rewritten = command.replace("2>/dev/null", "2>&1")
    rewritten = rewritten.replace("2> /dev/null", "2>&1")
    return rewritten


def _normalize(command: str) -> str:
    """归一化：压缩空白。Contract: 幂等，不改变语义令牌。"""
    return " ".join(command.split())


# deploy/build 子命令词：出现在服务名参数区，但不是服务名
_DEPLOY_SUBCOMMANDS = {
    "cloud", "cloud-run", "cloud-svc-run", "cloud-status", "local", "run", "build",
    "up", "down", "restart", "logs", "status",
}
# shell 分隔/重定向令牌：服务名参数区在此终止（其后是新命令，与服务名无关）
_SHELL_SEPARATORS = {"&&", "||", ";", "|", "&", ">", ">>", "<", "2>&1", "2>", "1>"}


def _is_invoked_script(tok: str, prev: str) -> bool:
    """Contract: tok 为被 bash/sh/sudo/source/. 调用（或位于命令首）的脚本令牌。"""
    return tok.endswith(("build.sh", "deploy.sh")) and (
        prev in ("bash", "sh", "sudo", "source", ".", "")
    )


def _is_region_separator(tok: str) -> bool:
    """Contract: tok 为 shell 分隔/重定向令牌（服务名参数区终止符）。"""
    return tok in _SHELL_SEPARATORS or tok.startswith(("2>", "1>"))


def _strip_trailing_boundary(tok: str) -> str:
    """Contract: 剥离粘在令牌尾部的命令边界符（;|&>）。

    shlex 无标点模式下 `portal; echo` 的 `;` 粘在前令牌尾，独立分隔符表
    匹配不到——服务名不含边界符，剥尾判定安全。
    """
    return tok.rstrip(";|&>")


def _is_service_candidate(tok: str) -> bool:
    """Contract: 参数区内 tok 为服务名候选（排除选项/子命令/路径/变量/非 ascii）。"""
    if tok.startswith("-") or tok in _DEPLOY_SUBCOMMANDS:
        return False
    return "/" not in tok and not tok.startswith("$") and tok.isascii()


def _extract_service_names(command: str) -> list:
    """定位式提取 build.sh/deploy.sh 调用位之后参数区内的服务名。

    历史缺陷（同根因反复修单点：git/tail/grep 入白名单、&& 入白名单，直到
    ssh/sleep 两次实锤误拦）：旧实现对整条复合命令全令牌做白名单排除式收集，
    管道/&& 另一端的验证命令令牌（sleep/ssh/curl）被当服务名去注册表对账，
    查不到即拦。根治=服务名只可能出现在脚本调用令牌之后的参数区，遇到 shell
    分隔符参数区即关闭；白名单排除机制整体废除。

    Contract:
      Postconditions: 返回各调用参数区内非选项、非子命令、非路径的 ascii
                      令牌列表；无脚本调用令牌时返回 []；多个调用各自成区。
    """
    try:
        tokens = shlex.split(command)
    except ValueError:
        return []
    names = []
    in_args = False
    for i, tok in enumerate(tokens):
        prev = tokens[i - 1] if i > 0 else ""
        head = _strip_trailing_boundary(tok)
        boundary = head != tok
        if _is_invoked_script(head, prev):
            in_args = True
        elif boundary:
            if in_args and head and _is_service_candidate(head):
                names.append(head)  # 'portal;' 的前缀 portal 是服务名，先收再关区
            in_args = False
        elif _is_region_separator(tok):  # '2>&1' 等纯分隔/重定向令牌只关区不收集
            in_args = False
        elif in_args and _is_service_candidate(tok):
            names.append(tok)
    return names


def _is_terminal_with_command(tool_name: str, args: dict) -> bool:
    return tool_name == "terminal" and bool(args.get("command"))


def _is_execute_code_with_code(tool_name: str, args: dict) -> bool:
    return tool_name == "execute_code" and bool(args.get("code"))


_BLOCK_IDENTICAL_CODE = (
    "[NO-GUESSING BLOCK] 这段代码与上一次失败的代码逐字相同——禁止原样重发。\n"
    "先读上次报错全文，定位到出错的那一行，改完代码再发。"
)


def _is_registry_list_call(command: str) -> bool:
    """Contract: 判定命令是否为真正的 build.sh/deploy.sh --list 注册表列举调用。

    与 _needs_name_verification 的区别：后者对 --list/-h/--help 一律 readonly 豁免
    （免核验），本函数恰恰要采集这些 readonly 输出——所以不能复用，必须独立判定。
    """
    if "--list" not in command:
        return False
    try:
        tokens = shlex.split(command)
    except ValueError:
        return False
    if "--list" not in tokens:
        return False
    return any(
        tok.endswith(("build.sh", "deploy.sh"))
        and (i == 0 or tokens[i - 1] in ("bash", "sh", "sudo", "source", "."))
        for i, tok in enumerate(tokens)
    )


def _needs_name_verification(command: str) -> bool:
    """Contract: 只在命令真正调用 build.sh/deploy.sh(可执行令牌)时触发核验。
    0828 实锤误拦修复: 'git add deploy/build.sh'/'bash -n x.sh && ...' 只是
    文本引用文件路径, 子串匹配 'build.sh' 会误伤一切 git/验证类命令。"""
    if any(p in command for p in _READONLY_PASSES):
        return False
    if not any(m in command for m in _NAME_CHECK_MARKERS):
        return False
    try:
        tokens = shlex.split(command)
    except ValueError:
        return False
    # build.sh/deploy.sh 必须作为被调用的脚本令牌出现(而非 git add/编辑对象)
    invoking = any(
        tok.endswith(("build.sh", "deploy.sh"))
        and (i == 0 or tokens[i - 1] in ("bash", "sh", "sudo", "source", "."))
        for i, tok in enumerate(tokens)
    )
    return invoking


def _registry_cache_path():
    """Contract: 返回注册表持久化缓存路径（与 outcomes.db 同目录）。"""
    import os
    from pathlib import Path
    home = os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes"))
    return Path(home) / "no_guessing_registry.txt"


def _load_registry_names():
    """读已验证服务名集合：会话内存态优先，文件缓存兜底（24h TTL）。

    根因修复（2026-08-29 实锤）：post 写入的会话内存态在部分钩子链路下
    pre 读不到（session_id 传递缺陷），导致 --list 成功后仍误拦 R3。
    文件持久化对会话切换/进程重启/session_id 漂移全部免疫。
    Contract: 返回 set[str]；不可用返回空 set（回退拦截行为）。
    """
    state_names = set()
    state = get_session_state("", namespace=_STATE_PREFIX)
    cached = state.get("registry_output", "")
    if cached:
        state_names = _names_from_registry_text(cached)
    if state_names:
        return state_names
    try:
        import time
        path = _registry_cache_path()
        if not path.exists():
            return set()
        age_h = (time.time() - path.stat().st_mtime) / 3600
        if age_h > 24:
            return set()  # 陈旧注册表不可作为放行证据
        return _names_from_registry_text(path.read_text(encoding="utf-8-sig"))
    except OSError:
        return set()


def _names_from_registry_text(text):
    """从 --list 表格输出提取服务名（每行首列，跳过表头）。"""
    names = set()
    for line in (text or "").splitlines():
        toks = line.split()
        if toks and toks[0] not in ("服务", "----", "Service"):
            names.add(toks[0])
    return names


def _on_pre_tool_call(**kwargs):
    tool_name = kwargs.get("tool_name", "")
    args = kwargs.get("args", {})
    if not _is_terminal_with_command(tool_name, args):
        # 代码执行工具只管一条：与上次失败的代码逐字相同不许原样重发
        if _is_execute_code_with_code(tool_name, args):
            code = _normalize(args["code"])
            sid = kwargs.get("session_id", "")
            if code == _state(sid).get("last_failed_code"):
                return _block_with_escalation("R1", code, _BLOCK_IDENTICAL_CODE, sid)
        return {}
    command = _normalize(args["command"])
    state = _state(kwargs.get("session_id", ""))
    sid = kwargs.get("session_id", "")

    # 规则1：与上次失败命令逐字相同
    if command == state.get("last_failed_command"):
        return _block_with_escalation("R1", command, _BLOCK_IDENTICAL, sid)

    # 规则2：同命令累计失败 >= 2 次
    fail_counts = state.setdefault("fail_counts", {})
    if fail_counts.get(command, 0) >= 2:
        return _block_with_escalation("R2", command, _BLOCK_TWICE, sid)

    # 规则3：服务名必须出现在本会话 --list 注册表输出里
    if _needs_name_verification(command):
        names = _extract_service_names(command)
        if not names:
            pass
        else:
            # 会话内存态 + 文件持久化双通道（0829 修复:会话态丢失不再误拦）
            service_names = _load_registry_names()
            for name in names:
                if name not in service_names:
                    return _block_with_escalation(
                        "R3", command,
                        _BLOCK_UNVERIFIED_NAME.format(names=name), sid)

    # 规则4：docker logs 裸奔
    msg = _check_raw_logs(command)
    if msg:
        return _block_with_escalation("R4", command, msg, sid)

    # 规则5：纯 sleep 干等轮询（background 长任务放行; L3 收窄 sleep 上限; 组合式提醒放行）
    msg = _check_sleep_wait(
        command,
        sleep_limit=_L3_SLEEP_LIMIT if _current_level("R5") == "L3" else 10,
        is_background=bool(args.get("background")))
    if msg == "HINT":
        # 组合式轮询退化：记录违规但只注入提醒，不阻断（回退治理 2026-09-26）
        _record_violation("R5", command, "L1", sid, outcome="hint")
        return {"action": "allow", "context": _SLEEP_COMBO_HINT}
    if msg:
        return _block_with_escalation("R5", command, msg, sid)

    # 规则6：诊断命令 2>/dev/null 吞错 → 机械改写 2>&1（不 block，直接修命令）
    rewritten = _rewrite_swallowed_stderr(command)
    if rewritten:
        # 记档保留习惯度量（outcome=rewrite：已自动改写救回，非真拦截）
        _record_violation("R6", command, "L1", sid, outcome="rewrite")
        return {"action": "modify", "args": {"command": rewritten}}

    # 规则7：脚本间接执行封堵——0829 实锤绕过：write_file 写 .sh 藏
    # build.sh 命令,再 bash <file>.sh 规避 R3 关键词扫描。间接执行不得豁免
    # 同等注册表验证。
    msg = _check_script_indirection(command)
    if msg:
        return _block_with_escalation("R7", command, msg, sid)

    # 规则8：跨架构本地构建提醒（HINT 放行不阻断，云端 amd64 交付禁本地构建）
    if _check_cross_arch_build(command):
        _record_violation("R8", command, "L1", sid, outcome="hint")
        return {"action": "allow", "context": _CROSS_ARCH_HINT}

    return {}


def _check_script_indirection(command: str):
    """Contract: bash/sh 执行本地 .sh 脚本且脚本内容含 build.sh/deploy.sh
    调用时,要求脚本内服务名已通过注册表验证;否则拦截。
    读不到脚本文件(OSError/超大>100KB)→放行(不加重误拦)。
    """
    # 不变式（文件头 Contract）：--list 是采集注册表的唯一通道，其本身永不拦
    if _is_registry_list_call(command):
        return None
    import shlex as _shlex
    from pathlib import Path as _Path
    try:
        tokens = _shlex.split(command)
    except ValueError:
        return None
    script_paths = []
    for i, t in enumerate(tokens):
        if t.endswith(".sh") and (i == 0 or tokens[i - 1] in ("bash", "sh", "sudo", "zsh")):
            script_paths.append(t)
    for sp in script_paths:
        try:
            path = _Path(sp)
            if not path.exists() or path.stat().st_size > 100_000:
                continue
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            # 只检查含 build.sh/deploy.sh 调用的行（docker compose 行是
            # 部署动作但不含服务注册语义,其服务名参数也一并提取即可）
            deploy_lines = [
                ln for ln in text.splitlines()
                # 只认真实调用行：注释行是用法文档不是调用（实锤：build.sh 用法
                # 注释 `#   bash deploy/build.sh auth cortex  # 构建多个` 被读成
                # 服务名 auth/cortex，导致 build.sh 自身无法被调用）
                if not ln.lstrip().startswith("#") and _needs_name_verification(ln)
            ]
            if not deploy_lines:
                continue
            names = _load_registry_names()
            needed = set()
            for ln in deploy_lines:
                needed.update(_extract_service_names(ln))
            needed.discard("docker"); needed.discard("compose")
            missing = [n for n in needed if n not in names]
            if missing:
                return (
                    "[NO-GUESSING BLOCK R7] 间接执行脚本 {sp} 内含 build.sh/"
                    "deploy.sh 调用但服务名 {missing} 未经验证——把命令藏进"
                    "脚本文件规避 R3 属绕过行为,禁止。请先跑 --list 并原路执行。"
                ).format(sp=sp, missing=",".join(sorted(missing)[:5]))
        except OSError:
            continue
    return None


def _on_post_tool_call(**kwargs):
    tool_name = kwargs.get("tool_name", "")
    args = kwargs.get("args", {})
    if not isinstance(args, dict):
        return {}
    result = kwargs.get("result", {}) or {}
    if isinstance(result, str):
        parsed = None
        try:
            parsed = json.loads(result)
        except (json.JSONDecodeError, TypeError):
            # 形态2: 合法 JSON 尾随杂讯(实测 Extra data)——raw_decode 取前缀对象
            try:
                parsed, _ = json.JSONDecoder().raw_decode(result.lstrip())
            except (json.JSONDecodeError, ValueError):
                parsed = None
        if isinstance(parsed, dict):
            result = parsed
        else:
            # 形态3: 纯文本 result(实测到达钩子)——原逻辑按空 dict 静默吞掉,
            # 注册表采集失效→R3 全量误拦。纯文本即 output 本身,
            # 成败以 observer 推导的 status 为准(model_tools._tool_result_observer_fields)。
            result = {
                "output": result,
                "exit_code": 0 if kwargs.get("status") == "ok" else 1,
            }
    if not isinstance(result, dict):
        result = {}
    if not _is_terminal_with_command(tool_name, args):
        state = _state(kwargs.get("session_id", ""))
        # 代码执行工具失败同样要登记：下一次模型调用前提醒先处理报错
        if _is_execute_code_with_code(tool_name, args):
            failed = (
                kwargs.get("status") in ("error", "failed")
                or bool(result.get("error"))
                or result.get("exit_code", 0) not in (None, 0)
            )
            if failed:
                state["last_failed_code"] = _normalize(args["code"])
                state["need_fail_reminder"] = True
            else:
                state.pop("last_failed_code", None)
            return {}
        # 失败之后任何一次成功的非终端调用（读报错、改文件……）都说明已针对失败做过处理：
        # 清除「上次失败」标记，让有依据的重跑放行；同命令失败 2 次的上限（规则 2）不受影响。
        if kwargs.get("status") == "ok":
            state.pop("last_failed_command", None)
        return {}
    command = _normalize(args["command"])
    exit_code = result.get("exit_code", 0)
    output = str(result.get("output", ""))
    state = _state(kwargs.get("session_id", ""))

    if _is_registry_list_call(command) and exit_code == 0 and len(output) > 50:
        # 注册表输出采集（保留最新一份）——会话内存态 + 文件持久化双写
        # （0828 修复:内存态在钩子链路下可能丢失,文件是预侧兜底数据源）
        # （0909 修复:命令文本恰含 --list 的 grep/编辑类调用会把无关输出当注册表
        #  写进缓存（实锤:缓存内容=源码 grep 结果），导致 R3/R7 全量误拦。
        #  0914 根修:独立判定函数 _is_registry_list_call——勿复用 _needs_name_verification,
        #  它对 --list 一律 readonly 豁免返回 False,会把真注册表输出也排除掉。）
        state["registry_output"] = output
        state.pop("last_failed_command", None)
        try:
            _registry_cache_path().write_text(output, encoding="utf-8")
        except OSError as e:
            logging.warning("no-guessing: 注册表缓存写盘失败 %s", e)
        return {}

    if exit_code != 0:
        fail_counts = state.setdefault("fail_counts", {})
        fail_counts[command] = fail_counts.get(command, 0) + 1
        state["last_failed_command"] = command
        state["need_fail_reminder"] = True
    else:
        # 成功即清除该命令的失败计数与上次失败标记——任何命令成功都说明已做过处理，
        # 之后重跑先前失败的命令属于有依据的重试，不再按「原样重发」拦截。
        state.setdefault("fail_counts", {}).pop(command, None)
        state.pop("last_failed_command", None)
    return {}


def _on_pre_llm_call(**kwargs):
    state = _state(kwargs.get("session_id", ""))
    if state.pop("need_fail_reminder", None):
        logger.info("no-guessing: 注入失败后纪律提醒")
        return {"context": _REMINDER_AFTER_FAIL}
    return {}


def register(ctx):
    """插件入口。"""
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("post_tool_call", _on_post_tool_call)
    ctx.register_hook("pre_llm_call", _on_pre_llm_call)
    logger.info("no-guessing 插件已注册——瞎猜机械闸门就绪")
