"""terminal_semantics —— terminal 命令写文件语义的唯一事实源（C3 收敛）。

背景（2026-11-03 反方审查定性的架构债）: 全库曾散布六套 terminal 写意图
解析器（gate._terminal_writes_file 字符扫描 / source_write._extract_
redirect_target / casebook._redirect_targets token 级 / patch-first sed
检测 / block_escalation._redirects_write / diff_debt 工具参数账本）,各持
一份启发式=各有一份误报面,同一命令六处判定可互不相同:
  - gate 曾要求目标含 "." 才判写（`echo hi > out` 漏判为只读）;
  - source_write 曾跳过 ">>" append 形态;
  - casebook 曾把 "2>/dev/null" 当写目标（E2 根修）。

本模块收敛「重定向流」与「目标路径形态」两个原子,语义基底取六套中最全
的 block_escalation._next_redirect_sink（append/fd_dup/进程替换/sink 四
形态全覆盖）,消费方一律 import 本模块,禁止再持私有重定向解析。

Contract:
  Preconditions: 输入为 str（可为任意残缺 shell 片段,含未闭合引号——
    字符扫描天然容错,不用 shlex）。
  Postconditions: 全部函数纯函数、零正则、永不抛异常。
"""

from __future__ import annotations

import os
import shlex
import tempfile
from dataclasses import dataclass

# 与 shell 语义对应的 sink 目标: 重定向到它们不构成文件写。
HARMLESS_SINKS = frozenset({"/dev/null", "/dev/stderr", "/dev/stdout"})

# 系统暂存目录前缀——OS 约定的临时区（日志采集/跑批输出落点）。本模块只
# 提供判定原子，不改变任何既有写语义；消费方按自身策略决定是否豁免
# （read_think_gate 豁免远端跑批日志，source_write/approval 不豁免）。
SCRATCH_PATH_PREFIXES: tuple[str, ...] = (
    "/tmp/", "/private/tmp/", "/var/tmp/", "/dev/shm/",  # no-tmp: ok — 只识别 shell scratch 前缀，不创建或访问路径。
)


def path_is_scratch(path: str) -> bool:
    """Whether *path* lies in a throwaway location with nothing to investigate.

    Throwaway = the shell scratch prefixes (``SCRATCH_PATH_PREFIXES``), the OS temp
    directory, or this profile's ``<home>/cache/scratch``. This is the single definition;
    a guard adds its own policy on top (e.g. generated directories) but never restates it.

    Contract:
      Preconditions: path 为字符串（可为空）。
      Postconditions: 按解析后的绝对路径比对；空路径或无法解析返回 False。
    """
    if not path or not str(path).strip():
        return False
    try:
        candidate = os.path.realpath(os.path.abspath(os.path.expanduser(str(path))))
        from hermes_constants import get_hermes_home

        # Hermes 运行目录是持久状态（配置/状态库/技能），不是用完即弃；其中只有
        # cache/scratch 例外。先排除，再比对临时根，避免 OS 临时目录把整个 home 卷进去。
        home = os.path.realpath(str(get_hermes_home()))
        if candidate.startswith(home + "/") and not candidate.startswith(home + "/cache/scratch/"):
            return False
        roots = [os.path.realpath(prefix.rstrip("/") + "/") for prefix in SCRATCH_PATH_PREFIXES]
        roots.append(os.path.realpath(tempfile.gettempdir()).rstrip("/") + "/")
        roots.append(os.path.realpath(str(get_hermes_home()) + "/cache/scratch").rstrip("/") + "/")
    except (OSError, ValueError, RuntimeError):
        return False
    return any(candidate == root.rstrip("/") or candidate.startswith(root) for root in roots)


# 段首命令名判定为只读的基础集合。具体命令仍需先经过重定向/专用语义
# （例如 sed 写形态）排除；这不是“任意参数都安全”的完整命令分析器。
READ_COMMANDS: frozenset[str] = frozenset({
    "ls", "stat", "file", "find", "grep", "rg", "ag", "cat", "head", "tail",
    "wc", "echo", "printf", "date", "pwd", "whoami", "uname", "ps", "pgrep",
    "lsof", "df", "du", "which", "type", "printenv", "id", "groups",
    "hostname", "sw_vers", "sysctl", "uptime", "jq", "awk", "sed", "cut",
    "sort", "uniq", "tr", "column", "diff", "cmp", "comm", "md5", "md5sum",
    "shasum", "sha1sum", "sha256sum", "base64", "xxd", "strings", "nm",
    "otool", "exiftool", "sleep", "true", "false", "test", "[", "cd",
    "export", "set", "unset", "alias", "unalias", "wait", "mdfind", "mdls",
    "pbpaste", "tree", "history", "vm_stat", "iostat", "netstat",
})

# 目标 token 扫描的字符上限（防超长串把整段命令吞成"目标"）。
_MAX_TARGET_CHARS = 4096


@dataclass(frozen=True)
class Redirect:
    """一次重定向流的解析结果。

    Contract:
      Postconditions: append=">>" 形态; fd_dup=">&n" 描述符复制（非文件写）;
        is_procsub=">(cmd)" 进程替换（非文件写）; target=目标 token 原样
        （可为空串——行尾裸 ">"）。writes_file 属性给出「是否构成文件写」
        的综合判定（sink 排除+数字字面量排除下沉到 looks_like_path）。
    """

    append: bool
    fd_dup: bool
    is_procsub: bool
    target: str

    @property
    def writes_file(self) -> bool:
        """是否构成文件写: 非 fd 复制、非进程替换、非 sink、目标非空
        且非数字字面量。append 同样是文件写。"""
        if self.fd_dup or self.is_procsub:
            return False
        tok = self.target.strip("\"'")
        return bool(tok) and tok not in HARMLESS_SINKS and not _is_numeric(tok)


def _is_numeric(tok: str) -> bool:
    """纯数字字面量（含小数）——SQL 比较符 `WHERE price > 9.99` 的 9.99
    不是重定向目标（2026-11-03 D2 根修,从 gate 下沉到唯一事实源）。"""
    return tok.replace(".", "", 1).isdigit()


def is_read_command(command_name: str) -> bool:
    """命令名（允许绝对/相对可执行路径）是否属于基础只读命令集。"""
    name = command_name.strip("\"'").rsplit("/", 1)[-1]
    return name in READ_COMMANDS


def _words(seg: str) -> list[str]:
    """把 shell/Python 片段容错拆成语义词。

    shlex 是首选；残缺引号时退回空白拆分。再剥掉 Python 容器与 shell
    连接符，使 ``["sed", "-i"]`` 这类嵌入形态也能进入同一判据。
    """
    try:
        raw_words = shlex.split(seg, posix=True)
    except ValueError:
        raw_words = seg.split()
    separators = " \t\r\n()[]{}\"'`,;|&<>"
    table = str.maketrans({char: " " for char in separators})
    return [word for raw in raw_words for word in raw.translate(table).split()]


def _is_sed_substitution(word: str) -> bool:
    """是否为 ``s<delim>...<delim>...<delim>`` 替换脚本。"""
    if len(word) < 4 or not word.startswith("s"):
        return False
    delimiter = word[1]
    if delimiter.isalnum():
        return False
    return word.count(delimiter) >= 3


def _shell_segments(text: str) -> list[str]:
    """按未被引号包裹的管道/顺序/换行连接符切出各条简单命令。

    Contract:
      Postconditions: 引号内（含 ``$(...)`` 之外的普通引号）的连接符是数据不切;
        返回非空片段列表; 不抛异常。
    """
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    index = 0
    n = len(text)
    while index < n:
        char = text[index]
        if quote is not None:
            buf.append(char)
            if char == quote:
                quote = None
            index += 1
            continue
        if char in ("'", '"'):
            quote = char
            buf.append(char)
        elif char == "&" and text[index + 1: index + 2] == "&":
            parts.append("".join(buf))
            buf = []
            index += 2
            continue
        elif char in ("|", ";", "\n"):
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(char)
        index += 1
    parts.append("".join(buf))
    return [part for part in parts if part.strip()]


def _shlex_args(text: str) -> list[str]:
    try:
        return shlex.split(text, posix=True)
    except ValueError:
        return text.split()


def _strip_redirects(segment: str) -> str:
    """Drop redirection clauses (``2>/dev/null``, ``> out.txt``) so their tokens are not operands.

    Contract:
      Preconditions: segment 为单条 shell 命令文本
      Postconditions: 返回去掉全部未引用重定向子句后的文本，引号内的 ``>`` 原样保留；
        不抛异常
    """
    redirect_at = set(_unquoted_gt_positions(segment))
    kept: list[str] = []
    index = 0
    n = len(segment)
    while index < n:
        if index in redirect_at:
            while kept and kept[-1].isdigit():
                kept.pop()  # attached fd number ("2>") is part of the redirection
            index += 2 if segment[index + 1: index + 2] == ">" else 1
            while index < n and segment[index] == " ":
                index += 1
            while index < n and segment[index] not in " ;|&\t":
                index += 1
            kept.append(" ")
            continue
        kept.append(segment[index])
        index += 1
    return "".join(kept)


_SED_WRAPPERS = frozenset({"sudo", "env", "command", "nohup", "time", "nice"})


def _leading_sed_arguments(segment: str) -> list[str] | None:
    """Arguments of a sed that is the (possibly wrapped) command of *segment*.

    ``None`` when sed occurs only inside a quoted string or program text. Quoted
    scripts stay whole here, so ``sed -E 's#a#b#; s#c#d#'`` keeps both commands
    as one script instead of the second looking like a file operand.

    Contract:
      Preconditions: segment 为单条 shell 命令文本
      Postconditions: 命令位（可隔 sudo/env/变量赋值）是 sed 时返回其真实参数表
        （重定向已剥离），否则返回 None；残缺引号退回空白切分，不抛异常
    """
    args = _shlex_args(_strip_redirects(segment))
    for position, arg in enumerate(args):
        if arg == "sed":
            return args[position + 1:]
        is_assignment = "=" in arg and arg.split("=", 1)[0].isidentifier()
        if arg not in _SED_WRAPPERS and not is_assignment:
            return None
    return None


def _embedded_sed_writes(arguments: list[str]) -> bool:
    """sed inside a quoted string or program text: a write only with ``-i`` plus a path-like operand.

    Flattened text such as ``flags.append("sed -i")`` or ``| sed 's/:.*//' | sort``
    names sed without any file being edited.

    Contract:
      Preconditions: arguments 为 sed 词之后的全部词（已拆平）
      Postconditions: 返回 bool；True 当且仅当先遇 -i 形态选项、其后出现路径形态操作数
    """
    in_place = False
    for arg in arguments:
        if in_place and not arg.startswith("-") and looks_like_path(arg):
            return True
        if arg == "-i" or arg.startswith("-i"):
            in_place = True
    return False


def _sed_script_writes_file(argument: str) -> bool:
    """Whether a sed script/operand argument carries sed's own file-write ``w`` command or flag.

    ``w copy.txt`` (command) and ``s/a/b/w copy.txt`` (substitution flag) write a file even
    without ``-i`` or a redirect.

    Contract:
      Preconditions: argument 为 sed 的一个参数
      Postconditions: 脚本含 ``w <文件>``（前一个字符不是字母）时返回 True；选项本身返回 False
    """
    if argument.startswith("-") and not argument.startswith(("--expression=", "-e", "--file=")):
        return False
    body = argument.split("=", 1)[1] if argument.startswith(("--expression=", "--file=")) else argument.removeprefix("-e")
    for index in range(len(body) - 1):
        is_write_command = body[index] == "w" and body[index + 1] in " \t"
        if is_write_command and (index == 0 or not body[index - 1].isalpha()):
            return True
    return False


def sed_writes_file(command: str) -> bool:
    """sed 是否构成 patch-first 语义上的文件写。

    写文件只有三种形态：就地编辑（``-i``/``--in-place``）、输出重定向到文件、
    脚本自带 ``w <文件>``。带文件操作数的替换（``sed 's/a/b/' f.py``）只打印到
    屏幕/管道，不写任何文件。``sed -n ...p`` 是只读查看。
    本函数只做文本分类，不执行 shell，残缺输入返回保守/只读结论。
    """
    for segment in _shell_segments(command):
        arguments = _leading_sed_arguments(segment)
        if arguments is None:
            words = _words(segment)
            for index, word in enumerate(words):
                if word == "sed" and _embedded_sed_writes(words[index + 1:]):
                    return True
            continue
        if any(arg == "-i" or arg.startswith(("-i", "--in-place")) for arg in arguments):
            return True
        if redirect_writes_file(segment):
            return True
        if any(_sed_script_writes_file(arg) for arg in arguments):
            return True
    return False


def looks_like_path(tok: str) -> bool:
    """token 是否具备文件路径形态（消费方按需选用的窄口径判定）。

    Contract:
      Postconditions: 剥引号后含 "/" 前缀（绝对/相对路径）、"." 开头、
        含 "." 扩展名、或常见源码/配置后缀 → True; 纯数字/裸词/空 → False。
    """
    t = tok.strip("\"'")
    if not t or t.startswith("-"):
        return False
    if _is_numeric(t):
        return False
    if t.startswith(("/", "./", "../", "~")):
        return True
    return "." in t


def parse_redirects(seg: str) -> list[Redirect]:
    """解析一段 shell 文本里全部重定向流（引号感知字符扫描,容错残缺引号）。

    Contract:
      Preconditions: seg 为 str。
      Postconditions: 按出现顺序返回; ">" 字符逐个考察, ">>" 合并为一条;
        fd 前缀（"2>"）与 "&>" 不产生额外条目（fd_dup 语义并入该条）;
        永不抛异常。
    """
    out: list[Redirect] = []
    positions = _unquoted_gt_positions(seg)
    position_index = 0
    n = len(seg)
    while True:
        if position_index >= len(positions):
            return out
        gt = positions[position_index]
        position_index += 1
        append = seg[gt + 1: gt + 2] == ">"
        nxt = gt + (2 if append else 1)
        is_procsub = seg[gt + 1: gt + 2] == "("
        j = nxt
        while j < n and seg[j] == " ":
            j += 1
        sink_end = j
        if j < n and seg[j] in ("\"", "'"):
            # 引号目标：引号内允许空格，捕获到闭引号（残缺引号落回普通截断），
            # 剥引号返回——消费方的路径归类按裸路径判定。
            quote = seg[j]
            k = j + 1
            closed = False
            while k < n and k - j < _MAX_TARGET_CHARS:
                if seg[k] == "\\" and quote == "\"":
                    k += 2
                    continue
                if seg[k] == quote:
                    sink_end = k + 1
                    closed = True
                    break
                k += 1
            if not closed:
                sink_end = min(n, j + _MAX_TARGET_CHARS)
        else:
            while sink_end < n and seg[sink_end] not in " ;|&\t" and sink_end - j < _MAX_TARGET_CHARS:
                sink_end += 1
        fd_dup = (gt > 0 and seg[gt - 1] == "&") or seg[nxt: nxt + 1] == "&"
        target = seg[j:sink_end]
        if len(target) >= 2 and target[0] == target[-1] and target[0] in ("\"", "'"):
            target = target[1:-1]
        out.append(Redirect(append, fd_dup, is_procsub, target))
        while position_index < len(positions) and positions[position_index] < sink_end:
            position_index += 1


def _unquoted_gt_positions(seg: str) -> tuple[int, ...]:
    """Return ``>`` character positions that shell interpretation sees as syntax.

    Quoted program text (including awk comparisons) and quoted literals are data,
    not redirection. An unclosed quote makes the remainder data, preserving the
    malformed-input contract without raising.
    """
    positions: list[int] = []
    quote: str | None = None
    escaped = False
    for index, char in enumerate(seg):
        if escaped:
            escaped = False
            continue
        if char == "\\" and quote != "'":
            escaped = True
            continue
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char in ("'", '"'):
            quote = char
        elif char == ">":
            positions.append(index)
    return tuple(positions)


def redirect_writes_file(seg: str) -> bool:
    """段内是否存在构成文件写的重定向（宽口径: 非 sink 目标即写,
    `> out` 无扩展名同样是写——gate 旧窄口径的漏判修正）。"""
    return any(r.writes_file for r in parse_redirects(seg))


def redirect_file_targets(seg: str) -> list[str]:
    """提取段内构成文件写的重定向目标列表（消费方做归属判定用）。"""
    return [r.target for r in parse_redirects(seg) if r.writes_file]


# 两词段头的只读子命令：段头第一个词不是只读命令,但「词1 词2」组合只读。
READ_ONLY_TWO_WORD_HEADS: frozenset[str] = frozenset({
    "docker logs", "docker ps", "docker top",
    "kubectl logs", "kubectl get", "kubectl describe", "kubectl top",
    "git log", "git show", "git diff", "git status", "git blame",
})


def command_is_read_only(command: str) -> bool:
    """Whether every segment of *command* only reads — no file writes, no mutations.

    判定 = 逐管道段：段头命令（单词 ∈ READ_COMMANDS，或两词 ∈ READ_ONLY_TWO_WORD_HEADS）
    且段内无重定向写（redirect_writes_file）与无 sed 写形态（sed_writes_file）。
    判定不了的一律非只读（fail closed）。消费方（错误纪律守卫）在此之上叠加自己的
    策略（如 SSH 包裹的远端只读命令）。

    Contract:
      Preconditions: command 为终端命令文本（可为空）。
      Postconditions: 空命令或任一段不满足只读 → False；无副作用。
    """
    segments = _shell_segments(command)
    if not segments:
        return False
    for seg in segments:
        if redirect_writes_file(seg) or sed_writes_file(seg):
            return False
        words = _words(_strip_redirects(seg))
        if not words:
            continue
        head = words[0]
        if is_read_command(head):
            continue
        if len(words) > 1 and f"{head} {words[1]}" in READ_ONLY_TWO_WORD_HEADS:
            continue
        return False
    return True
