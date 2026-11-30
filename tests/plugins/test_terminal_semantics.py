"""terminal_semantics 唯一事实源回归测试。

期望值来源: POSIX shell 重定向语义独立推导——`>`/`>>` 均写文件、fd 前缀
重定向到 sink 不写、`>&n` 描述符复制不写、`>(cmd)` 进程替换不写、SQL
比较符后的数字字面量不是重定向目标。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from plugins.guards import terminal_semantics as ts


def test_plain_redirect_writes() -> None:
    assert ts.redirect_writes_file("echo hi > out.txt") is True  # 期望: > 文件=写
    assert ts.redirect_writes_file("echo hi >> log.txt") is True  # 期望: append 同为写


def test_no_extension_target_still_writes() -> None:
    """宽口径: `> out` 无扩展名同样是文件写（gate 旧窄口径漏判修正）。"""
    assert ts.redirect_writes_file("echo hi > out") is True  # 期望: 非 sink 目标即写


def test_sink_and_fd_dup_negative() -> None:
    assert ts.redirect_writes_file("cmd 2>/dev/null") is False  # 期望: sink 不写
    assert ts.redirect_writes_file("cmd >/dev/stderr") is False  # 期望: sink 不写
    assert ts.redirect_writes_file("cmd >&2") is False  # 期望: fd 复制不写


def test_procsub_not_write() -> None:
    assert ts.redirect_writes_file("diff >(ls a) >(ls b)") is False  # 期望: 进程替换不写


def test_sql_numeric_literal_not_target() -> None:
    """SQL 比较符 `price > 9.99` 的数字字面量不是重定向目标（D2 下沉）。"""
    assert ts.redirect_writes_file("sqlite3 db 'SELECT 1 FROM t WHERE price > 9.99'") is False  # 期望: 数字字面量排除
    assert ts.redirect_writes_file("psql -c 'SELECT count(*) FROM t WHERE amt > 100.5'") is False  # 期望: 小数同排除


def test_command_is_read_only_composes_segments() -> None:
    """整条命令的只读判定 = 逐管道段判定（段头只读 ∧ 段内无文件写）。

    期望值独立推导：`cat a | grep b` 全段只读 → True；`cat a > f` 有重定向写 → False
    （守卫旧前缀表按开头匹配会把带重定向的 cat 误判成只读）；两词段头（docker logs）
    属只读；tee/psql 不在只读集合。
    """
    assert ts.command_is_read_only("cat a.log | grep -n error") is True  # 期望: 全段只读
    assert ts.command_is_read_only("docker logs app 2>&1 | tail -50") is True  # 期望: 两词只读段头
    assert ts.command_is_read_only("git log -5 --oneline") is True  # 期望: 两词只读段头
    assert ts.command_is_read_only("cat app.log > out.txt") is False  # 期望: 重定向写=非只读
    assert ts.command_is_read_only("echo hi | tee out.txt") is False  # 期望: tee 写文件
    assert ts.command_is_read_only("psql -c 'SELECT 1'") is False  # 期望: 查询不在只读集合,走非相似放行
    assert ts.command_is_read_only("") is False  # 期望: 空命令非只读



def test_quoted_comparison_and_literal_gt_not_redirects() -> None:
    """引号内 shell 元字符是程序文本/字面量，不是重定向。"""
    assert ts.redirect_writes_file(
        "awk 'NR>=560 && NR<=700 && /public .*\\(/' src.java | head -3"
    ) is False  # 期望: awk 比较符在单引号程序内
    assert ts.redirect_writes_file('echo "write x > output.txt"') is False  # 期望: 引号内是字面量
    assert ts.redirect_writes_file('echo "done" > output.txt') is True  # 期望: 引号外真实重定向仍拦截


def test_targets_extraction() -> None:
    assert ts.redirect_file_targets("a > x.txt && b >> y.txt") == ["x.txt", "y.txt"]  # 期望: 按序提取写目标
    assert ts.redirect_file_targets("a 2>/dev/null; b > z.sql") == ["z.sql"]  # 期望: sink 不进目标列


def test_empty_and_bare_gt() -> None:
    assert ts.parse_redirects("") == []  # 期望: 空段零条目
    r = ts.parse_redirects("echo >")
    assert len(r) == 1 and r[0].writes_file is False  # 期望: 行尾裸 > 空目标不构成写且不抛异常


def test_looks_like_path() -> None:
    assert ts.looks_like_path("file.py") is True  # 期望: 扩展名形态
    assert ts.looks_like_path("/abs/x.yaml") is True  # 期望: 绝对路径
    assert ts.looks_like_path("./rel") is True  # 期望: 相对路径
    assert ts.looks_like_path("9.99") is False  # 期望: 数字字面量
    assert ts.looks_like_path("out") is False  # 期望: 裸词非路径形态
    assert ts.looks_like_path("-n") is False  # 期望: 选项非路径
    assert ts.looks_like_path("'quoted.json'") is True  # 期望: 剥引号后判定


def test_sed_write_semantics() -> None:
    """sed 写语义唯一事实源：就地编辑、重定向、写文件标志构成写；只打印到屏幕/管道不算写。"""
    assert ts.sed_writes_file("sed -i 's/a/b/' src.py") is True
    assert ts.sed_writes_file("sed 's/a/b/' src.py") is False
    assert ts.sed_writes_file("sed -n '10,20p' src.py") is False
    assert ts.sed_writes_file("sed -n '/pattern/p' src.py") is False


def test_sed_semantics_never_raises_on_malformed() -> None:
    for command in ("'", "sed -n '10,20p", "sed -i", "sed s/a/b/"):
        ts.sed_writes_file(command)  # 期望: 残缺命令不抛异常


def test_read_command_name_owner() -> None:
    assert ts.is_read_command("cat") is True
    assert ts.is_read_command("rg") is True
    assert ts.is_read_command("/usr/bin/stat") is True
    assert ts.is_read_command("rm") is False
    assert ts.is_read_command("mv") is False
    assert ts.is_read_command("python") is False


def test_never_raises_on_malformed() -> None:
    for seg in ("'", 'echo "unclosed > x', "a > ", ">" * 10, "a>&", "a >("):
        ts.parse_redirects(seg)  # 期望: 残缺形态不抛异常
        ts.redirect_writes_file(seg)
