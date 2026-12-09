#!/usr/bin/env python3
"""合并官方上游后的 fork 符号存活检查。

用法:
    python3 scripts/check_fork_symbol_survival.py [--root PATH] [--manifest PATH]

读取清单 (默认 docs/review/fork_symbols_manifest_20261209.json) 中登记的
fork 独有符号 (顶层 def/class/全大写常量), 逐文件核对它们在合并后仓库中仍然存在。
任何缺失即打印明细并以非零码退出——fork 定制在官方新版基础上是否仍"活着"的机器判据。
清单过期 (合并后又产生了新定制) 时用 docs/review 同目录的新快照替换 --manifest 指向。
"""
import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_MANIFEST = Path("docs/review/fork_symbols_manifest_20261209.json")


def file_symbols(text: str) -> set[str]:
    syms = set()
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"(?:async )?def ([A-Za-z_][A-Za-z0-9_]*)", s) or re.match(
            r"class ([A-Za-z_][A-Za-z0-9_]*)", s
        )
        if m:
            syms.add(m.group(1))
        m = re.match(r"([A-Z_][A-Z0-9_]{2,})\s*=[^=]", s)
        if m:
            syms.add(m.group(1))
    return syms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="合并后的仓库根 (默认当前目录)")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8-sig"))
    files: dict[str, list[str]] = manifest["files"]
    root = Path(args.root)

    missing: dict[str, list[str]] = {}
    vanished_files: list[str] = []
    checked = 0
    for rel, syms in files.items():
        path = root / rel
        if not path.exists():
            vanished_files.append(rel)
            continue
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        checked += 1
        lost = sorted(set(syms) - file_symbols(text))
        if lost:
            missing[rel] = lost

    print(f"清单: {args.manifest}  登记文件: {len(files)}  实查: {checked}")
    print(f"文件整体消失: {len(vanished_files)}  符号缺失文件: {len(missing)}  缺失符号总数: {sum(len(v) for v in missing.values())}")
    for rel in vanished_files:
        print(f"  [文件消失] {rel}")
    for rel, lost in missing.items():
        print(f"  [缺符号] {rel}: {', '.join(lost)}")
    if vanished_files or missing:
        print("结论: FAIL — 存在未存活的 fork 定制符号, 合并未完成/定制被覆盖, 须逐条裁决后再验")
        return 1
    print("结论: PASS — 登记的 fork 独有符号全部存活")
    return 0


if __name__ == "__main__":
    sys.exit(main())
