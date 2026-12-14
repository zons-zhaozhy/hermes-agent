"""ui_evidence 行为契约测试——UI 源识别/可达性断言/多角色覆盖/时间戳门。

Regression for skb 2026-10-26: 用户指令「全站所有功能可达性多角色走查纳入
每次改动的验收」——/compare 断链(router/index.ts 修改)与单角色放行是两类
漏拦, 本测试锁死两类判定。
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from plugins.finish_guard import ui_evidence as ue


def test_vue_is_ui_source() -> None:
    assert ue._is_ui_source("apps/x/frontend/src/views/Home.vue") is True  # 期望: 界面源识别


def test_dist_not_ui_source() -> None:
    assert ue._is_ui_source("apps/x/dist/skb-ui/assets/index.js") is False  # 期望: 构建产物豁免


def test_frontend_ts_is_ui_source() -> None:
    assert ue._is_ui_source("apps/x/frontend/src/router/index.ts") is True  # 期望: 前端路由源识别


def test_plain_ts_not_ui_source() -> None:
    assert ue._is_ui_source("tools/ci/check_something.ts") is False  # 期望: 非前端 ts 豁免


def test_missing_reachability_assertion_rejected() -> None:
    w = {"url": "http://x/", "checked_at": 9e18, "assertions": [{"claim": "首屏正常", "result": "pass"}]}
    assert "可达" in str(ue._validate_assertions(0, w))  # 期望: 缺可达性断言被拦


def test_reachability_assertion_accepted() -> None:
    w = {"url": "http://x/", "checked_at": 9e18,
         "assertions": [{"claim": "全部导航目标可达非404", "result": "pass",
                         "evidence": "CDP 实访 6 个导航目标, 全部 HTTP 200 且 DOM 落地"}]}
    assert ue._validate_assertions(0, w) is None  # 期望: 含可达锚且带实测证据放行


def test_role_coverage_missing_role_rejected() -> None:
    data = {"roles": ["public", "staff"],
            "walkthroughs": [{"url": "http://x/", "role": "public", "checked_at": 9e18,
                              "assertions": [{"claim": "导航可达", "result": "pass"}]}]}
    assert "staff" in str(ue._validate_role_coverage(data, data["walkthroughs"]))  # 期望: 缺角色被拦


def test_role_coverage_full_pass() -> None:
    data = {"roles": ["public", "staff"],
            "walkthroughs": [
                {"url": "http://x/", "role": "public", "checked_at": 9e18,
                 "assertions": [{"claim": "导航可达", "result": "pass"}]},
                {"url": "http://x/admin/", "role": "staff", "checked_at": 9e18,
                 "assertions": [{"claim": "后台可达", "result": "pass"}]},
            ]}
    assert ue._validate_role_coverage(data, data["walkthroughs"]) is None  # 期望: 全角色覆盖放行


def test_no_roles_declared_passes() -> None:
    data = {"walkthroughs": [{"url": "http://x/", "checked_at": 9e18,
                              "assertions": [{"claim": "导航可达", "result": "pass"}]}]}
    assert ue._validate_role_coverage(data, data["walkthroughs"]) is None  # 期望: 单角色项目不误拦


def _w(app: str, role: str) -> dict:
    return {"app": app, "url": "http://x/", "role": role, "checked_at": 9e18,
            "assertions": [{"claim": "导航可达", "result": "pass"}]}


def test_role_coverage_other_app_roles_not_demanded() -> None:
    # 多应用共用一本账: 改 A 应用界面时, 只属于 B 应用的角色不牵连
    data = {"roles": ["public", "staff", "analyst", "approver"],
            "walkthroughs": [_w("other_app", "analyst"), _w("other_app", "approver"),
                             _w("app_a", "public"), _w("app_a", "staff")]}
    valid = data["walkthroughs"][2:]
    assert ue._validate_role_coverage(data, valid, data["walkthroughs"]) is None  # 期望: 他应用角色不拦


def test_role_coverage_same_app_missing_role_still_rejected() -> None:
    # 本应用历史上走过的角色, 本次没重走 -> 照拦
    data = {"roles": ["public", "staff"], "walkthroughs": [_w("app_a", "staff"), _w("app_a", "public")]}
    assert "staff" in str(ue._validate_role_coverage(data, [_w("app_a", "public")], data["walkthroughs"]))  # 期望: 本应用缺角色被拦


def test_role_coverage_never_walked_role_stays_required() -> None:
    # 声明了却从未走过任何记录的角色无法归属应用 -> 保持必查
    data = {"roles": ["public", "auditor"], "walkthroughs": [_w("app_a", "public")]}
    assert "auditor" in str(ue._validate_role_coverage(data, data["walkthroughs"], data["walkthroughs"]))  # 期望: 未走过角色被拦


def _make_repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    return tmp_path


def test_check_full_evidence_passes(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    ui = root / "src" / "App.vue"
    ui.parent.mkdir()
    ui.write_text("<template/>", encoding="utf-8")
    shot = tmp_path / "walk.png"
    shot.write_bytes(b"\x89PNG")  # 与 checked_at 同时刻的新截图(截图锚)
    ev = root / ".hermes" / "ui_walkthrough.json"
    ev.parent.mkdir()
    ev.write_text(json.dumps({
        "roles": ["public"],
        "walkthroughs": [{"url": "http://x/", "role": "public",
                          "checked_at": int(time.time()),
                          "screenshots": [str(shot)],
                          "assertions": [{"claim": "全部导航可达", "result": "pass",
                                          "evidence": "CDP 实访导航栏 6 项, 逐项落地渲染"}]}],
    }), encoding="utf-8")
    assert ue._check_evidence([str(ui)]) is None  # 期望: 合法证据放行（tmp 仓无 dist, dom 锚降级）


def test_check_stale_evidence_blocked(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    ui = root / "src" / "App.vue"
    ui.parent.mkdir()
    ui.write_text("<template/>", encoding="utf-8")
    ev = root / ".hermes" / "ui_walkthrough.json"
    ev.parent.mkdir()
    ev.write_text(json.dumps({
        "walkthroughs": [{"url": "http://x/", "checked_at": 1,
                          "assertions": [{"claim": "全部导航可达", "result": "pass"}]}],
    }), encoding="utf-8")
    assert ue._check_evidence([str(ui)]) is not None  # 期望: 早于改动 mtime 的证据被拦


def test_check_attempt_cap_releases(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    ui = root / "src" / "App.vue"
    ui.parent.mkdir()
    ui.write_text("<template/>", encoding="utf-8")
    verdict = ue.check([str(ui)], attempt=3, max_nudges=3)
    assert verdict == {}  # 期望: attempt 达上限放行防死锁


# ── opt-in 硬断言检测（2026-10-28 新增: 断言质量执法, 声明即执法/未声明零影响） ──

def test_hard_assertion_soft_claims_rejected(tmp_path: Path) -> None:
    d = tmp_path / ".hermes"
    d.mkdir()
    (d / "ui_hard_assertions.json").write_text(
        json.dumps({"staff": ["键盘", "一屏", "理解"]}), encoding="utf-8")
    w = {"role": "staff", "assertions": [{"claim": "渲染正常 13 行", "result": "pass"}]}
    out = ue._hard_assertion_defect(0, w, tmp_path)
    assert out is not None and "全软" in out  # 期望: 声明 role 软断言被拦


def test_hard_assertion_hard_claim_accepted(tmp_path: Path) -> None:
    d = tmp_path / ".hermes"
    d.mkdir()
    (d / "ui_hard_assertions.json").write_text(
        json.dumps({"staff": ["键盘", "一屏", "理解"]}), encoding="utf-8")
    w = {"role": "staff", "assertions": [
        {"claim": "全程键盘零鼠标完成一次任务查看", "result": "pass",
         "evidence": "CDP Input.dispatchKeyEvent 依次 Tab/Enter 走完 5 步, 全程未用鼠标"}]}
    assert ue._hard_assertion_defect(0, w, tmp_path) is None  # 期望: 硬断言命中关键词且带实测证据放行


def test_hard_assertion_no_config_pass_through(tmp_path: Path) -> None:
    (tmp_path / ".hermes").mkdir()
    w = {"role": "staff", "assertions": [{"claim": "渲染正常", "result": "pass"}]}
    assert ue._hard_assertion_defect(0, w, tmp_path) is None  # 期望: 无声明文件不执法


def test_hard_assertion_undeclared_role_pass_through(tmp_path: Path) -> None:
    d = tmp_path / ".hermes"
    d.mkdir()
    (d / "ui_hard_assertions.json").write_text(
        json.dumps({"staff": ["键盘"]}), encoding="utf-8")
    w = {"role": "public", "assertions": [{"claim": "渲染正常", "result": "pass"}]}
    assert ue._hard_assertion_defect(0, w, tmp_path) is None  # 期望: 未声明 role 不执法


def test_dom_anchor_skipped_for_local_file_page() -> None:
    """Contract: 本地静态文件页面(file://)不加载构建产物, dom 锚不适用; 时间锚与截图锚仍由调用方执法。"""
    refs = [({"index-abc.js"}, False)]
    local = {"url": "file:///repo/docs/one-pager.html", "dom_assets": []}
    assert ue._validate_dom_assets(0, local, refs) is None  # 期望: 不因脚本列表为空判缺陷
    missing_url = {"url": "http://127.0.0.1:8130/experiments", "dom_assets": []}
    assert ue._validate_dom_assets(0, missing_url, refs) is not None  # 期望: 应用页面仍须带脚本列表
    local_with_assets = {"url": "file:///repo/dist/index.html", "dom_assets": ["index-zzz.js"]}
    assert ue._validate_dom_assets(0, local_with_assets, refs) is not None  # 期望: 填了脚本列表就照常对账


def _make_two_app_repo(root: Path, a_src_time: float, a_bundle_time: float) -> tuple[Path, Path]:
    """Contract: 建两个前端应用 a/b, 各有源码与 dist/index.html; a 的源码与产物时间由调用方给定。"""
    base = time.time() - 100
    for app, bundle in (("a", "index-A.js"), ("b", "index-B.js")):
        src = root / "apps" / app / "frontend" / "src" / "App.vue"
        src.parent.mkdir(parents=True)
        src.write_text("<template/>", encoding="utf-8")
        dist = root / "apps" / app / "dist" / "index.html"
        dist.parent.mkdir(parents=True)
        dist.write_text(f'<script type="module" src="/assets/{bundle}"></script>', encoding="utf-8")
        t = a_src_time if app == "a" else base + 20
        os.utime(src, (t, t))
        t = a_bundle_time if app == "a" else base + 30
        os.utime(dist, (t, t))
    return root / "apps" / "b" / "frontend" / "src" / "App.vue", root


def _evidence_for_app_a(root: Path) -> Path:
    now = time.time()
    shot = root / "walk_a.png"
    shot.write_bytes(b"\x89PNG")
    os.utime(shot, (now, now))
    ev = root / ".hermes" / "ui_walkthrough.json"
    ev.parent.mkdir(exist_ok=True)
    ev.write_text(json.dumps({
        "roles": ["public"],
        "walkthroughs": [{"url": "http://x/a", "role": "public", "checked_at": int(now),
                          "screenshots": [str(shot)], "dom_assets": ["index-A.js"],
                          "assertions": [{"claim": "全部导航可达", "result": "pass",
                                          "evidence": "CDP 实访导航栏 6 项"}]}],
    }), encoding="utf-8")
    return ev


def test_other_app_walkthrough_accepted_when_its_bundle_is_current(tmp_path: Path) -> None:
    """Contract: 多应用仓库只改了应用 b 时, 应用 a 的走查(加载 a 的当前产物)仍是有效证据。"""
    root = _make_repo(tmp_path)
    base = time.time() - 100
    b_ui, _ = _make_two_app_repo(root, base + 10, base + 50)
    _evidence_for_app_a(root)
    assert ue._check_evidence([str(b_ui)]) is None  # 期望: a 的产物新于 a 的源码, 走查有效


def test_other_app_walkthrough_blocked_when_its_bundle_is_stale(tmp_path: Path) -> None:
    """Contract: 应用 a 的产物早于 a 自己的源码时, a 的走查不算「发生在当前构建上」。"""
    root = _make_repo(tmp_path)
    base = time.time() - 100
    b_ui, _ = _make_two_app_repo(root, base + 60, base + 40)
    _evidence_for_app_a(root)
    defect = ue._check_evidence([str(b_ui)])
    assert defect is not None and "早于" in defect  # 期望: 旧产物不得蒙混过其他应用的角色
