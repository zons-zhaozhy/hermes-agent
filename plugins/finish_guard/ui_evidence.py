"""finish_guard L4 — UI 交付用户旅程证据判定。

含界面/文案源文件的交付, 收口前必须存在走查证据文件
<仓库根>/.hermes/ui_walkthrough.json 且证据时间戳晚于全部 UI 改动文件——
技术证据(pytest/vue-tsc/curl/构建成功)不构成 UI 交付的完成证据,
「陌生用户能否无帮助走通」由本判定降级为硬闸。

证据文件结构:
  {"walkthroughs": [
      {"url": "http://…", "checked_at": 1730000000,
       "assertions": [{"claim": "顶栏显示 身份 · admin", "result": "pass"}]}
  ]}
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("hermes.plugins.finish_guard.ui_evidence")

_TIME_TOLERANCE_S = 5  # 文件系统 mtime 精度容差
_FUTURE_TOLERANCE_S = 120  # checked_at 上界容差——未来时间戳=永真伪证, 必拒
_SCREENSHOT_WINDOW_S = 120  # 截图文件 mtime 与 checked_at 的允许偏差
_UI_SUFFIXES = (".vue", ".tsx", ".jsx", ".html", ".css", ".scss")
# 前端 .ts（router/i18n/store 等）同属用户可感知界面源——skb /compare 断链
# 根因即 router/index.ts 路由修改, 不识别则路由类改动整体漏拦。
# 范围限定前端目录特征, 避免把任意工具脚本 .ts 算进 UI 源。
_FRONTEND_TS_SEGMENTS = ("/src/", "/frontend/")
_NON_SOURCE_SEGMENTS = ("/dist/", "/node_modules/", "/build/", "/.hermes/cache/", "/__tests__/")
# 测试文件(*.spec.ts / *.test.ts)无运行时界面语义; 计入会把 min_checked_at
# 抬到测试文件 mtime, 既有走查证据整体误判过期——与 .d.ts 排除同理。
_TEST_SUFFIXES = (".spec.ts", ".spec.tsx", ".test.ts", ".test.tsx", ".spec.js", ".test.js")
_EVIDENCE_NAME = "ui_walkthrough.json"


def _is_ui_source(path: str) -> bool:
    """Contract: Preconditions: path 为 str;
    Postconditions: 源码形态的界面/样式/前端路由文件返回 True,
    构建产物与依赖目录内返回 False。
    """
    if any(seg in path for seg in _NON_SOURCE_SEGMENTS):
        return False
    # 测试文件无运行时界面语义, 与 .d.ts 同理豁免
    if path.endswith(_TEST_SUFFIXES):
        return False
    # 声明文件(.d.ts, 构建插件再生的 auto_imports/components 类型缓存)无运行时界面
    # 语义; 计入会把 min_checked_at 抬到最近一次构建时刻, 既有走查证据整体判过期
    if path.endswith(".d.ts"):
        return False
    if path.endswith(_UI_SUFFIXES):
        return True
    return path.endswith(".ts") and any(seg in path for seg in _FRONTEND_TS_SEGMENTS)


def _repo_root(path: str) -> Path | None:
    """Contract: Preconditions: path 为 str;
    Postconditions: 祖先链上含 .git 的目录返回其 Path, 无则 None。
    """
    p = Path(path)
    for cand in [p, *p.parents]:
        if (cand / ".git").exists():
            return cand
    return None


def _validate_assertions(idx: int, w: dict) -> str | None:
    """Contract: Preconditions: w 为单条 walkthrough 字典, idx 为其序号;
    Postconditions: assertions 非空且每条含 claim 返回 None, 否则返回缺陷说明;
    可达性走查断言（claim 含「可达」锚）至少 1 条, 缺则返回缺陷说明。
    """
    assertions = w.get("assertions")
    if not isinstance(assertions, list) or not assertions:
        return f"walkthroughs[{idx}] 缺 assertions（至少 1 条, 每条 {{claim, result}}）"
    for j, a in enumerate(assertions):
        if not isinstance(a, dict) or not a.get("claim"):
            return f"walkthroughs[{idx}].assertions[{j}] 缺 claim"
    if not any("可达" in str(a.get("claim")) for a in assertions if isinstance(a, dict)):
        return (f"walkthroughs[{idx}] 缺全站可达性断言——至少 1 条 claim 含「可达」"
                "（枚举页面全部链接/导航目标逐一实访, 断言非 404/非静默回退）")
    reach = [a for a in assertions if isinstance(a, dict) and "可达" in str(a.get("claim"))]
    bare = [str(a.get("claim"))[:40] for a in reach if not str(a.get("evidence") or "").strip()]
    if bare:
        return (f"walkthroughs[{idx}] 可达性断言缺 evidence: {bare}——"
                "claim 措辞不算证据, 同条须给可核对的实访记录(URL 清单/HTTP 状态/实际渲染结果)")
    return None


def _hard_assertion_defect(idx: int, w: dict, root: Path) -> str | None:
    """opt-in 硬断言检测（2026-10-28 新增：走查断言质量执法）.

    Contract:
        Preconditions: w 为单条 walkthrough 字典; root 为仓库根（证据文件位于
            root/.hermes/ui_walkthrough.json，声明文件与其同目录）.
        Postconditions: 声明文件 root/.hermes/ui_hard_assertions.json 形如
            {"<role>": ["关键词", ...]}——该 role 的条目须至少 1 条 claim 命中
            任一关键词, 否则返回缺陷说明;
            声明文件不存在 / 解析失败 / role 未声明 → 返回 None（不执法, 向后兼容）.
    设计动机: 断言质量此前靠各项目 goal 文本手抄约束, 一次没抄标准即塌
    （aml_agents UX goal v2.1 实证: 软断言「渲染正常/N 行」走查照样算数）;
    声明文件把硬断言要求沉到框架层, 声明即执法, 未声明项目零影响.
    """
    cfg_file = root / ".hermes" / "ui_hard_assertions.json"
    if not cfg_file.exists():
        return None
    try:
        cfg = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        logger.warning("ui_hard_assertions.json 解析失败, 本次不执法: %s", exc)
        return None
    if not isinstance(cfg, dict):
        return None
    role = str(w.get("role", ""))
    # 关键词 = "all" 通配键（约束所有角色，如体验三件套通用硬断言）与 role 专属键合并，
    # 任一命中即算——合并只增宽可命中词不增严，无 "all" 键时与旧语义全同（向后兼容）。
    keywords: list = []
    for key in ("all", role):
        val = cfg.get(key)
        if isinstance(val, list) and val:
            keywords.extend(str(kw) for kw in val if str(kw) not in keywords)
    if not keywords:
        return None
    assertions = w.get("assertions") or []
    claims = [str(a.get("claim", "")) for a in assertions if isinstance(a, dict)]
    if not any(any(str(kw) in c for kw in keywords) for c in claims):
        return (f"walkthroughs[{idx}](role={role}) 走查断言全软——本项目已在 "
                f"ui_hard_assertions.json 声明硬断言关键词 {keywords}, 至少 1 条 claim "
                f"须命中（软断言「渲染正常/N 行/样式表加载」只证页面活着, 不证任务完成）")
    hit = [a for a in assertions
           if isinstance(a, dict) and any(str(kw) in str(a.get("claim", "")) for kw in keywords)]
    bare = [str(a.get("claim"))[:40] for a in hit if not str(a.get("evidence") or "").strip()]
    if bare:
        return (f"walkthroughs[{idx}](role={role}) 硬断言命中关键词但缺 evidence: {bare}——"
                f"关键词命中只证明措辞, 同条须给可核对的实测证据(命令/选择器/实测值), "
                f"声明关键词 {keywords}")
    return None


def _design_criteria_defect(idx: int, w: dict, root: Path) -> str | None:
    """opt-in 设计判据锚（参考图 + 数值判据）.

    Contract:
        Preconditions: w 为单条 walkthrough 字典; root 为仓库根.
        Postconditions: 声明文件 root/.hermes/ui_design_criteria.json 形如
            {"reference_images": {"required": true},
             "metrics": {"<metric>": {"min": 13, "max": 1.9}}}——
            required 时 w.reference_images 须为非空存在的绝对路径列表;
            每个声明 metric 须至少 1 条断言带 {"metric": <name>,
            "measured": <数值>} 且 measured 落在声明边界内、evidence 非空;
            声明文件不存在 / 解析失败 / 空声明 → None（不执法, 向后兼容）.
    设计动机: 三防伪锚只证「走查真的发生过」, 不证「对照了什么、好到什么程度」
    ——参考图锚堵「凭空生成无对照」, 数值判据锚堵「好看/正常」类不可核对断言;
    与 ui_hard_assertions.json 分开声明, 避免关键词语义与数值边界语义混 schema.
    """
    cfg_file = root / ".hermes" / "ui_design_criteria.json"
    if not cfg_file.exists():
        return None
    try:
        cfg = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        logger.warning("ui_design_criteria.json 解析失败, 本次不执法: %s", exc)
        return None
    if not isinstance(cfg, dict):
        return None
    ref_cfg = cfg.get("reference_images")
    if isinstance(ref_cfg, dict) and ref_cfg.get("required"):
        refs = w.get("reference_images")
        if not isinstance(refs, list) or not refs:
            return (f"walkthroughs[{idx}] 缺 reference_images（本项目已声明参考图必填——"
                    "至少 1 张设计参考图绝对路径, 交付界面须对照参考而非凭空生成）")
        for r in refs:
            p = Path(str(r))
            if not p.is_absolute():
                return f"walkthroughs[{idx}].reference_images 须绝对路径: {r}"
            if not p.exists():
                return f"参考图不存在: {r}"
    metrics = cfg.get("metrics")
    if isinstance(metrics, dict) and metrics:
        assertions = [a for a in (w.get("assertions") or []) if isinstance(a, dict)]
        for name, bounds in metrics.items():
            if not isinstance(bounds, dict):
                continue
            hit = [a for a in assertions if str(a.get("metric")) == name
                   and isinstance(a.get("measured"), (int, float))
                   and not isinstance(a.get("measured"), bool)]
            if not hit:
                return (f"walkthroughs[{idx}] 缺数值判据 {name}——本项目已在 "
                        f"ui_design_criteria.json 声明, 至少 1 条断言须带 "
                        f"{{\"metric\": \"{name}\", \"measured\": <实测值>}}（"
                        "「好看/正常」类断言不可核对, 数值才可对账）")
            for a in hit:
                val = a["measured"]
                lo, hi = bounds.get("min"), bounds.get("max")
                if (lo is not None and val < lo) or (hi is not None and val > hi):
                    return (f"walkthroughs[{idx}] 数值判据 {name}={val} 越界"
                            f"（声明边界 min={lo} max={hi}）——实测值不达标即缺陷, "
                            "禁以措辞修饰")
                if not str(a.get("evidence") or "").strip():
                    return (f"walkthroughs[{idx}] 数值判据 {name} 命中但缺 evidence——"
                            "measured 须附取得方式(取值命令/选择器/计算式)可复核")
    return None


def _validate_time_bounds(idx: int, w: Any,
                         min_checked_at: float) -> tuple[float | None, str | None]:
    """Contract: Preconditions: w 为单条 walkthrough, min_checked_at 为 epoch 秒;
    Postconditions: checked_at 合法(数值且在 [min_checked_at-tol, now+tol])返回
    (checked_at, None), 否则返回 (None, 缺陷说明)。
    """
    checked_at = w.get("checked_at")
    if not isinstance(checked_at, (int, float)):
        return None, f"walkthroughs[{idx}] 缺 checked_at 时间戳"
    if checked_at < min_checked_at - _TIME_TOLERANCE_S:
        return None, (f"walkthroughs[{idx}] 的 checked_at({checked_at}) 早于 UI 改动文件"
                      f" mtime({min_checked_at:.0f})——证据须在最后一次界面改动之后取得")
    if checked_at > time.time() + _FUTURE_TOLERANCE_S:
        return None, (f"walkthroughs[{idx}] 的 checked_at({checked_at}) 是未来时间"
                      f"(now={time.time():.0f})——自报时间戳只查结构不防伪, 上界必拒")
    return checked_at, None


def _validate_walkthrough(idx: int, w: Any, min_checked_at: float,
                          root: Path | None = None,
                          asset_refs: list | None = None,
                          other_app_refs_for: Callable[[set[str]], list] | None = None) -> str | None:
    """Contract: Preconditions: w 为 walkthroughs[idx], min_checked_at 为 epoch 秒,
        root 为仓库根(可空——空则跳过 dom_assets 锚), asset_refs 为各应用
        (产物引用集, stale) 列表(可空——空则跳过 dom 锚), other_app_refs_for 为
        「按走查声明的脚本名集合查仓库内其他应用产物」的查找函数(可空);
    Postconditions: 结构/时间上下界/截图锚/dom 锚全过返回 None, 否则返回缺陷说明。
    """
    if not isinstance(w, dict) or not w.get("url"):
        return f"walkthroughs[{idx}] 缺 url"
    checked_at, defect = _validate_time_bounds(idx, w, min_checked_at)
    if defect:
        return defect
    assert isinstance(checked_at, (int, float))  # defect 为空时 checked_at 恒为数值
    shot_defect = _validate_screenshots(idx, w, checked_at)
    if shot_defect:
        return shot_defect
    if root is not None:
        hard_defect = _hard_assertion_defect(idx, w, root)
        if hard_defect:
            return hard_defect
        design_defect = _design_criteria_defect(idx, w, root)
        if design_defect:
            return design_defect
        dom_defect = _validate_dom_assets(idx, w, asset_refs or [], other_app_refs_for)
        if dom_defect:
            return dom_defect
    return _validate_assertions(idx, w)


def _validate_role_coverage(data: dict, walkthroughs: list,
                            ledger: list | None = None) -> str | None:
    """Contract: Preconditions: data 为证据顶层 dict, walkthroughs 为已过结构校验的列表,
    ledger 为账本内全部走查记录（缺省等于 walkthroughs）;
    Postconditions: 顶层 "roles" 声明项目全部用户角色时, 每个声明角色被
    至少一条 walkthrough 的 role 覆盖则返回 None, 否则返回缺陷说明;
    未声明 roles 的单角色项目返回 None（不误拦）。
    多应用共用一本账时（记录带 "app"）, 只属于其他应用的角色不牵连本次改动;
    本次涉及应用历史上走过的角色、以及从未走过任何记录的角色（无法归属应用）仍必查。
    """
    declared = data.get("roles")
    if not isinstance(declared, list) or not declared:
        return None
    covered = {str(w.get("role") or "") for w in walkthroughs if isinstance(w, dict)}
    changed_apps = {str(w.get("app") or "") for w in walkthroughs
                    if isinstance(w, dict) and w.get("app")}
    required: list = []
    for role in declared:
        name = str(role)
        if name in covered:
            continue
        apps_of_role = {str(w.get("app") or "") for w in (ledger or walkthroughs)
                        if isinstance(w, dict) and str(w.get("role") or "") == name and w.get("app")}
        # 角色有归属记录且全部属于其他应用 -> 不属于本次改动的应用, 不要求重走
        if apps_of_role and not (apps_of_role & changed_apps):
            continue
        required.append(role)
    if required:
        return (f"多角色走查未覆盖: 声明 roles={declared} 但缺角色 {required}"
                "——每个角色须以该身份各走一遍并各留至少 1 条 walkthrough(role=…)")
    return None


def _validate_screenshots(idx: int, w: dict, checked_at: float) -> str | None:
    """Contract: Preconditions: w 为单条 walkthrough, checked_at 为其时间戳;
    Postconditions: screenshots 非空且每个为存在的绝对路径文件、mtime 与
    checked_at 偏差在窗口内返回 None, 否则返回缺陷说明。
    """
    shots = w.get("screenshots")
    if not isinstance(shots, list) or not shots:
        return (f"walkthroughs[{idx}] 缺 screenshots（至少 1 张走查截图绝对路径, "
                "dpr≥3——截图与走查同时刻产生）")
    for s in shots:
        p = Path(str(s))
        if not p.is_absolute():
            return f"walkthroughs[{idx}].screenshots 须绝对路径: {s}"
        if not p.exists():
            return f"截图不存在: {s}"
        if abs(p.stat().st_mtime - checked_at) > _SCREENSHOT_WINDOW_S:
            return (f"截图 {s} 的 mtime 与 checked_at 偏差超 {_SCREENSHOT_WINDOW_S}s"
                    "——截图须与走查同时刻产生, 禁挪用旧图")
    return None


def _script_refs(index_html_text: str) -> set[str]:
    """Contract: Preconditions: index_html_text 为构建产物 index.html 的文本;
    Postconditions: 返回其中 script 引用的 JS 文件名集合(仅文件名, 不含路径)。
    """
    refs = set()
    for seg in index_html_text.split('src="')[1:]:
        name = seg.split('"', 1)[0]
        if name.endswith((".js", ".mjs")):
            refs.add(name.rsplit("/", 1)[-1])
    return refs


def _other_app_asset_refs(root: Path, declared_set: set[str]) -> list[tuple[set[str], bool]]:
    """Contract: Preconditions: root 为仓库根, declared_set 为一条走查声明的脚本文件名集合;
    Postconditions: 返回仓库内引用了这些脚本的其他应用构建产物
    (引用集, 产物是否早于该应用界面源码) 列表, 无命中返回空列表。
    只探测仓库根及其下两层的 dist*/build 产物, 不遍历依赖目录。
    """
    candidates = [*root.glob("dist*/index.html"), *root.glob("*/*/dist*/index.html"),
                  *root.glob("*/*/dist*/*/index.html"), *root.glob("build/index.html"),
                  *root.glob("*/*/build/index.html"), *root.glob("*/*/build/*/index.html")]
    refs_list: list = []
    for idx_html in candidates:
        try:
            refs = _script_refs(idx_html.read_text(encoding="utf-8-sig", errors="ignore"))
            bundle_mtime = idx_html.stat().st_mtime
        except OSError as exc:
            logger.warning("ui_journey: 构建产物 %s 读取失败: %s", idx_html, exc)
            continue
        if not refs & declared_set:
            continue
        app_dir = idx_html.parent.parent
        src_times = [p.stat().st_mtime
                     for src in (app_dir / "src", app_dir / "frontend" / "src") if src.is_dir()
                     for p in src.rglob("*") if p.is_file() and _is_ui_source(str(p))]
        stale = bool(src_times) and bundle_mtime < max(src_times) - _TIME_TOLERANCE_S
        refs_list.append((refs, stale))
    return refs_list


def _load_asset_refs(ui_file: Path) -> tuple[set[str], float] | None:
    """Contract: Preconditions: ui_file 为 UI 源文件路径(其祖先链含仓库根);
    Postconditions: 由近及远在每级祖先探测 dist*/build 下的 index.html,
    首个含 JS 引用者返回 (引用文件名集合, 其 mtime); 未探测到返回 None(降级)。
    monorepo 应用产物形如 apps/<app>/dist/lab-ui/index.html, 由祖先链遍历覆盖。
    """
    for base in [ui_file.parent, *ui_file.parents]:
        candidates = [
            base / "dist" / "index.html",
            base / "build" / "index.html",
            *base.glob("dist*/index.html"),
            *base.glob("dist*/*/index.html"),
        ]
        for idx_html in candidates:
            if not idx_html.exists():
                continue
            try:
                text = idx_html.read_text(encoding="utf-8-sig", errors="ignore")
            except OSError as exc:
                logger.warning("ui_journey: 构建产物 %s 读取失败: %s", idx_html, exc)
                continue
            refs = _script_refs(text)
            if refs:
                return refs, idx_html.stat().st_mtime
        if (base / ".git").exists():
            break  # 仓库根层已探测, 不越仓库边界
    logger.info("ui_journey: 未探测到构建产物 index.html, dom_assets 锚降级")
    return None


def _dom_declared_set(idx: int, w: dict) -> tuple[set[str], str | None]:
    """Contract: Preconditions: w 为单条 walkthrough;
    Postconditions: dom_assets 为非空 list 返回 (文件名集合, None),
    否则返回 (空集, 缺陷说明)。
    """
    declared = w.get("dom_assets")
    if not isinstance(declared, list) or not declared:
        return set(), (f"walkthroughs[{idx}] 缺 dom_assets（走查时页面实际加载的 JS 文件名"
                       "列表, 浏览器执行 [...document.scripts].map(s=>s.src.split('/').pop()) 取值）")
    return {str(d) for d in declared}, None


def _dom_hit_status(asset_refs: list[tuple[set[str], bool]],
                    declared_set: set[str]) -> str:
    """Contract: Preconditions: asset_refs 为 (产物引用集, stale) 列表非空,
    declared_set 非空;
    Postconditions: 存在非 stale 产物交集返回 'fresh', 仅 stale 产物交集返回
    'stale', 无交集返回 'none'。
    """
    hit_stale = False
    for refs, stale in asset_refs:
        if refs & declared_set:
            if not stale:
                return "fresh"
            hit_stale = True
    return "stale" if hit_stale else "none"


def _validate_dom_assets(idx: int, w: dict,
                         asset_refs: list[tuple[set[str], bool]],
                         other_app_refs_for: Callable[[set[str]], list] | None = None) -> str | None:
    """Contract: Preconditions: asset_refs 为各 UI 源文件探测到的
        (产物引用文件名集合, 产物是否早于源码即 stale) 列表, 可为空,
        other_app_refs_for 为按脚本名集合查其他应用产物的查找函数, 可为空;
    Postconditions: 存在至少一个非 stale 产物与 dom_assets 有交集返回 None,
        否则返回缺陷说明; asset_refs 为空(无构建产物)返回 None(降级)。
    多应用语义: monorepo 一回合可改多个应用的 UI, 各应用产物独立探测——
        记录 dom_assets 命中任一应用的产物即认可(页面只属于一个应用),
        但命中的应用产物 stale 则挂(改码必须重建该应用)。单文件时行为
        与「仅 ui_files[0] 产物」的历史版本一致。
    跨回合语义: 本回合只改应用 b 时, 证据里应用 a 的走查不与 b 的产物对账,
        改为核对 a 自己的当前产物(产物须不早于 a 的源码); 时间锚仍按本回合
        改动时间逐条执法。
    """
    if not asset_refs:
        return None
    if not w.get("dom_assets") and str(w.get("url") or "").startswith("file://"):
        # 本地静态文件页面(单文件文档、无构建步骤)不加载构建产物, dom 锚不适用;
        # 时间锚与截图锚仍由调用方逐条执法。填了脚本列表则照常对账。
        return None
    if all(stale for _, stale in asset_refs):
        return ("构建产物 index.html mtime 早于 UI 源文件"
                "——改码后未重建, 页面跑的是旧产物")
    declared_set, defect = _dom_declared_set(idx, w)
    if defect:
        return defect
    status = _dom_hit_status(asset_refs, declared_set)
    if status == "fresh":
        return None
    if status == "none" and other_app_refs_for is not None:
        status = _dom_hit_status(other_app_refs_for(declared_set), declared_set)
        if status == "fresh":
            return None
        if status == "stale":
            return (f"walkthroughs[{idx}].dom_assets 命中的其他应用构建产物 mtime 早于该应用 UI 源文件"
                    "——改码后未重建, 页面跑的是旧产物")
    if status == "stale":
        return (f"walkthroughs[{idx}].dom_assets 命中的构建产物 mtime 早于该应用 UI 源文件"
                "——改码后未重建, 页面跑的是旧产物")
    sample = sorted(set().union(*(r for r, _ in asset_refs)))[:5]
    return (f"walkthroughs[{idx}].dom_assets 与当前构建产物引用零交集"
            f"（产物引用 {sample}）——须从真实加载页面读取, "
            "证明走查发生在当前构建版本上")


def _strip_source_comments(text: str) -> str:
    """剥掉界面源码里的注释（`<!-- -->` 块、`/* */` 块、整行 `//`），返回剩余代码。

    Contract:
      Preconditions: text 为单文件源码文本
      Postconditions: 返回去掉三类注释、去首尾空白、去空行后的文本；
                      行尾 `//` 不剥离（保守：算作改动——字符串里的 `//` 无法不解析地辨别）；
                      未闭合的块注释剥到文件尾。
    """
    out: list[str] = []
    in_block = ""
    for raw in text.split("\n"):
        line = raw.strip()
        if in_block:
            end = line.find(in_block)
            if end < 0:
                continue
            line = line[end + len(in_block):].strip()
            in_block = ""
        if not line:
            continue
        if line.startswith("<!--"):
            if "-->" not in line[4:]:
                in_block = "-->"
                continue
            line = line.split("-->", 1)[1].strip()
        elif line.startswith("/*"):
            if "*/" not in line[2:]:
                in_block = "*/"
                continue
            line = line.split("*/", 1)[1].strip()
        elif line.startswith("//"):
            continue
        if line:
            out.append(line)
    return "\n".join(out)


def _git_text(args: list[str], cwd: Path) -> str | None:
    """Contract: Preconditions: args 为 git 子命令参数, cwd 为仓库根;
    Postconditions: 命令成功返回标准输出文本, 失败或 git 不可用返回 None。"""
    import subprocess
    try:
        proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, timeout=20, check=False,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("ui_journey: git 不可用或超时, 回落到文件修改时间: %s", exc)
        return None
    if proc.returncode != 0:
        logger.warning("ui_journey: git %s 返回 %d, 回落到文件修改时间", args[0], proc.returncode)
        return None
    try:
        return proc.stdout.decode("utf-8")
    except UnicodeDecodeError as exc:
        logger.warning("ui_journey: git 输出非 UTF-8, 回落到文件修改时间: %s", exc)
        return None


def _last_content_change_time(path: Path, root: Path) -> float:
    """界面文件「非注释内容最后一次变化」的时间。

    Contract:
      Preconditions: path 存在; root 为其仓库根
      Postconditions: 工作区与 HEAD 的非注释内容不同 → 返回文件 mtime（未提交的真实改动）；
                      相同 → 沿该文件提交历史回溯，返回最近一次使非注释内容变化的提交时间
                      与文件落盘时间中较早的一个
                      （只改注释的提交被跳过；提交不能让既有走查证据过期；
                        内容定稿后先走查、后提交，同样不能让证据过期）；
                      未纳入版本管理 / git 不可用 / 历史取不到 → 返回文件 mtime（与改前行为一致）。
                      取较早者的依据：落盘时间只会被检出、恢复暂存等操作推后，不会被推早，
                      所以它不会早于当前内容真正定稿的时刻。
    """
    mtime = path.stat().st_mtime
    try:
        rel = path.relative_to(root).as_posix()
    except ValueError as exc:
        logger.warning("ui_journey: %s 不在仓库根 %s 之下, 回落到文件修改时间: %s", path, root, exc)
        return mtime
    head = _git_text(["show", f"HEAD:{rel}"], root)
    if head is None:
        return mtime
    try:
        current = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        logger.warning("ui_journey: %s 读取失败, 回落到文件修改时间: %s", path, exc)
        return mtime
    if _strip_source_comments(current) != _strip_source_comments(head):
        return mtime
    log = _git_text(["log", "-n", "30", "--format=%H %ct", "--", rel], root)
    if not log:
        return mtime
    entries: list[tuple[str, int]] = []
    for row in log.splitlines():
        parts = row.split()
        if len(parts) == 2 and parts[1].isdigit():
            entries.append((parts[0], int(parts[1])))
    if not entries:
        return mtime
    versions = [head]
    for commit, _ in entries[1:]:
        versions.append(_git_text(["show", f"{commit}:{rel}"], root))
    for idx, (_, committed_at) in enumerate(entries):
        this = versions[idx]
        older = versions[idx + 1] if idx + 1 < len(versions) else None
        if this is None or older is None or _strip_source_comments(this) != _strip_source_comments(older):
            return min(float(committed_at), mtime)
    return min(float(entries[-1][1]), mtime)


def _build_asset_refs(ui_files: list[str],
                      src_times: dict[str, float] | None = None) -> list:
    """Contract: Preconditions: ui_files 为本回合 UI 源文件路径列表, src_times 为
    {路径: 非注释内容最后变化时间}（缺省用文件 mtime）;
    Postconditions: 返回各文件探测到的 (产物引用集, 产物是否早于该源文件
    即 stale) 列表; 无产物的文件跳过(降级——与无构建产物语义一致)。
    """
    refs_list: list = []
    for f in ui_files:
        try:
            src_mtime = (src_times or {}).get(f) or Path(f).stat().st_mtime
        except OSError as exc:
            logger.warning("ui_journey: %s 已不可读, 跳过产物探测: %s", f, exc)
            continue  # 登记后文件被删除（建前先删等合法序列）——跳过, 与无产物降级同语义
        refs = _load_asset_refs(Path(f))
        if refs is None:
            continue
        asset_names, bundle_mtime = refs
        stale = bundle_mtime < src_mtime - _TIME_TOLERANCE_S
        refs_list.append((asset_names, stale))
    return refs_list


def _validate_evidence(data: Any, min_checked_at: float,
                       root: Path | None = None,
                       asset_refs: list | None = None) -> str | None:
    """Contract: Preconditions: data 为 json.loads 产物;
    Postconditions: 存在至少一条结构校验全过的 walkthrough 且角色覆盖达标返回 None
    (账本累积语义: 历史段早于本次改动 mtime 属正常, 不得因旧段缺陷否定新证据),
    否则返回首条缺陷说明。
    """
    if not isinstance(data, dict):
        return "证据文件顶层不是 JSON 对象"
    walkthroughs = data.get("walkthroughs")
    if not isinstance(walkthroughs, list) or not walkthroughs:
        return "缺 walkthroughs 数组（至少 1 条走查记录）"
    first_defect = None
    valid: list = []
    other_refs_cache: dict[frozenset[str], list] = {}

    def other_app_refs_for(declared: set[str]) -> list:
        """Contract: Preconditions: declared 为一条走查声明的脚本文件名集合;
        Postconditions: 返回引用了这些脚本的其他应用产物 (引用集, stale) 列表,
        同一集合只探测一次; 无仓库根返回空列表。
        """
        assert isinstance(declared, set), "declared 须为脚本文件名集合"
        key = frozenset(declared)
        if key not in other_refs_cache:
            other_refs_cache[key] = _other_app_asset_refs(root, declared) if root is not None else []
        return other_refs_cache[key]

    for idx, w in enumerate(walkthroughs):
        defect = _validate_walkthrough(idx, w, min_checked_at, root, asset_refs, other_app_refs_for)
        if defect:
            first_defect = first_defect or defect
        else:
            valid.append(w)
    if not valid:
        return first_defect or "全部 walkthrough 校验失败"
    return _validate_role_coverage(data, valid, walkthroughs)


def _check_evidence(ui_files: list[str]) -> str | None:
    """Contract: Preconditions: ui_files 为非空 UI 源文件路径列表;
    Postconditions: 证据存在且合法返回 None, 否则返回「缺失」或缺陷说明。
    """
    root = _repo_root(ui_files[0])
    if root is None:
        return None  # 无仓库根上下文: 不拦, 交由其他门禁
    evidence = root / ".hermes" / _EVIDENCE_NAME
    if not evidence.exists():
        return "缺失"
    src_times = {f: _last_content_change_time(Path(f), root)
                 for f in ui_files if Path(f).exists()}
    min_checked_at = max(src_times.values(), default=0)
    try:
        data = json.loads(evidence.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("ui_journey 证据文件读取失败: %s", e)
        return f"证据文件不可读/非 JSON: {e}"
    return _validate_evidence(data, min_checked_at, root,
                              _build_asset_refs(ui_files, src_times))


def nudge_message(ui_files: list[str], defect: str) -> str:
    """Contract: Preconditions: ui_files 非空, defect 为缺陷说明;
    Postconditions: 返回含证据格式与断言要求的强制续跑提示文本。
    """
    return (
        f"[finish_guard/L4-ui] 本回合改动了 {len(ui_files)} 个界面/文案/前端路由源文件"
        f"（如 {ui_files[0]}），但没有有效的用户走查证据（{defect}）。"
        "技术证据（pytest/vue-tsc/curl/构建成功）不构成 UI 交付的完成证据——"
        "应用面向最终用户, 验收单位=陌生用户完整旅程。请完成两类走查后把证据写入仓库根"
        f" .hermes/{_EVIDENCE_NAME} 再收口:\n"
        "1) 全站可达性: 枚举页面全部链接/导航/正文/页脚目标, 逐一实访, 断言非 404 且"
        "非静默回退——断链必须当轮暴露;\n"
        "2) 陌生用户旅程: 以冷缓存/清 sessionStorage 状态进入界面, 以目标用户身份真实点击"
        "走一遍（逐导航真点→全页滚动→多语言/多角色各走一遍→手机宽度复走）。\n"
        '证据格式: {"roles": ["public", "staff"], "walkthroughs": '
        '[{"url": "<实际访问地址>", "role": "<角色>", "checked_at": '
        f'{int(time.time())}, "screenshots": ["<走查截图绝对路径(dpr≥3)>"], '
        '"dom_assets": ["<页面实际加载的 JS 文件名, 取 '
        "[...document.scripts].map(s=>s.src.split('/').pop())>\"], "
        '"assertions": [{"claim": "<界面某处显示什么/全部导航可达>", '
        '"result": "pass"}]}]}\n'
        "防伪三锚(缺一即拦): checked_at 须在 [最后改动 mtime, now+120s] 区间(未来时间"
        "=伪证); screenshots 截图须存在且 mtime 与 checked_at 偏差≤120s(禁挪旧图); "
        "dom_assets 须与当前构建产物引用有交集且产物 mtime 晚于源码(改码必须重建+从"
        "真实页面取值)。\n"
        "断言须覆盖: 首屏第一眼能看懂这是什么、不知道内部术语的用户能否找到下一步动作、"
        "须身份的操作有友好获取指引、本次改动点在真实页面上生效、全站链接可达。"
        "多角色项目（公开访客/登录用户/管理端等）须在顶层 roles 声明并逐角色覆盖。"
        "证据须在最后一次界面改动之后取得（checked_at 晚于改动文件 mtime）。"
    )


def check(changed_paths: list[str], attempt: int, max_nudges: int) -> dict:
    """Contract: Preconditions: changed_paths 为本回合改动路径, attempt 为续跑轮次;
    Postconditions: UI 源文件存在、证据缺失/不合法且 attempt 未达上限时返回
    {"action":"continue","message":...}; 其余情形返回 {} 放行。
    """
    if attempt >= max_nudges:
        return {}
    ui_files = [p for p in changed_paths if _is_ui_source(p)]
    if not ui_files:
        return {}
    defect = _check_evidence(ui_files)
    if defect is None:
        return {}
    logger.warning(
        "finish_guard L4-ui: UI 改动(%d 文件)无有效走查证据(%s), attempt=%d, 强制续跑",
        len(ui_files), defect, attempt,
    )
    return {"action": "continue", "message": nudge_message(ui_files, defect)}
