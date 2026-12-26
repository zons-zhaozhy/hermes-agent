"""terminology-guard 回归测试。

覆盖四条行为契约（期望值独立推导，非实现反推）：
1. 确定性别名检测：CJK 子串/ASCII 整词两形态，大小写不敏感；标识符不被拆词误伤
2. 注入预算与三态：空全空→None；术语行预算封顶；漂移行必放
3. 跨轮闭环：命中→pending→下轮注入纠正行并消费标记（一次即消）
4. fail-open：judge 挂 → 插件不 raise、不注入垃圾；禁用开关空转

Contract:
  Preconditions: judge 全部 monkeypatch（零真实 LLM 调用）；独立会话 state
  Postconditions: 全部断言通过 = 四契约成立
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PLUGIN_DIR = _REPO_ROOT / "plugins" / "terminology-guard"


def _load_plugin() -> Any:
    """按 PluginManager 命名约定加载插件 __init__.py。"""
    if "hermes_plugins" not in sys.modules:
        ns = types.ModuleType("hermes_plugins")
        ns.__path__ = []
        sys.modules["hermes_plugins"] = ns
    spec = importlib.util.spec_from_file_location(
        "hermes_plugins.terminology_guard",
        _PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(_PLUGIN_DIR)],
    )
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "hermes_plugins.terminology_guard"
    mod.__path__ = [str(_PLUGIN_DIR)]
    sys.modules["hermes_plugins.terminology_guard"] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeCtx:
    """收集 register_hook 注册的钩子，供测试直接驱动。"""

    def __init__(self) -> None:
        self.hooks: dict[str, Any] = {}
        self.prompt_sections: dict[str, Any] = {}

    def register_hook(self, name: str, fn: Any) -> None:
        self.hooks[name] = fn

    def register_system_prompt_section(self, section_id: str, fn: Any) -> None:
        self.prompt_sections[section_id] = fn


def _mk(mod: Any, judge_result: Any, sid: str = "s1") -> tuple[Any, str]:
    """加载插件并挂好钩子；judge 结果注入。"""
    ctx = _FakeCtx()
    mod.register(ctx)

    def fake_multi(task: str, system: str, text: str, keys: Any, **kw: Any) -> Any:
        return {k: judge_result for k in keys}

    mod.llm_judge_multi = fake_multi
    return ctx, sid


# ── 1. 确定性别名检测 ──────────────────────────────────────────────────────

def test_cjk_alias_substring() -> None:
    mod = _load_plugin()
    entries = [{"canonical": "DBChat", "aliases": ["dbchat 问数", "问数模块"]}]
    # 期望: CJK 别名走子串命中，返回 (别名, 规范名) 对
    got = mod.detect_alias_drift("我们用问数模块查表", entries)
    assert got == [("问数模块", "DBChat")]  # 期望: 表内别名「问数模块」子串命中
    got2 = mod.detect_alias_drift("正常句子", entries)
    assert got2 == []  # 期望: 无别名出现 → 零命中


def test_mixed_and_pure_ascii_alias() -> None:
    mod = _load_plugin()
    entries = [{"canonical": "OntoX", "aliases": ["ontoX 平台"]}]
    got = mod.detect_alias_drift("ontoX 平台已部署", entries)
    assert got == [("ontoX 平台", "OntoX")]  # 期望: 混合别名（含 CJK）走子串
    entries2 = [{"canonical": "PostgreSQL", "aliases": ["postgres"]}]
    got2 = mod.detect_alias_drift("连 Postgres 库", entries2)
    assert got2 == [("postgres", "PostgreSQL")]  # 期望: 纯 ASCII 别名整词命中，大小写不敏感


def test_identifier_not_split() -> None:
    mod = _load_plugin()
    entries = [{"canonical": "OntoX", "aliases": ["ontox"]}]
    got = mod.detect_alias_drift("import ontox_protocols.schemas", entries)
    assert got == []  # 期望: ontox_protocols 是整 token，"ontox" 整词比对不命中（_ 与 . 不拆词）


# ── 2. 注入预算与三态 ──────────────────────────────────────────────────────

def test_build_injection_empty() -> None:
    mod = _load_plugin()
    got = mod.build_injection([], [], False)
    assert got is None  # 期望: 术语/漂移/开放漂移三者皆空 → 不注入


def test_build_injection_budget() -> None:
    mod = _load_plugin()
    # 150 条 × ~20 字符/行 = 3000 > 预算 2000 → 必截断；50 条装得下 → 不截断
    many = [
        {"canonical": f"术语{i}", "aliases": [f"旧写法{i}"]} for i in range(150)
    ]
    out = mod.build_injection(many, [], False)
    assert out is not None and out.startswith(mod._INJECT_HEAD)  # 期望: 有表头
    count = out.count("- 术语")
    assert count < 150  # 期望: 150 条超预算 → 截断生效
    head_part = out.split("\n你上一条")[0]
    assert len(head_part) <= mod._INJECT_BUDGET + 60  # 期望: 表头+术语行 ≤ 预算+首行容差
    few = [
        {"canonical": f"词{i}", "aliases": [f"旧{i}"]} for i in range(50)
    ]
    out2 = mod.build_injection(few, [], False)
    assert out2.count("- 词") == 50  # 期望: 50 条 × ~12 字符 = 600 < 2000 → 全量注入零截断


def test_build_injection_drift_lines() -> None:
    mod = _load_plugin()
    out1 = mod.build_injection([], [("旧称", "规范称")], False)
    assert "「旧称」→ 用「规范称」" in out1  # 期望: 表漂移给具体纠正对
    out2 = mod.build_injection([], [], True)
    assert "统一用词" in out2  # 期望: 开放集漂移给泛化纠正行


# ── 3. 跨轮闭环 ────────────────────────────────────────────────────────────

def test_cross_turn_loop(monkeypatch: Any) -> None:
    mod = _load_plugin()
    ctx, sid = _mk(mod, judge_result=False)
    entries = [{"canonical": "名单筛查", "aliases": ["名单扫描"]}]
    monkeypatch.setattr(mod, "_load_glossary", lambda: entries)
    ret = ctx.hooks["transform_llm_output"]("做名单扫描后入库", session_id=sid)
    assert ret is None  # 期望: 用户可见回复零改动
    st = mod._state(sid)
    assert st.get("pending_drifts") == [("名单扫描", "名单筛查")]  # 期望: 别名命中已记账
    injected = ctx.hooks["pre_llm_call"](session_id=sid)
    assert injected is not None and "名单筛查" in injected["context"]  # 期望: 注入含规范名
    assert "「名单扫描」→ 用「名单筛查」" in injected["context"]  # 期望: 纠正行含具体对照
    again = ctx.hooks["pre_llm_call"](session_id=sid)
    assert again is not None and "上一条回复称谓漂移" not in again["context"]  # 期望: 标记一次即消费


def test_open_drift_loop(monkeypatch: Any) -> None:
    mod = _load_plugin()
    ctx, sid = _mk(mod, judge_result=True)
    monkeypatch.setattr(mod, "_load_glossary", list)
    mod.llm_judge_json = lambda task, system, text, keys, **kw: {"coined_terms": []}
    ctx.hooks["transform_llm_output"]("我们先用查询器把全量名单过了一遍，随后又用检索工具查了第二遍，两轮口径不一致。", session_id=sid)
    injected = ctx.hooks["pre_llm_call"](session_id=sid)
    assert injected is not None and "统一用词" in injected["context"]  # 期望: judge=true → 泛化纠正注入


# ── 3.5 会话用词账本（L2 开放集根治件）────────────────────────────────────

def test_ledger_lock_and_inject(monkeypatch: Any) -> None:
    mod = _load_plugin()
    ctx = _FakeCtx()
    mod.register(ctx)
    monkeypatch.setattr(mod, "_load_glossary", list)
    monkeypatch.setattr(
        mod, "llm_judge_multi",
        lambda task, system, text, keys, **kw: {k: False for k in keys},
    )
    monkeypatch.setattr(
        mod, "llm_judge_json",
        lambda task, system, text, keys, **kw: {"key_terms": ["评分卡", "准入阈值"]},
    )
    long_reply = "本次评审采用评分卡口径，准入阈值按最新监管指引调整，全部结论已复核落库。" * 2
    ctx.hooks["transform_llm_output"](long_reply, session_id="sL")
    st = mod._state("sL")
    # 期望: 首次抽取的词锁进账本（顺序保持，无重复）
    assert st.get("ledger") == ["评分卡", "准入阈值"]  # 期望: judge_json 返回词全入账
    injected = ctx.hooks["pre_llm_call"](session_id="sL")
    assert injected is not None  # 期望: 账本非空 → 注入必非 None
    assert "评分卡" in injected["context"]  # 期望: 账本词进注入
    assert "已确立用词" in injected["context"]  # 期望: 账本行表头在
    # 时态纪律在 system prompt 规范段（_CONSISTENCY_RULE），注入层不重复
    assert "时态纪律" not in injected["context"]  # 期望: 规范已上移，注入零重复


def test_ledger_cap(monkeypatch: Any) -> None:
    mod = _load_plugin()
    monkeypatch.setattr(
        mod, "llm_judge_json",
        lambda task, system, text, keys, **kw: {"key_terms": [f"词{i}" for i in range(40)]},
    )
    st = mod._state("sCap")
    mod._update_ledger("这是一段足够长的回复，用于触发账本抽取路径的长度门槛检验。" * 2, "sCap", st)
    # 期望: 40 词入账被截到 _LEDGER_CAP=24
    assert len(st.get("ledger") or []) == mod._LEDGER_CAP


def test_ledger_short_reply_skipped() -> None:
    mod = _load_plugin()
    st = mod._state("sShort")

    def no_call(task: str, system: str, text: str, keys: Any, **kw: Any) -> Any:
        raise AssertionError("短回复不应触发账本抽取调用")

    mod.llm_judge_json = no_call
    mod._update_ledger("太短", "sShort", st)
    # 期望: <40 字符早退，零 judge 调用，账本不建
    assert "ledger" not in st


# ── 5. 语义层固化（跨会话 admission，持久化）──────────────────────────────

def _fake_home(monkeypatch: Any, tmp_path: Any) -> Any:
    mod_dir = tmp_path / "hermes_home"
    mod_dir.mkdir()
    import types as _t
    fake_constants = _t.ModuleType("hermes_constants")
    fake_constants.get_hermes_home = lambda: mod_dir  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "hermes_constants", fake_constants)
    return mod_dir


def test_consolidate_never_auto_promotes(monkeypatch: Any, tmp_path: Any) -> None:
    # weaken-ok: 原 test_consolidate_three_sessions_persistent 断言「3 会话即自动晋升为全局规范词」，该行为正是自造词被固化注入的根因，需求改为永不自动晋升
    """机器不得把反复出现的词自动认定为全局规范词。

    回复里出现的词由模型自己选，模型自造的词同样会被抽取；自动晋升会把自造词
    写成「跨会话规范写法，禁同义改写」注入每个会话，形成放大回路。规范词只能
    由人工登记进 terminology.yaml。
    """
    home = _fake_home(monkeypatch, tmp_path)
    # 模拟进程重启：各会话独立重载模块（内存态清零），计数只能来自文件
    for sid in ("sessA", "sessB", "sessC", "sessD"):
        mod2 = _load_plugin()
        mod2._consolidate(["评分卡"], sid)
    import json
    raw = json.loads((home / "terminology_consolidated.json").read_text(encoding="utf-8"))
    # 期望: 4 个会话出现同一词，terms 仍为空
    assert (raw.get("terms") or []) == []  # 期望: 不自动晋升
    # 期望: 出现记录仍留在 candidates，供人工审阅
    assert "评分卡" in (raw.get("candidates") or {})  # 期望: 候选记录保留


def test_injection_never_carries_consolidated_words(monkeypatch: Any, tmp_path: Any) -> None:
    """每轮注入不携带机器自动统计出的词。"""
    mod = _load_plugin()
    home = _fake_home(monkeypatch, tmp_path)
    import json
    path = home / "terminology_consolidated.json"
    path.write_text(
        json.dumps(
            {"terms": [{"canonical": "兜底线", "aliases": []}], "candidates": {}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(mod, "_load_glossary", list)
    ctx = _FakeCtx()
    mod.register(ctx)
    injected = ctx.hooks["pre_llm_call"](session_id="sNoConsolidated")
    # 期望: 注入为空（术语表空、无漂移、无账本），固化词不出现
    assert injected is None  # 期望: 固化词不进注入


def test_consolidate_two_sessions_keeps_candidates(monkeypatch: Any, tmp_path: Any) -> None:
    mod = _load_plugin()
    home = _fake_home(monkeypatch, tmp_path)
    mod._consolidate(["临时词"], "sessA")
    mod._consolidate(["临时词"], "sessB")
    import json
    raw = json.loads((home / "terminology_consolidated.json").read_text(encoding="utf-8"))
    # 期望: 2 会话未达标 → terms 空，但 candidates 持久化计数在（重启不丢）
    assert (raw.get("terms") or []) == []  # 期望: 2 < 3 阈值
    assert "临时词" in (raw.get("candidates") or {})  # 期望: admission 计数已落盘
    # 期望: 同会话重复出现不重复计会话
    mod._consolidate(["临时词"], "sessA")
    raw2 = json.loads((home / "terminology_consolidated.json").read_text(encoding="utf-8"))
    assert len(raw2["candidates"]["临时词"]["sessions"]) == 2  # 期望: 去重后仍 2


def test_consolidate_stale_candidate_skipped(monkeypatch: Any, tmp_path: Any) -> None:
    mod = _load_plugin()
    home = _fake_home(monkeypatch, tmp_path)
    mod._consolidate(["旧词"], "s1")
    import json
    # 手工把 last_seen 改成 40 天前 → 老化命中，跳过晋升
    path = home / "terminology_consolidated.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    from datetime import date, timedelta
    raw["candidates"]["旧词"]["last_seen"] = str(date.today() - timedelta(days=40))
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    mod2 = _load_plugin()
    mod2._consolidate(["旧词"], "s2")
    mod2._consolidate(["旧词"], "s3")
    raw2 = json.loads(path.read_text(encoding="utf-8"))
    # 期望: stale 候选不晋升（terms 空）
    assert (raw2.get("terms") or []) == []  # 期望: 老化候选禁入 terms


def test_consolidate_candidates_capped(monkeypatch: Any, tmp_path: Any) -> None:
    mod = _load_plugin()
    home = _fake_home(monkeypatch, tmp_path)
    path = home / "terminology_consolidated.json"
    import json
    # 预置超限候选：单会话旧日期噪声 + 一条双会话候选
    raw: Any = {"terms": [], "candidates": {}}
    for i in range(mod._CANDIDATES_MAX + 500):
        raw["candidates"][f"噪声词{i}"] = {
            "sessions": ["sA"], "last_seen": "2001-01-01",
        }
    raw["candidates"]["多会话保留词"] = {
        "sessions": ["sA", "sB"], "last_seen": "2001-06-01",
    }
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    mod._consolidate(["新词"], "sC")
    raw2 = json.loads(path.read_text(encoding="utf-8"))
    assert len(raw2["candidates"]) <= mod._CANDIDATES_MAX  # 期望: 上限生效
    assert "多会话保留词" in raw2["candidates"]  # 期望: 双会话优先于单会话保留
    assert raw2["candidates"]["新词"]["sessions"] == ["sC"]  # 期望: 本轮记账未被淘汰


def test_jargon_coined_names_terms_and_skips_ledger(monkeypatch: Any) -> None:
    """自造词命中：取回具体词、本轮不入账本、下轮注入点名具体词。"""
    mod = _load_plugin()
    ctx = _FakeCtx()
    mod.register(ctx)
    monkeypatch.setattr(mod, "_load_glossary", list)
    mod.llm_judge_multi = (
        lambda task, system, text, keys, **kw: {k: False for k in keys} | {"jargon_coined": True}
    )

    def fake_json(task: str, system: str, text: str, keys: Any, **kw: Any) -> Any:
        return {"coined_terms": ["判停双证", "兜底线"]}

    mod.llm_judge_json = fake_json
    reply = "先用判停双证确认进程已退出，再按兜底线规则清理残留文件，全部结论已复核落盘。"
    ctx.hooks["transform_llm_output"](reply, session_id="sCoined")
    st = mod._state("sCoined")
    # 期望: 命中轮抽取的词一个都不进账本（否则自造词被锁成「已确立用词」）
    assert "ledger" not in st  # 期望: 自造词不入账
    assert st.get("coined_terms") == ["判停双证", "兜底线"]  # 期望: 具体词已记录
    injected = ctx.hooks["pre_llm_call"](session_id="sCoined")
    assert injected is not None  # 期望: 有注入
    assert "判停双证" in injected["context"] and "兜底线" in injected["context"]  # 期望: 点名
    assert "生造压缩复合词" in injected["context"]  # 期望: 纠正行含禁令


def test_coined_terms_rescanned_without_judge(monkeypatch: Any) -> None:
    """已记录的自造词再次出现：确定性扫描命中，不依赖判定模型当轮是否报。"""
    mod = _load_plugin()
    ctx = _FakeCtx()
    mod.register(ctx)
    monkeypatch.setattr(mod, "_load_glossary", list)
    mod.llm_judge_multi = lambda task, system, text, keys, **kw: {k: False for k in keys}
    mod._state("sRescan")["coined_terms"] = ["判停双证"]
    ctx.hooks["transform_llm_output"](
        "这一步需要判停双证才能继续，之后我会把结果整理给你看。", session_id="sRescan"
    )
    # 期望: 判定模型没报，确定性扫描仍标出生造词再犯
    assert mod._state("sRescan").get("coined_drift") is True  # 期望: 再犯已标记
    injected = ctx.hooks["pre_llm_call"](session_id="sRescan")
    assert injected is not None and "判停双证" in injected["context"]  # 期望: 点名再犯词


def test_coined_correction_names_only_terms_in_this_reply(monkeypatch: Any) -> None:
    """纠正行只点名这一轮回复里真正出现的自造词（本轮新出现的 + 旧词里本轮又出现的），不把累计的旧词全列出来。"""
    mod = _load_plugin()
    ctx = _FakeCtx()
    mod.register(ctx)
    monkeypatch.setattr(mod, "_load_glossary", list)
    mod.llm_judge_multi = (
        lambda task, system, text, keys, **kw: {k: False for k in keys} | {"jargon_coined": True}
    )
    mod.llm_judge_json = lambda task, system, text, keys, **kw: {"coined_terms": ["新词丙"]}
    mod._state("sOffend")["coined_terms"] = ["旧词甲", "旧词乙"]

    ctx.hooks["transform_llm_output"](
        "这里又用了旧词甲，还用了新词丙，另一个以前点过的词这回没有用，结论已给出。", session_id="sOffend"
    )
    injected = ctx.hooks["pre_llm_call"](session_id="sOffend")["context"]
    correction = [line for line in injected.splitlines() if "你之前的回复存在" in line]
    # 期望: 纠正行只点名本轮真正出现的两个词
    assert len(correction) == 1  # 期望: 只有一行纠正
    assert "旧词甲" in correction[0] and "新词丙" in correction[0]  # 期望: 本轮出现的都点到
    assert "旧词乙" not in correction[0]  # 期望: 本轮没出现的累计旧词不再被点名


def test_standard_names_not_flagged_as_coined(monkeypatch: Any) -> None:
    """术语表的规范名与本会话已确立的标准名称不算自造词：判定取回的词里要过滤掉，取回后一个不剩就当没命中。"""
    mod = _load_plugin()
    ctx = _FakeCtx()
    mod.register(ctx)
    monkeypatch.setattr(mod, "_load_glossary", lambda: [
        {"canonical": "名单筛查", "aliases": ["名单扫描"]}
    ])
    mod.llm_judge_multi = (
        lambda task, system, text, keys, **kw: {k: False for k in keys} | {"jargon_coined": True}
    )
    seen_systems: list[str] = []

    def fake_json(task: str, system: str, text: str, keys: Any, **kw: Any) -> Any:
        seen_systems.append(system)
        return {"coined_terms": ["交付目录包", "名单筛查", "真自造词"]}

    mod.llm_judge_json = fake_json
    mod._state("sStd")["ledger"] = ["交付目录包"]
    ctx.hooks["transform_llm_output"](
        "两个交付目录包按名单筛查的结果都用了真自造词来说明，结论已给出。", session_id="sStd"
    )
    st = mod._state("sStd")
    # 期望: 标准名称（账本里的、术语表里的）都不进自造词记录
    assert st.get("coined_terms") == ["真自造词"]  # 期望: 只留真自造词
    # 期望: 取回时把标准名称告诉了判定模型
    assert seen_systems and "交付目录包" in seen_systems[0] and "名单筛查" in seen_systems[0]


def test_only_standard_names_reported_is_not_a_hit(monkeypatch: Any) -> None:
    """判定模型只报了标准名称：过滤后一个不剩，不标自造词、下一轮不注入纠正行、照常记账本。"""
    mod = _load_plugin()
    ctx = _FakeCtx()
    mod.register(ctx)
    monkeypatch.setattr(mod, "_load_glossary", list)
    mod.llm_judge_multi = (
        lambda task, system, text, keys, **kw: {k: False for k in keys} | {"jargon_coined": True}
    )
    mod.llm_judge_json = lambda task, system, text, keys, **kw: {"coined_terms": ["交付目录包"]}
    ledger_terms: list[str] = []

    def fake_ledger_json(task: str, system: str, text: str, keys: Any, **kw: Any) -> Any:
        return {"key_terms": list(ledger_terms)}

    mod.llm_judge_json = lambda task, system, text, keys, **kw: (
        fake_ledger_json(task, system, text, keys, **kw) if "key_terms" in keys
        else {"coined_terms": ["交付目录包"]}
    )
    mod._state("sStdOnly")["ledger"] = ["交付目录包"]
    ctx.hooks["transform_llm_output"](
        "这一版交付目录包的用途和用法已经写清楚，结论已给出，结果对得上。", session_id="sStdOnly"
    )
    st = mod._state("sStdOnly")
    # 期望: 没有被标成自造词
    assert not st.get("coined_drift") and not st.get("coined_terms")  # 期望: 不算命中
    assert "生造压缩复合词" not in ctx.hooks["pre_llm_call"](session_id="sStdOnly")["context"]  # 期望: 无纠正行


# ── 6. 阶梯注入（轻锚/全量）───────────────────────────────────────────────

def test_injection_compact_and_full_forms() -> None:
    mod = _load_plugin()
    entries = [
        {"canonical": f"规范词{i}", "aliases": [f"同义{i}", f"旧写法{i}"]}
        for i in range(20)
    ]
    full = mod.build_injection(entries, [], False, [])
    compact = mod.build_injection(entries, [], False, [], compact=True)
    # 期望: 轻锚仍在（非 None）且含规范词
    assert compact is not None and "规范词0" in compact  # 期望: 轻锚=规范词表
    # 期望: 轻锚不含别名映射（历史块已有）
    assert "同义0" not in compact  # 期望: 轻锚无 alias
    # 期望: 轻锚不超全量 1/2（真轻）
    assert len(compact) * 2 <= len(full)  # 期望: 轻锚≤全量一半
    # 漂移纠偏轮：compact=True 也必须回升全量（含别名映射指出改什么）
    drifts = [("同义0", "规范词0")]
    corrective = mod.build_injection(entries, drifts, False, [], compact=True)
    assert corrective is not None and "同义0" in corrective  # 期望: 纠偏轮含别名
    # 首轮全量形态不变（默认参数向后兼容）
    assert "同义0" in (full or "")  # 期望: 全量含 alias→canonical 映射


# ── 7. 规范层（system prompt 稳定段）──────────────────────────────────────

def test_consistency_section_registered_and_scoped() -> None:
    mod = _load_plugin()
    # 主会话：规范段返回规则原文（含同义词/时态/语体三纪律+优先级条款）
    main_text = mod._consistency_section({"platform": "cli"})
    assert "同一写法" in main_text and "时态" in main_text  # 期望: 用词/时态纪律齐备
    assert "优先于首次确立" in main_text  # 期望: 术语表优先级条款在
    assert len(main_text) < 400  # 期望: 规范段简短（<400 字符，含新增语体纪律后仍受控）
    # 排除平台：subagent/batch 返回空（core 跳过空段）
    for plat in ("subagent", "batch"):
        assert mod._consistency_section({"platform": plat}) == ""  # 期望: 排除平台空段


def test_consistency_section_covers_style_rule() -> None:
    mod = _load_plugin()
    main_text = mod._consistency_section({"platform": "cli"})
    # 期望: 新增语体纪律在 - 禁生造压缩复合词 - 首次使用必带定义
    assert "语体" in main_text  # 期望: 语体纪律标题在
    assert "生造压缩复合词" in main_text  # 期望: 压缩复合词禁令在
    assert "首次使用的术语必须伴随一句定义" in main_text  # 期望: 首现必定义在


def test_jargon_coined_loop(monkeypatch: Any) -> None:
    """生造压缩复合词跨轮闭环：judge jargon_coined=true → 记账 → 下轮注入纠正行。"""
    mod = _load_plugin()
    ctx = _FakeCtx()
    mod.register(ctx)
    monkeypatch.setattr(mod, "_load_glossary", list)

    def fake_judge(task: str, system: str, text: str, keys: Any, **kw: Any) -> Any:
        return {k: False for k in keys} | {"jargon_coined": True}

    mod.llm_judge_multi = fake_judge
    mod.llm_judge_json = lambda task, system, text, keys, **kw: {"coined_terms": []}
    # 期望: 检测路径——judge 判 jargon_coined → st 记账 coined_drift=True
    ctx.hooks["transform_llm_output"](
        "32题档标可信下限26分，84题档标可信下限16分。", session_id="sJ"
    )
    st = mod._state("sJ")
    assert st.get("coined_drift") is True  # 期望: 生造压缩词已记账
    # 期望: 注入路径——消费标记并输出纠正行（含「生造压缩复合词」措辞）
    injected = ctx.hooks["pre_llm_call"](session_id="sJ")
    assert injected is not None  # 期望: 有注入
    assert "生造压缩复合词" in injected["context"]  # 期望: 纠正行含禁令
    assert "首次使用的术语必须伴随一句定义" in injected["context"]  # 期望: 纠正行含首现必定义
    # 期望: 消费后标记清零（下轮不再注入同纠正行）
    again = ctx.hooks["pre_llm_call"](session_id="sJ")
    assert "生造压缩复合词" not in (again or {}).get("context", "")  # 期望: 标记一次即消费


def test_jargon_coined_covers_jargon(monkeypatch: Any) -> None:
    """行话未定义判据契约：judge 收到扩展后的判据（含行话示例），且打桩句触发记账。"""
    mod = _load_plugin()
    ctx = _FakeCtx()
    mod.register(ctx)
    monkeypatch.setattr(mod, "_load_glossary", list)
    received: dict[str, object] = {}

    # 捕获取代品收到的 system/keys（判据文本与键位——行为契约，不读源码）
    def fake_judge(task: str, system: str, text: str, keys: Any, **kw: Any) -> Any:
        received["system"] = system
        received["keys"] = keys
        return {k: False for k in keys} | {"jargon_coined": True}

    mod.llm_judge_multi = fake_judge
    mod.llm_judge_json = lambda task, system, text, keys, **kw: {"coined_terms": []}
    ctx.hooks["transform_llm_output"](
        "测试时给 llm_judge_multi 打桩，替换成固定返回值的假函数。", session_id="sJ"
    )
    # 期望: judge 收到扩展判据（覆盖行话类别与示例）
    assert "行话未定义" in str(received.get("system", ""))  # 期望: 判据含行话类别
    assert "打桩" in str(received.get("system", ""))  # 期望: 判据含打桩示例
    assert "jargon_coined" in str(received.get("keys"))  # 期望: 键位含 jargon_coined
    # 期望: 打桩句触发记账（judge jargon_coined=true → st.coined_drift）
    st = mod._state("sJ")
    assert st.get("coined_drift") is True  # 期望: 行话未定义已记账


def test_judge_output_quality_empty_short() -> None:
    """短文本不走 judge（<20 字符早退，None 不触发记账）。"""
    mod = _load_plugin()
    got = mod._judge_output_quality("太短")
    assert got is None  # 期望: 短文本不调 judge


def test_ledger_excludes_glossary_covered_terms(monkeypatch: Any) -> None:
    mod = _load_plugin()
    ctx, sid = _mk(mod, judge_result=False)
    # 术语表桩：含规范词「名单筛查」与别名「名单扫描」（测试不依赖真实
    # ~/.hermes/terminology.yaml，隔离用户环境）
    monkeypatch.setattr(
        mod, "_load_glossary",
        lambda: [{"canonical": "名单筛查", "aliases": ["名单扫描"]}],
    )
    # 账本抽取走 llm_judge_json 通道（不是 _mk 桩的 multi）
    def fake_json(task: str, system: str, text: str, keys: Any, **kw: Any) -> Any:
        if task == "terminology_ledger":
            return {"key_terms": ["名单筛查", "名单扫描", "评分卡"]}
        return {"naming_drift": False}
    mod.llm_judge_json = fake_json
    ctx.hooks["transform_llm_output"](
        "这是一段足够长的回复，专门用于越过账本抽取的四十字符最小长度阈值，"
        "从而真实触发术语抽取与 covered 过滤逻辑的执行路径验证。",
        session_id=sid,
    )
    st = mod._state(sid)
    # 期望: 术语表规范词（名单筛查）与别名（名单扫描）被过滤，仅开放集词入账
    assert st.get("ledger") == ["评分卡"]  # 期望: covered 过滤生效


# ── 4. fail-open ───────────────────────────────────────────────────────────


def test_load_glossary_reads_terms_yaml(monkeypatch: Any, tmp_path: Any) -> None:
    """术语表 SSOT 直读——94 行用错名（safe_load 裸名 NameError 被 fail-open
    吞成空表）会本测红：41.5h×260 次 WARNING 病历（引入 89cfed79a6）。"""
    mod = _load_plugin()
    home = _fake_home(monkeypatch, tmp_path)
    (home / "terminology.yaml").write_text(
        "terms:\n"
        "  - canonical: 名单筛查\n"
        "    aliases: [名单扫描]\n",
        encoding="utf-8",
    )
    got = mod._load_glossary()
    # 期望: 合法术语表直读成功，条目结构保真（NameError 退化态返回空表）
    assert got == [{"canonical": "名单筛查", "aliases": ["名单扫描"]}]


def test_load_glossary_fail_open_on_corrupt_yaml(monkeypatch: Any, tmp_path: Any) -> None:
    """fail-open 契约保护——损坏表按空表降级，绝不 raise（修复不得改变此契约）。"""
    mod = _load_plugin()
    home = _fake_home(monkeypatch, tmp_path)
    (home / "terminology.yaml").write_text("terms: [未闭合", encoding="utf-8")
    got = mod._load_glossary()
    # 期望: 解析异常 → 空表 + 不 raise
    assert got == []


def test_fail_open_judge_crash(monkeypatch: Any) -> None:
    mod = _load_plugin()
    ctx = _FakeCtx()
    mod.register(ctx)

    def boom(task: str, system: str, text: str, keys: Any, **kw: Any) -> Any:
        raise RuntimeError("judge down")

    mod.llm_judge_multi = boom
    monkeypatch.setattr(mod, "_load_glossary", list)
    ret = ctx.hooks["transform_llm_output"]("正常回复文本", session_id="s9")
    assert ret is None  # 期望: judge 崩溃不外泄（fail-open），钩子恒 None
    got = ctx.hooks["pre_llm_call"](session_id="s9")
    assert got is None  # 期望: 无术语表无漂移 → 不注入垃圾


def test_plugin_disabled_env(monkeypatch: Any) -> None:
    mod = _load_plugin()
    monkeypatch.setenv("TERMINOLOGY_GUARD_DISABLE", "1")
    ctx, sid = _mk(mod, judge_result=False)
    ret = ctx.hooks["transform_llm_output"]("x", session_id=sid)
    assert ret is None  # 期望: 禁用开关生效
    got = ctx.hooks["pre_llm_call"](session_id=sid)
    assert got is None  # 期望: 禁用态注入也空转
