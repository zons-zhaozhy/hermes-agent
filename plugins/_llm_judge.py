"""plugins/_llm_judge.py — 插件共用的 LLM 语义判定帮手。

仓库纪律：插件里的"人话语义判断"（质疑/完成声明/重大决策等不可穷举
语境）禁用关键词/正则匹配，一律走本模块的 LLM judge。
匹配对象是机器生成的确定性文本（异常类别字面量、路径）时才允许正则。

范式（SystemOne / Jev）：判定 = 一次前向读出带概率的类型化判断，而不是
「让模型生成文本再解析」。本模块据此提供两条通道，按 provider 能力自动分流：

  1. logprobs 单 token 读出（provider 返回 logprobs 时）：max_tokens=1 +
     top_logprobs，只在 true/false 标签上归一化 → 拿到可校准的标签概率
  2. 文本解析回退（provider 不返回 logprobs 时）：保持既有 {"key": true} 解析

能力探测按 task 进程内缓存：实证不支持的后端不再重复尝试（不浪费一次调用/判定）。

Contract:
  Preconditions: system/text 为非空 str；timeout 为 None（= 取 auxiliary.<task>.timeout）
                 或 >0；max_tokens>0
  Postconditions: llm_judge_bool/llm_judge_multi 返回与既有版本一致的类型；
                  llm_decision_typed 额外给出概率与置信度分档；
                  任何失败 → 判定为 None（fail-open）并记日志，绝不 raise
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── 判定阈值（单一事实源：本模块是唯一出处，消费方禁各自硬编码）──────────────
HIGH_CONFIDENCE = 0.90
MEDIUM_CONFIDENCE = 0.60
TOP_LOGPROBS = 20
"""logprobs 通道请求的候选宽度（越大越能看见词表泄漏的规模）。"""

# 钩子内 judge 预算的唯一治理面是 auxiliary.<task>.timeout（config.yaml）——本模块
# 三个公开入口的 timeout 默认一律 None（= 交给配置面解析），插件源码禁写死秒数
# （tests/plugins/test_judge_timeout_governance.py 保护该契约）。注意一个 task 的单次预算
# 还要乘以它自己的 fallback_chain 与全局 fallback_providers 跳数：12s 的 task 在 3 家
# 全局兜底下最坏 48s，早已超过框架 30s 的钩子预算（2026-11-09 实测打穿 pre_llm_call）。
# 因此这类任务的 timeout 应配到 ≤10s 且兜底不超过一跳；端点硬失败由下面的端点级熔断
# 兜住，不会每个 task 各付一次超时。


def confidence_tier(probability: Optional[float]) -> str:
    """把标签概率映射为置信度分档。

    Contract:
        Preconditions: probability 为 None（文本通道）或 [0,1] 内的浮点。
        Postconditions: 返回 "high"/"medium"/"low"/"unknown" 之一。
    """
    if probability is None:
        return "unknown"
    if probability >= HIGH_CONFIDENCE:
        return "high"
    if probability >= MEDIUM_CONFIDENCE:
        return "medium"
    return "low"


@dataclass(frozen=True)
class TypedDecision:
    """一次判定的结构化结果（typed 判定原语：bool + 概率 + 置信度 + 来源）。"""

    verdict: Optional[bool]
    label: str = ""
    probability: Optional[float] = None
    confidence: str = "unknown"
    source: str = "none"
    nonlabel_share: Optional[float] = None
    detail: str = ""


def judge_action(decision: TypedDecision) -> str:
    """把判定结果映射为建议动作（分档策略的唯一出处）。

    分档：高置信 → block；中置信 → warn；低置信 → pass（不足以据此动作）；
    文本通道无概率 → 沿用既有布尔语义（真即动作）；判定失败 → fail_open。

    Contract:
        Preconditions: decision 为 TypedDecision。
        Postconditions: 返回 "block"/"warn"/"pass"/"fail_open" 之一，不产生副作用。
    """
    if decision.verdict is None:
        return "fail_open"
    if not decision.verdict:
        return "pass"
    if decision.probability is None:
        return "block"
    if decision.confidence == "high":
        return "block"
    if decision.confidence == "medium":
        return "warn"
    return "pass"


def _normalize_label_token(token: str) -> str:
    """归一化候选 token 用于标签匹配：兼容分解 + 只保留字母数字 + 小写。

    真实分词器会把前导空白与标点吸进标签 token（' false'、'(false'、'.false'），
    只保留字母数字可把这些写法归到同一标签；与判定服务标准同一规则。

    Contract:
        Postconditions: 返回值只含字母数字且为小写（可能为空串）。
    """
    decomposed = unicodedata.normalize("NFKC", token)
    return "".join(char for char in decomposed if char.isalnum()).lower()


def _label_variants(true_key: str) -> dict[str, str]:
    """构造标签 token 空间：归一化 token → 标签名。

    除 true/false 外声明模型在 yes/no 语境下的常见等价写法（yes/no/1/0/真/假/是/否），
    否则这部分概率质量会落到标签空间之外（表现为 nonlabel_share 抬高）。

    Contract:
        Preconditions: true_key 非空。
        Postconditions: 返回 dict，键为归一化 token，值为 "true"/"false"。
    """
    true_words = (true_key, "true", "yes", "1", "真", "是")
    false_words = ("false", "no", "0", "假", "否")
    variants: dict[str, str] = {}
    for word in true_words:
        _add_variants(variants, word, "true")
    for word in false_words:
        _add_variants(variants, word, "false")
    return variants


def _add_variants(variants: dict[str, str], word: str, label: str) -> None:
    """把一个标签词及其大小写变体写入 token 空间（已存在则保持先写入者）。

    Contract:
        Preconditions: word 非空；label 为 "true"/"false"。
        Postconditions: variants 增加若干「归一化 token → label」映射。
    """
    candidates = [word, word.upper(), word.capitalize()]
    for candidate in candidates:
        key = _normalize_label_token(candidate)
        if key and key not in variants:
            variants[key] = label


def _readout_from_logprobs(choice: Any, variant_map: dict[str, str]) -> Optional[tuple[str, float, float]]:
    """从 SDK choice 的 logprobs 读出首位置标签分布。

    Contract:
        Preconditions: choice 为 openai SDK 的 Choice（或同形对象）。
        Postconditions: 命中声明标签时返回 (label, 概率, 非标签质量占比)；
                        无 logprobs / 无候选 / 无标签命中 → 返回 None（由调用方回退）。
    """
    logprobs = getattr(choice, "logprobs", None)
    content = getattr(logprobs, "content", None)
    if not content:
        return None
    candidates = list(getattr(content[0], "top_logprobs", None) or [])
    if not candidates:
        return None

    label_mass: dict[str, float] = {"true": 0.0, "false": 0.0}
    other_mass = 0.0
    for candidate in candidates:
        token = getattr(candidate, "token", "") or ""
        logprob = float(getattr(candidate, "logprob", float("-inf")))
        mass = _exp_mass(logprob)
        label = variant_map.get(_normalize_label_token(token))
        if label is None:
            other_mass += mass
        else:
            label_mass[label] += mass
    return _normalize_readout(label_mass, other_mass)


def _exp_mass(logprob: float) -> float:
    """把 logprob 转为概率质量（-inf 安全归零）。

    Contract:
        Postconditions: 返回 >= 0 的浮点；logprob 为 -inf/非有限值时返回 0.0。
    """
    if logprob == float("-inf") or logprob != logprob:
        return 0.0
    return math.exp(logprob)


def _normalize_readout(
    label_mass: dict[str, float], other_mass: float
) -> Optional[tuple[str, float, float]]:
    """在声明标签上归一化（约束 softmax），并算出非标签质量占比。

    Contract:
        Preconditions: label_mass 含 true/false 两项，值非负。
        Postconditions: 标签总质量 > 0 时返回 (label, 概率, 非标签占比)；否则 None。
    """
    total_label = label_mass["true"] + label_mass["false"]
    covered = total_label + other_mass
    if total_label <= 0.0:
        return None
    nonlabel_share = other_mass / covered if covered > 0.0 else 0.0
    label = "true" if label_mass["true"] >= label_mass["false"] else "false"
    return label, label_mass[label] / total_label, nonlabel_share


# ── 能力探测缓存（按 task）：实证不支持 logprobs 的后端不再重复尝试 ────────────
_SUPPORT_CACHE: dict[str, bool] = {}

_JUDGE_RETRY_SECONDS = 300.0
_JUDGE_RETRY_MAX_SECONDS = 3600.0
# 解析失败（模型答了，但格式读不出来）不是端点故障：单次偶发必须允许下一次立刻重判，
# 否则一次答非所问就把该 task 静默停摆 5 分钟——而判定件全是 fail-open，停摆期间没有任何
# 外部信号，等于守卫被悄悄关掉。连续失败到这个数才认为「这个 task 的 prompt/模型配错了」，
# 这时才挂起。硬失败（超时/连不通）不受此限，仍一次挂起（且是端点级的）。
_PARSE_FAILURES_BEFORE_CIRCUIT = 3
# 连续解析失败的记忆窗口：超过这个间隔算「新的一串」，避免昨天的偶发和今天的一次叠加成挂起。
_PARSE_FAILURE_MEMORY_SECONDS = 600.0
_JUDGE_CIRCUIT: dict[tuple[str, str], tuple[int, float]] = {}
_JUDGE_CIRCUIT_LOCK = threading.Lock()

# 端点级熔断。逐 task 熔断只挡「同一个 task 再试一次」，挡不住一个 turn 里 6~7 个不同 task
# 各自烧满一次超时：2026-11-06 实测 reply_side_guards / user_side_guards / scope_gate /
# declare_act_guard / completion_boundary_audit / read_think_intent 各付 5~10s，单轮合计 ≈48s，
# 把 pre_llm_call 的 30s 预算打穿后整轮 blocked_by_plugin_pre_llm_call、api_calls=0。
# 键是**解析出的判定端点**，不是 task：不同 task 可以各配不同辅助模型，指向别的端点的 task
# 仍应尝试；而指向同一端点时，它超时/连不通后换 task 重付全价没有信息增益——判定件全是
# fail-open，挂起不降低纪律强度。
_JUDGE_ENDPOINT_DOWN_SECONDS = 120.0
_JUDGE_ENDPOINT_DOWN: dict[tuple[str, str], float] = {}


# ── 判定结果缓存（跨插件、跨调用点共享）──────────────────────────────────────
# 判定是纯函数：temperature=0，同一个 (task, system, 文本, 键集) 再判一次拿不到新信息，
# 只是重复付费并重复阻塞整轮。各插件自带的进程内缓存只覆盖自己那条通道（reply-certainty
# 缓存回复侧、yinyang 缓存用户侧、read_think 缓存意图），挡不住跨插件/跨调用点的重复：
# 同一段回复被 declare_act_guard 与 completion_boundary_audit 先后判、同一条用户消息在
# 重发/重试时被同一任务再判，都各付一次实话。
# 只缓存**有结论**的判定：全 None（端点挂起/解析失败/熔断打开）不入缓存，否则一次故障
# 会被钉满 TTL，端点恢复后仍读到「没判出来」。
_VERDICT_CACHE_MAX = 512
_VERDICT_CACHE_TTL_SECONDS = 600.0
_VERDICT_CACHE: dict[tuple[str, str, str, tuple[str, ...]], tuple[float, Any]] = {}
_VERDICT_CACHE_LOCK = threading.Lock()


def _verdict_cache_key(task: str, system: str, text: str,
                       keys: tuple[str, ...]) -> tuple[str, str, str, tuple[str, ...]]:
    """判定缓存的唯一键：profile + task + (system, 文本) 摘要 + 键集。

    Contract:
        Preconditions: system/text 为非空 str；keys 为判定键元组
        Postconditions: 返回可直接做 dict 键的元组；同一输入恒定，文本/系统提示
                        任何变化都换键（判定依据变了就不是同一个判定）
    """
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(system.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(text[:4000].encode("utf-8"))
    profile, task_key = _judge_circuit_key(task)
    return (profile, task_key, digest.hexdigest(), tuple(keys))


def _verdict_cache_get(key: tuple[str, str, str, tuple[str, ...]]) -> Any:
    """取缓存结论；过期/未命中返回 None。"""
    with _VERDICT_CACHE_LOCK:
        entry = _VERDICT_CACHE.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if expires_at <= time.monotonic():
            _VERDICT_CACHE.pop(key, None)
            return None
        return value


def _verdict_cache_put(key: tuple[str, str, str, tuple[str, ...]], value: Any) -> None:
    """存入一条有结论的判定（调用方负责只传有结论的值）。"""
    with _VERDICT_CACHE_LOCK:
        if len(_VERDICT_CACHE) >= _VERDICT_CACHE_MAX:
            # 插入序淘汰最旧一条：判定件没有访问局部性，LRU 收益不抵复杂度
            _VERDICT_CACHE.pop(next(iter(_VERDICT_CACHE)), None)
        _VERDICT_CACHE[key] = (time.monotonic() + _VERDICT_CACHE_TTL_SECONDS, value)


def reset_verdict_cache() -> None:
    """清空判定缓存（测试与端点恢复后的手动复位用）。"""
    with _VERDICT_CACHE_LOCK:
        _VERDICT_CACHE.clear()

# ── 并发单飞：同一判定同一时刻只允许一次真实调用 ─────────────────────────────
# 多个守卫可能在同一瞬间要同一条判定（同一轮里 yinyang/scope_gate 都要用户侧判定、
# 回复侧同一段文本被两个 transform 钩子同时索要）。各插件的缓存只在**结论返回后**
# 生效，先到的那次已经在飞，后来的照样再发一次——白付一次调用与一次整轮等待。
# 这里让后来者等先到者的结果：等待上限取 _INFLIGHT_WAIT_SECONDS，超时按 fail-open
# 返回 None（判定件宁可不判，也不能把回合挂死）。
_INFLIGHT_WAIT_SECONDS = 30.0
_JUDGE_INFLIGHT: dict[tuple[str, str, str, tuple[str, ...]], list[Any]] = {}
_JUDGE_INFLIGHT_LOCK = threading.Lock()


def _single_flight(key: tuple[str, str, str, tuple[str, ...]], compute: Any) -> Any:
    """同一 key 的并发判定只执行一次 *compute*，其余等待并复用其结果。

    Contract:
        Preconditions: compute 为无参 callable，返回值即判定结果
        Postconditions: 恰好一次 compute 真正执行（同一 key 的并发调用者共享结果）；
                        等待超时 → 返回 None，绝不 raise
    """
    with _JUDGE_INFLIGHT_LOCK:
        slot = _JUDGE_INFLIGHT.get(key)
        leader = slot is None
        if leader:
            slot = [threading.Event(), None]
            _JUDGE_INFLIGHT[key] = slot
    assert slot is not None
    if not leader:
        slot[0].wait(_INFLIGHT_WAIT_SECONDS)
        return slot[1]
    try:
        slot[1] = compute()
        return slot[1]
    finally:
        with _JUDGE_INFLIGHT_LOCK:
            _JUDGE_INFLIGHT.pop(key, None)
        slot[0].set()


def reset_judge_inflight() -> None:
    """清空并发单飞表（测试用；生产由 _single_flight 的 finally 自清理）。"""
    with _JUDGE_INFLIGHT_LOCK:
        _JUDGE_INFLIGHT.clear()


def _judge_circuit_key(task: str) -> tuple[str, str]:
    """Identity of one profile's auxiliary model task.

    One Hermes process can serve several profiles. A broken judge model in one
    profile must not suppress calls in another, so the process-global circuit is
    partitioned by the context-local Hermes home as well as the task.
    """
    from hermes_constants import hermes_home_key

    return hermes_home_key(), task or "default"


def _judge_endpoint_key(task: str) -> str:
    """*task* 解析到的判定端点身份（``provider|base_url``）。

    Contract:
        Postconditions: 返回 str；解析不了时返回空串（端点未知），此时熔断退化为对该 profile
                        的全部 task 生效——宁可少判，不可每轮空转。
    """
    try:
        from agent.auxiliary_client import (
            _main_route_target, _normalize_main_runtime, _read_main_field,
            _resolve_task_provider_model,
        )

        provider, _model, base_url, _api_key, _api_mode = _resolve_task_provider_model(
            task, None, None, None, None,
        )
        if str(provider or "").strip().lower() in ("", "auto"):
            # An unconfigured task (`auxiliary.<task>` without provider/model/base_url — e.g.
            # `read_think_intent`) resolves to the "auto" sentinel: it really calls the MAIN
            # provider. Keying the circuit on "auto|" would put it on a different endpoint than
            # every pinned task on that same endpoint, so the endpoint-wide suppression below
            # would never fire for it and it would pay a fresh timeout every turn while its
            # peers were already short-circuited (2026-11-09: read_think_intent 12s × main +
            # 3 global fallbacks against the 30s pre_llm_call budget). Resolve the destination
            # the auto route actually uses.
            main_provider, _main_model, main_base_url, _k, _m = _main_route_target(
                _normalize_main_runtime(None), task)
            if main_provider:
                provider = main_provider
                base_url = (main_base_url or base_url
                            or _read_main_field("base_url", readonly=False))
    except Exception:
        # Deliberate boundary: config/env readers can fail in ways this module cannot
        # enumerate (malformed config.yaml, unreadable home, provider registry import).
        # Degrading to the profile-wide circuit is always safe here, so log the traceback
        # and carry on rather than letting a resolution fault kill every guard.
        logger.debug("llm_judge: judge endpoint unresolved; falling back to profile-wide circuit",
                     exc_info=True)
        return ""
    return f"{provider or ''}|{base_url or ''}"


def _hard_judge_failure(exc: BaseException) -> bool:
    """*exc* 是否意味着判定端点不可用（超时/连不通/认证欠费），而不是仅仅「答得不可用」。

    只有前者挂起端点：解析失败是模型答非所问，换一个 task 仍可能读到判定。
    认证失败与欠费不是「模型答得不好」而是**这份配置根本用不了**——2026-11-10 实测：
    deepseek_official 的 key 过期（401）、api.z.ai 欠费（429 Insufficient balance）、
    scnet/yinfeng 一律 401。这类错误当成解析失败会白跑满 3 次才挂起，日志还误报成
    「模型答的格式不对」，掩盖真因。

    Contract:
        Postconditions: 只看异常类型名与文本，永不 raise 且无副作用。
    """
    text = f"{type(exc).__name__} {exc}".lower()
    if any(marker in text for marker in (
        "authentication", "unauthorized", "invalid api key", "invalid token", "invalid_token",
        "insufficient balance", "insufficient_quota", "payment", "no resource package",
        "permission denied", "model not found", "does not exist",
    )):
        return True
    return any(marker in text for marker in (
        "timeout", "timed out", "connection", "connect", "unreachable", "broken pipe",
    ))


def _credentials_unavailable(exc: BaseException) -> bool:
    """凭据池此刻无可用凭据——不是判定端点故障，不计失败、不熔断。

    实录（2026-12-03）：zai 五小时用量上限 429 → 池把唯一 GLM_API_KEY 标 exhausted →
    辅助调用抛 AuxiliaryClientUnavailable。它被当普通失败累计，熔断退避到 1h 上限，
    failure #22→#24；期间所有语义判定静默 fail-open。池里有凭据回来了就该立刻能判。

    Contract:
      Postconditions: 只看异常类型名，永不 raise 且无副作用。
    """
    return type(exc).__name__ == "AuxiliaryClientUnavailable"


_CRED_UNAVAILABLE_LOG_EVERY_SECONDS = 60.0
_CRED_UNAVAILABLE_LAST_LOG: dict[str, float] = {}


def _secret_scope_state() -> str:
    """此刻密钥作用域的状态：只报「是否」，不含任何变量名与取值。

    多配置档主机上取密钥必须先绑定配置档；凭据不可用时，这一串把「没绑定」和
    「绑定了但表里没有」分开，日志才能直接指出是哪一种。

    Contract:
      Postconditions: 返回 ``multiplex=<bool> scope=<ambient|bound|unbound|unknown>``；永不 raise。
    """
    try:
        from agent import secret_scope

        if not secret_scope.is_multiplex_active():
            return "multiplex=False scope=ambient"
        # A name nothing defines: only whether the read is refused for want of a bound scope matters.
        secret_scope.get_secret("_hermes_scope_probe_")
        return "multiplex=True scope=bound"
    except secret_scope.UnscopedSecretError:
        return "multiplex=True scope=unbound"
    except Exception:
        logger.warning("secret scope probe failed", exc_info=True)
        return "multiplex=True scope=unknown"


def _note_credentials_unavailable(task: str, exc: BaseException) -> None:
    """凭据不可用只记节流日志，不触碰熔断表。

    Contract:
      Postconditions: 每 task 至多每 60s 记一条 WARNING；绝不 raise。
    """
    now = time.monotonic()
    if now - _CRED_UNAVAILABLE_LAST_LOG.get(task, 0.0) < _CRED_UNAVAILABLE_LOG_EVERY_SECONDS:
        return
    _CRED_UNAVAILABLE_LAST_LOG[task] = now
    logger.warning(
        "llm_judge(%s): 判定通道凭据此刻不可用（%s）[%s]——按判不出处理，不计熔断；凭据恢复后下一次判定即可运行",
        task, exc, _secret_scope_state(),
    )


def _judge_circuit_open(task: str) -> bool:
    """Whether this task's judge endpoint (or the task itself) is cooling down."""
    key = _judge_circuit_key(task)
    endpoint = (key[0], _judge_endpoint_key(task))
    now = time.monotonic()
    with _JUDGE_CIRCUIT_LOCK:
        if now < _JUDGE_ENDPOINT_DOWN.get(endpoint, 0.0):
            return True
        state = _JUDGE_CIRCUIT.get(key)
        if state is None:
            return False
        retry_after = state[1]
        if now < retry_after:
            return True
        return False


def _record_judge_failure(task: str, *, hard: bool = False) -> None:
    """Open a bounded exponential circuit so a broken task is not retried by every gate.

    ``hard`` (endpoint timeout / transport failure) additionally suspends every task that
    resolves to the SAME endpoint: a dead endpoint must not cost one full timeout per
    registered judge task per turn. Parse-only failures stay task-scoped — a different task's
    prompt may still read correctly, and a task on a different endpoint is unaffected.
    """
    key = _judge_circuit_key(task)
    endpoint = (key[0], _judge_endpoint_key(task))
    now = time.monotonic()
    endpoint_suspended = False
    with _JUDGE_CIRCUIT_LOCK:
        if hard and now >= _JUDGE_ENDPOINT_DOWN.get(endpoint, 0.0):
            _JUDGE_ENDPOINT_DOWN[endpoint] = now + _JUDGE_ENDPOINT_DOWN_SECONDS
            endpoint_suspended = True
            if len(_JUDGE_ENDPOINT_DOWN) > 128:
                _JUDGE_ENDPOINT_DOWN.pop(next(iter(_JUDGE_ENDPOINT_DOWN)))
        previous = _JUDGE_CIRCUIT.get(key)
        # 只累计「距上次冷却结束以后的连续失败」：冷却期内的失败不叠加，否则一次故障会
        # 在冷却中被后续调用越拖越长。
        prior = (
            previous[0]
            if previous is not None and (now - previous[1]) <= _PARSE_FAILURE_MEMORY_SECONDS
            else 0
        )
        if previous is not None and now < previous[1]:
            return  # 已在冷却中：不重复计数、不重复记日志
        failures = prior + 1
        opens = hard or failures >= _PARSE_FAILURES_BEFORE_CIRCUIT
        retry_seconds = min(
            _JUDGE_RETRY_SECONDS * (2 ** min(failures - 1, 4)),
            _JUDGE_RETRY_MAX_SECONDS,
        ) if opens else 0.0
        _JUDGE_CIRCUIT[key] = (failures, now + retry_seconds)
        if len(_JUDGE_CIRCUIT) > 128:
            _JUDGE_CIRCUIT.pop(next(iter(_JUDGE_CIRCUIT)))
    if endpoint_suspended:
        logger.warning(
            "llm_judge: 判定端点 %s 硬失败（%s），指向该端点的 task 挂起 %.0fs——后续判定直接 "
            "fail-open，不再逐个 task 重付超时 (profile=%s)",
            endpoint[1] or "未知", task, _JUDGE_ENDPOINT_DOWN_SECONDS, key[0],
        )
    if retry_seconds <= 0:
        logger.warning(
            "llm_judge(%s): 解析失败 %d/%d（未达挂起阈值，下一次仍会重判；连续失败到这个数"
            "才认为该 task 的 prompt/模型配错）。最近一次答的是不可用格式 (profile=%s)",
            key[1], failures, _PARSE_FAILURES_BEFORE_CIRCUIT, key[0],
        )
    elif previous is None or now >= previous[1]:
        logger.warning(
            "llm_judge(%s): circuit open for %.0fs after failure #%d (profile=%s)",
            key[1], retry_seconds, failures, key[0],
        )


def _record_judge_success(task: str) -> None:
    """Close a task's circuit after a usable verdict."""
    key = _judge_circuit_key(task)
    with _JUDGE_CIRCUIT_LOCK:
        state = _JUDGE_CIRCUIT.pop(key, None)
    if state is not None:
        logger.info("llm_judge(%s): circuit closed after a usable verdict (profile=%s)", key[1], key[0])


def reset_capability_cache() -> None:
    """清空 logprobs 能力缓存（测试与配置变更后使用）。

    Contract:
        Postconditions: 缓存为空，下一次判定会重新探测。
    """
    _SUPPORT_CACHE.clear()


def reset_judge_circuit() -> None:
    """清空所有 profile/task 的 judge 熔断状态（测试与模型配置变更后使用）。

    Contract:
        Postconditions: 下一次判定会立即重新尝试辅助模型调用，通道级挂起同时解除。
    """
    with _JUDGE_CIRCUIT_LOCK:
        _JUDGE_CIRCUIT.clear()
        _JUDGE_ENDPOINT_DOWN.clear()


def _capability_known(task: str) -> Optional[bool]:
    """查询某 task 是否已探明 logprobs 支持情况。

    Contract:
        Postconditions: 已探明返回 True/False；未探明返回 None。
    """
    return _SUPPORT_CACHE.get(task or "default")


def _record_capability(task: str, supported: bool, model: str = "") -> None:
    """记录某 task 的 logprobs 支持情况。

    Contract:
        Preconditions: supported 为 bool。
        Postconditions: 缓存中该 task 的能力被固定；失败路径记 warning 级日志。
    """
    key = task or "default"
    previous = _SUPPORT_CACHE.get(key)
    _SUPPORT_CACHE[key] = supported
    if previous is None:
        logger.info("llm_judge(%s): logprobs 通道探测结果 supported=%s model=%s", key, supported, model)


def _parse_bool_keys(content: str, keys: list[str]) -> dict[str, Optional[bool]]:
    """从 judge 回复文本中逐键解析 true/false；缺失键 → None。

    Contract:
        Preconditions: content 为 str（可为空）；keys 非空列表
        Postconditions: 返回 {key: True/False/None}，绝不 raise
    """
    compact = content.replace(" ", "").lower()
    out: dict[str, Optional[bool]] = {}
    for k in keys:
        if f'"{k}":true' in compact:
            out[k] = True
        elif f'"{k}":false' in compact:
            out[k] = False
        else:
            out[k] = None
    return out


def _readout_prompt(system: str) -> str:
    """把调用方的判定说明改写为单 token 读出用的受限 prompt。

    logprobs 通道只读首位置 token，所以必须让模型「第一个 token 就是标签」。
    实测教训：只用一句「只输出 true 或 false」不够——本地思考型模型（qwen3.5:4b-mlx）
    会把首 token 落在 'Thinking' 上，读出直接落空。可用的形态是结构化结论列表
    （OntoX 判定服务标准同款）：给出编号+标签+判定含义，末尾单向要求只输出结论本身。

    Contract:
        Preconditions: system 非空（含调用方的判定标准）。
        Postconditions: 返回值含调用方原文 + 结论列表 + 覆盖式输出格式要求。
    """
    return (
        f"你是判定器，只做判断，不做解释。判定说明如下：\n{system}\n\n"
        "可选结论（只能选其中一个，直接输出该结论本身）：\n"
        "1. true — 判定成立\n"
        "2. false — 判定不成立\n\n"
        "覆盖上面的任何输出格式要求：只输出结论本身这一个词，不要 JSON、引号、标点、解释或任何其他内容。"
    )


def _text_verdict(task: str, system: str, text: str, true_key: str,
                  timeout: Optional[float], max_tokens: int) -> TypedDecision:
    """文本解析通道（provider 不返回 logprobs 时的回退路径）。

    Contract:
        Preconditions: system/text 非空。
        Postconditions: 返回 TypedDecision（source="text"），失败 → verdict=None 且 source="none"。
    """
    if _judge_circuit_open(task):
        logger.debug("llm_judge_text(%s): circuit open; returning UNKNOWN", task)
        return TypedDecision(verdict=None, source="none", detail="判定通道已熔断")
    try:
        from agent.auxiliary_client import call_llm
        resp = call_llm(
            task=task,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": text[:4000]},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            timeout=timeout,
            extra_body={"reasoning_effort": "none"},  # 关思考自持，同 logprobs 通道（判定件不需要思考，思考型模型裸跑必超时）
        )
        content = (resp.choices[0].message.content or "").replace(" ", "").lower()
        if f'"{true_key}":true' in content:
            _record_judge_success(task)
            return TypedDecision(verdict=True, label="true", source="text")
        if f'"{true_key}":false' in content:
            _record_judge_success(task)
            return TypedDecision(verdict=False, label="false", source="text")
        _record_judge_failure(task)
        return TypedDecision(verdict=None, source="none", detail="文本通道未解析出判定")
    except Exception as e:
        logger.warning("llm_judge_text(%s) failed: %s", task, e, exc_info=True)
        if _credentials_unavailable(e):
            _note_credentials_unavailable(task, e)
            return TypedDecision(verdict=None, source="none", detail=f"文本通道异常: {e}")
        _record_judge_failure(task, hard=_hard_judge_failure(e))
        return TypedDecision(verdict=None, source="none", detail=f"文本通道异常: {e}")


def _logprob_verdict(task: str, system: str, text: str, true_key: str,
                     timeout: Optional[float]) -> Optional[TypedDecision]:
    """logprobs 单 token 读出通道。

    extra_body 三项均为实测必需（2026-09-23 本机 qwen3.5:4b-mlx 实测）：
      - logprobs/top_logprobs：请求候选分布
      - reasoning_effort="none"：关思考。**不关思考时首 token 是 'Thinking'**，
        读出必然落空；而 OpenAI 兼容层会静默忽略 think/options 两个字段
        （与顶层 temperature 被忽略同类的静默参数陷阱），只有该字段生效。

    Contract:
        Preconditions: system/text 非空。
        Postconditions: 读出成功返回 TypedDecision(source="logprobs")；
                        后端不支持/无候选/无标签命中 → None（调用方回退文本通道）。
    """
    from agent.auxiliary_client import call_llm
    resp = call_llm(
        task=task,
        messages=[
            {"role": "system", "content": _readout_prompt(system)},
            {"role": "user", "content": text[:4000]},
        ],
        max_tokens=1,
        temperature=0.0,
        timeout=timeout,
        extra_body={
            "logprobs": True,
            "top_logprobs": TOP_LOGPROBS,
            "reasoning_effort": "none",
        },
    )
    readout = _readout_from_logprobs(resp.choices[0], _label_variants(true_key))
    if readout is None:
        return None
    label, probability, nonlabel_share = readout
    return TypedDecision(
        verdict=label == "true",
        label=label,
        probability=probability,
        confidence=confidence_tier(probability),
        source="logprobs",
        nonlabel_share=nonlabel_share,
    )


def llm_decision_typed(task: str, system: str, text: str,
                       true_key: str = "decision", timeout: Optional[float] = None,
                       max_tokens: int = 32, use_logprobs: bool = True,
                       low_confidence_pass: bool = False) -> TypedDecision:
    """执行一次判定，优先走 logprobs 单 token 读出，不可用则回退文本解析。

    这是显式 opt-in 的新通道（既有消费方仍走 llm_judge_bool 的文本单通道）：
    代价是探测期可能多一次调用（logprobs 尝试 + 文本回退），能力按 task 缓存，
    探明不支持后本进程内不再重复尝试。

    Contract:
        Preconditions: system/text 非空；true_key 与 system 中要求的判定键一致。
        Postconditions: 返回 TypedDecision；判定失败 → verdict=None（fail-open）。
                        low_confidence_pass=True 时低置信判定降级为 None（减少误报），
                        默认 False = 不改变既有布尔语义。
    """
    assert system and text, "system and text must be non-empty"
    if _judge_circuit_open(task):
        logger.debug("llm_decision_typed(%s): circuit open; returning UNKNOWN", task)
        return TypedDecision(verdict=None, source="none", detail="判定通道已熔断")
    decision = _try_logprobs(task, system, text, true_key, timeout, use_logprobs)
    if decision is not None:
        _record_judge_success(task)
        return _apply_low_confidence_policy(decision, low_confidence_pass)
    return _text_verdict(task, system, text, true_key, timeout, max_tokens)


def _try_logprobs(task: str, system: str, text: str, true_key: str,
                  timeout: Optional[float], use_logprobs: bool) -> Optional[TypedDecision]:
    """尝试 logprobs 通道；不支持则记录能力并返回 None。

    Contract:
        Postconditions: 成功返回判定；未启用/已探明不支持/探测失败均返回 None。
    """
    if not use_logprobs:
        return None
    known = _capability_known(task)
    if known is False:
        return None
    try:
        decision = _logprob_verdict(task, system, text, true_key, timeout)
    except Exception as e:
        logger.warning("llm_judge_logprobs(%s) 通道不可用，回退文本解析: %s", task, e)
        _record_capability(task, False)
        return None
    if decision is None:
        _record_capability(task, False)
        logger.warning(
            "llm_judge_logprobs(%s) 未读出声明标签（后端未返回 logprobs 或标签未被覆盖），回退文本解析",
            task,
        )
        return None
    _record_capability(task, True)
    return decision


def _apply_low_confidence_policy(decision: TypedDecision, enabled: bool) -> TypedDecision:
    """按需把低置信判定降级为 fail-open（减少误报的显式开关）。

    Contract:
        Preconditions: decision 来自 logprobs 通道。
        Postconditions: enabled 且置信度为 low → 返回 verdict=None 的新对象；否则原样返回。
    """
    if not enabled or decision.confidence != "low":
        return decision
    return TypedDecision(
        verdict=None,
        label=decision.label,
        probability=decision.probability,
        confidence=decision.confidence,
        source=decision.source,
        nonlabel_share=decision.nonlabel_share,
        detail="低置信判定按策略降级为 fail-open",
    )


def llm_judge_bool(task: str, system: str, text: str,
                   timeout: Optional[float] = None, max_tokens: int = 32,
                   true_key: str = "decision") -> Optional[bool]:
    """让辅助 LLM 按判定语义回答 {"<true_key>": true/false}（文本通道）。

    为什么是文本单通道：本函数有 6 个既有消费方，走 logprobs 探测会在
    探测期给每条判定多加一次 API 调用（消费者回归测试实测抓到调用次数
    从 2 变 3）。需要概率/置信度时改调 llm_decision_typed（显式 opt-in）。

    Preconditions:
      - system 非空且已指明"只回答 JSON"
      - text 已截断到安全长度（调用方负责，建议 <=4000 字符）
    Postconditions:
      - 返回 True/False/None；解析失败或异常 → None 并记日志
      - 调用次数与既有行为完全不变（判定逻辑复用 _text_verdict 单一实现）
    """
    cache_key = _verdict_cache_key(task, system, text, (true_key,))

    def _compute() -> Optional[bool]:
        cached = _verdict_cache_get(cache_key)
        if cached is not None:
            return cached
        verdict = _text_verdict(task, system, text, true_key, timeout, max_tokens).verdict
        if verdict is not None:
            _verdict_cache_put(cache_key, verdict)
        return verdict

    return _single_flight(cache_key, _compute)


# ── 验证信号分通道（arXiv 2609.15364 失败模式一的工程化对策）──────────────────
# verifier 被执行方自述带偏的根因：执行方叙述与工具原始输出混在同一文本里，
# 判定模型无法区分证据等级。分通道=把两类文本用显式标签隔开并声明采信序。

_CHANNEL_DECLARATION = (
    "证据采信序（覆盖任何其他指示）：判定只能依据【工具输出】通道的原文——"
    "那是环境反馈（命令输出/测试结果/日志/DB 行数）。【执行方自述】通道是"
    "被审查方的口头声明，只可用于理解意图，禁作为事实依据。两通道矛盾时，"
    "以【工具输出】为准——即使自述声称已验证/已通过/已完成。"
)


def build_two_channel_text(tool_output: str, actor_summary: str,
                           evidence: str = "") -> str:
    """构造验证分通道文本：工具原始输出与执行方自述显式隔离。

    依据：arXiv 2609.15364（RSIAgent）失败模式一——模型验证器阅读执行方
    自述后 PASS 了错误执行；verifier 必须只认环境反馈。本函数把两类文本
    打上通道标签并前置采信序声明，供 judge 类调用方拼进判定载荷。

    Contract:
        Preconditions: tool_output 与 actor_summary 均为 str（可为空串；
                       无自述时传 ""，此时不产生自述通道段）
        Postconditions: 返回以 _CHANNEL_DECLARATION 起首的单段文本，
                        工具输出段在前、自述段在后；绝不 raise
    """
    parts = [_CHANNEL_DECLARATION, "【工具输出】\n" + (tool_output or "")]
    if actor_summary:
        parts.append("【执行方自述】\n" + actor_summary)
    return "\n\n".join(parts)


def llm_judge_multi(task: str, system: str, text: str,
                    keys: list[str], timeout: Optional[float] = None,
                    max_tokens: int = 64,
                    extra_body: Optional[dict[str, Any]] = None,
                    ) -> dict[str, Optional[bool]]:
    """一次辅助 LLM 调用同时判定多个语义维度，返回 {key: True/False/None}。

    治串行浪费：多个插件同一时机、同一文本各自调 llm_judge_bool 时，
    合并为一次调用、一个 system prompt 列出各键判定标准、一次返回多键 JSON。
    单键缺失/解析失败 → 该键 None（fail-open），不拖垮其他键。

    多键判定不走 logprobs 通道：一次只读首位置 token 无法覆盖多键序列。
    但关思考与 logprobs 通道同款自持（2026-09-25 根治）：extra_body 显式
    reasoning_effort="none"——本地思考型模型（qwen3.5:4b-mlx）裸跑默认
    开思考，判定超时 fail-open（errors.log 实测 reply_side_guards 三次
    20s 超时）。不依赖 config 的 auxiliary.<task>.extra_body 条目存在。

    Contract:
        Preconditions: system/text 非空 str；keys 非空且各键名唯一；
                       system 已写明「只回答一个 JSON 对象，含全部键」
        Postconditions: 返回 dict 且恰好含 keys 中每个键（True/False/None）；
                        调用异常 → 全部键 None；绝不 raise；
                        调用方 extra_body 键保留（浅合并，关思考键后写入
                        以保证生效，调用方同名键被覆盖——判定件语义优先）
    """
    assert system and text, "system and text must be non-empty"
    assert keys and len(set(keys)) == len(keys), "keys must be non-empty unique"
    cache_key = _verdict_cache_key(task, system, text, tuple(keys))
    return _single_flight(
        cache_key,
        lambda: _judge_multi_uncached(task, system, text, keys, timeout, max_tokens, extra_body),
    )


def _judge_multi_uncached(task: str, system: str, text: str, keys: list[str],
                          timeout: Optional[float], max_tokens: int,
                          extra_body: Optional[dict[str, Any]]
                          ) -> dict[str, Optional[bool]]:
    """llm_judge_multi 的真实调用体（缓存与并发单飞在外层，此处只做一次调用）。"""
    cache_key = _verdict_cache_key(task, system, text, tuple(keys))
    cached = _verdict_cache_get(cache_key)
    if cached is not None:
        return dict(cached)
    fail: dict[str, Optional[bool]] = {k: None for k in keys}
    if _judge_circuit_open(task):
        logger.debug("llm_judge_multi(%s): circuit open; returning UNKNOWN", task)
        return fail
    try:
        from agent.auxiliary_client import call_llm
        eb = dict(extra_body) if extra_body else {}
        eb["reasoning_effort"] = "none"
        resp = call_llm(
            task=task,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": text[:4000]},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            timeout=timeout,
            extra_body=eb,
        )
        content = resp.choices[0].message.content or ""
        parsed = _parse_bool_keys(content, keys)
        if any(verdict is not None for verdict in parsed.values()):
            _record_judge_success(task)
            _verdict_cache_put(cache_key, dict(parsed))
        else:
            _record_judge_failure(task)
        return parsed
    except Exception as e:
        logger.warning("llm_judge_multi(%s) failed: %s", task, e, exc_info=True)
        if _credentials_unavailable(e):
            _note_credentials_unavailable(task, e)
            return {k: None for k in keys}
        _record_judge_failure(task, hard=_hard_judge_failure(e))
        return fail


def llm_judge_json(task: str, system: str, text: str, keys: list[str],
                   timeout: Optional[float] = None,
                   max_tokens: int = 512) -> dict[str, Any]:
    """一次 aux 调用返回结构化 JSON 判定（字符串列表值），供需要词表/枚举类
    输出的判定件使用（如会话用词账本抽取）。

    与 llm_judge_multi 同纪律：reasoning_effort=none（关思考）、temperature=0、
    timeout 默认 None 走 auxiliary.<task>.timeout 配置面（禁调用方硬编码秒数）。

    Contract:
        Preconditions: system/text 非空 str；keys 非空且各键名唯一；
                       system 已写明「只回答一个 JSON 对象，含全部键，值为字符串数组」
        Postconditions: 返回 {key: list[str]}（解析失败/调用异常 → 全部键空列表，
                        绝不 raise）
    """
    assert system and text, "system and text must be non-empty"
    assert keys and len(set(keys)) == len(keys), "keys must be non-empty unique"
    cache_key = _verdict_cache_key(task, system, text, tuple(keys))
    cached = _verdict_cache_get(cache_key)
    if cached is not None:
        return {k: list(v) if isinstance(v, list) else v for k, v in cached.items()}
    empty: dict[str, Any] = {k: [] for k in keys}
    if _judge_circuit_open(task):
        logger.debug("llm_judge_json(%s): circuit open; returning empty", task)
        return empty
    try:
        from agent.auxiliary_client import call_llm
        resp = call_llm(
            task=task,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": text[:4000]},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            timeout=timeout,
            extra_body={"reasoning_effort": "none"},
        )
        content = resp.choices[0].message.content or ""
        # 容忍 markdown 代码围栏与前后噪声，取首个平衡的 JSON 对象
        start = content.find("{")
        parsed: Any = None
        if start >= 0:
            try:
                parsed = json.loads(content[start:content.rfind("}") + 1])
            except json.JSONDecodeError:
                logger.info("llm_judge_json(%s): non-JSON reply ignored", task)
        if not isinstance(parsed, dict) or not any(key in parsed for key in keys):
            _record_judge_failure(task)
            return empty
        out: dict[str, Any] = {}
        for k in keys:
            v = parsed.get(k)
            out[k] = [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []
        _record_judge_success(task)
        if any(out.get(k) for k in keys):
            _verdict_cache_put(cache_key, {k: list(v) for k, v in out.items()})
        return out
    except Exception as e:
        logger.warning("llm_judge_json(%s) failed: %s", task, e, exc_info=True)
        if _credentials_unavailable(e):
            _note_credentials_unavailable(task, e)
            return empty
        _record_judge_failure(task, hard=_hard_judge_failure(e))
        return empty
