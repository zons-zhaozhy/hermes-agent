"""收尾守卫的判定线程必须带着配置档绑定。

一台主机同时服务多个配置档时，取密钥要先绑定「现在是哪个配置档」；线程池的
submit 不带上下文，判定在它自己的线程里就成了没绑定，密钥取不到（真机每天数百次
「named custom provider 'zai' has no resolvable api_key」）。
"""

import time
from unittest.mock import patch

import pytest

from agent import secret_scope
from plugins import finish_guard as fg
from plugins._llm_judge import TypedDecision


def _scope_probe(*_args) -> TypedDecision:
    """替身判定：只看这个线程里密钥作用域是否已绑定。"""
    try:
        secret_scope.get_secret("_finish_guard_probe_")
    except secret_scope.UnscopedSecretError:
        return TypedDecision(verdict=None)
    return TypedDecision(verdict=True)


@pytest.fixture
def multiplex_host():
    """开关是进程级的：用例结束后恢复原值。"""
    before = secret_scope.is_multiplex_active()
    secret_scope.set_multiplex_active(True)
    yield
    secret_scope.set_multiplex_active(before)


@pytest.mark.parametrize("run, unbound_answer", [
    (lambda: fg._decision_lacks_advice("有两个方案，你想用哪个？"), None),
    (lambda: fg._user_asked_verbatim("一字不差地输出下面这段"), False),
    (lambda: fg._judge_within("只回答 JSON", "hit", "text", time.monotonic() + 5.0), None),
], ids=["decision_lacks_advice", "user_asked_verbatim", "judge_within"])
def test_judge_thread_sees_the_bound_scope(multiplex_host, run, unbound_answer):
    with patch.object(fg, "_judge_decision_once", _scope_probe), \
         patch.object(fg, "_judge_verbatim_once", _scope_probe), \
         patch.object(fg, "_judge_bool_once", _scope_probe):
        assert run() is unbound_answer  # 期望: 未绑定配置档时判不出
        with secret_scope.set_secret_scope({"SOME_KEY": "value"}):
            assert run() is True  # 期望: 绑定跟到判定线程里，判定的 True 原样返回


def test_scratch_value_judge_thread_sees_the_bound_scope(multiplex_host):
    from plugins import _llm_judge
    from plugins.guards import scratch_value as sv

    def probe(**_kwargs):
        return _scope_probe()

    with patch.object(_llm_judge, "llm_decision_typed", probe):
        assert sv._judge_reusable("a probe script") is None  # 期望: 未绑定配置档时判不出
        with secret_scope.set_secret_scope({"SOME_KEY": "value"}):
            assert sv._judge_reusable("a probe script") is True  # 期望: 绑定跟到判定线程里
