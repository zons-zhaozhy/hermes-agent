"""Tests for the cron inactivity watchdog loop (runs on its own daemon thread)."""

import threading
import time
from types import SimpleNamespace

import pytest


class TestInactivityWatchdogLoop:
    """The daemon-thread inactivity helper must not depend on the caller thread."""

    def test_fires_when_idle_crosses_limit(self):
        from cron.scheduler_liveness import _inactivity_watchdog_loop

        stop = threading.Event()
        idle = {"s": 0.0}
        results: list = []
        sampled_twice = threading.Event()
        polls = {"n": 0}

        def _read_idle():
            polls["n"] += 1
            if polls["n"] >= 2:
                sampled_twice.set()
            return idle["s"]

        def _watch():
            sample: dict = {}
            fired = _inactivity_watchdog_loop(
                get_idle_seconds=_read_idle,
                limit_s=0.2,
                poll_s=0.05,
                stop=stop,
                future_done=lambda: False,
                trip_sample=sample,
            )
            results.append((fired, sample))

        watcher = threading.Thread(target=_watch, daemon=True)
        watcher.start()
        # The loop must have sampled below-limit idle before the cross, else the first
        # sample already fires; wait for that condition instead of the clock.
        assert sampled_twice.wait(timeout=2.0), "watchdog never sampled idle"
        idle["s"] = 1.0
        watcher.join(timeout=2.0)
        stop.set()
        # Trip-sample contract + meter clock correction: the reported awake-idle is the
        # judged sample minus microsecond-scale sleep-drift, so approx, not ==.
        import pytest as _pytest
        assert len(results) == 1
        fired, sample = results[0]
        assert fired is True
        assert sample["idle_s"] == _pytest.approx(1.0, abs=1e-3)
        assert not watcher.is_alive()

    def test_stops_when_future_completes_before_idle_limit(self):
        from cron.scheduler_liveness import _inactivity_watchdog_loop

        stop = threading.Event()
        fired = _inactivity_watchdog_loop(
            get_idle_seconds=lambda: 0.0,
            limit_s=10.0,
            poll_s=0.05,
            stop=stop,
            future_done=lambda: True,
        )
        assert fired is False

    def test_fires_while_caller_thread_is_blocked(self):
        """#94285: a blocked run_job thread must not disable the watchdog."""
        from cron.scheduler_liveness import _inactivity_watchdog_loop

        stop = threading.Event()
        idle = {"s": 1.0}
        result = {"fired": None}
        trip_sample: dict = {}

        def _watch():
            result["fired"] = _inactivity_watchdog_loop(
                get_idle_seconds=lambda: idle["s"],
                limit_s=0.15,
                poll_s=0.05,
                stop=stop,
                future_done=lambda: False,
                trip_sample=trip_sample,
            )

        watcher = threading.Thread(target=_watch, daemon=True)
        watcher.start()
        # Simulate the family-A stall: this thread cannot poll.
        time.sleep(0.4)
        watcher.join(timeout=2.0)
        stop.set()
        # 期望: 触发时返回 True，并把判定时刻 meter 校正后的 idle 值（≈1.0）与原值写进
        # trip_sample——raiser 据此原样上报，杜绝 "idle for 0s (limit 600s)" 假数
        assert result["fired"] is True
        assert trip_sample["idle_s"] >= 0.99  # meter 微秒级漂移校正后 ≈1.0，不卡严格下界
        assert trip_sample["raw_idle_s"] == 1.0
        assert not watcher.is_alive()

    def test_reports_judged_idle_via_trip_sample(self):
        """The loop must hand back the idle value it judged on (via trip_sample), so the raiser
        never has to resample cross-thread (the 'idle for 0s (limit 600s)'
        impossible-number incidents)."""
        from cron.scheduler import _inactivity_watchdog_loop

        stop = threading.Event()
        idle = {"s": 0.0}
        results: list = []
        sampled_twice = threading.Event()
        polls = {"n": 0}

        def _read_idle():
            polls["n"] += 1
            if polls["n"] >= 2:
                sampled_twice.set()
            return idle["s"]

        def _watch():
            sample: dict = {}
            fired = _inactivity_watchdog_loop(
                get_idle_seconds=_read_idle,
                limit_s=0.2,
                poll_s=0.05,
                stop=stop,
                future_done=lambda: False,
                trip_sample=sample,
            )
            results.append((fired, sample))

        watcher = threading.Thread(target=_watch, daemon=True)
        watcher.start()
        # Wait for the loop to have sampled below-limit idle before the cross (condition, not clock).
        assert sampled_twice.wait(timeout=2.0), "watchdog never sampled idle"
        idle["s"] = 1.0
        watcher.join(timeout=2.0)
        stop.set()
        # 期望: 返回值恒等于触发时刻的观测 idle（≈1.0，容许 meter 微秒级睡眠漂移校正），
        # 经 trip_sample 供 raise_inactivity_timeout 原样上报
        import pytest as _pytest
        assert len(results) == 1
        fired, sample = results[0]
        assert fired is True
        assert sample["idle_s"] == _pytest.approx(1.0, abs=1e-3)
        assert not watcher.is_alive()


class TestRaiseInactivityTimeoutObservedIdle:
    """The raiser must report the watchdog's judged idle value, not a fresh
    cross-thread resample that can read 0s right after the limit fired."""

    def _agent_double(self, seconds_since_activity: float):
        class _Agent:
            interrupted = None

            def get_activity_summary(self):
                return {
                    "last_activity_desc": "tool: terminal",
                    "seconds_since_activity": seconds_since_activity,
                    "api_call_count": 3,
                    "max_iterations": 40,
                    "current_tool": "terminal",
                }

            def interrupt(self, message=None):
                _Agent.interrupted = message

        return _Agent()

    def test_reports_observed_idle_not_resampled_zero(self):
        # 期望: 判定值 3621s 必须进异常文本；raise 时重采样到 0s（竞态/恢复瞬间）不得覆盖
        import pytest
        from cron.scheduler_liveness import raise_inactivity_timeout

        agent = self._agent_double(seconds_since_activity=0.0)
        with pytest.raises(TimeoutError) as ei:
            raise_inactivity_timeout(agent, "job-x", 600.0, tripped_idle=3621.0)
        assert "idle for 3621s" in str(ei.value)
        assert agent.interrupted  # hard-interrupt 不变量保持

    def test_falls_back_to_resample_when_no_observed_value(self):
        # 期望: 无观测值（直接调用）时保留旧采样语义
        import pytest
        from cron.scheduler_liveness import raise_inactivity_timeout

        agent = self._agent_double(seconds_since_activity=730.0)
        with pytest.raises(TimeoutError) as ei:
            raise_inactivity_timeout(agent, "job-y", 600.0)
        assert "idle for 730s" in str(ei.value)


class TestHostSleep:
    """A sleeping host freezes the whole job, so the nap is not job inactivity."""

    @pytest.mark.parametrize("during_sample", [False, True])
    def test_sleep_is_not_idle_time_but_awake_idle_still_fires(self, monkeypatch, during_sample):
        from agent import session_activity
        from cron.scheduler_liveness import _inactivity_watchdog_loop

        # Wall time keeps running while the host sleeps; monotonic time pauses (macOS, Linux).
        clock = SimpleNamespace(wall=1_000_000.0, mono=50.0)
        monkeypatch.setattr(
            session_activity, "time", SimpleNamespace(time=lambda: clock.wall, monotonic=lambda: clock.mono))
        last_activity_wall, start_mono = clock.wall, clock.mono
        polls = []

        class _Stop:
            def wait(self, timeout):
                polls.append(timeout)
                clock.wall += timeout
                clock.mono += timeout
                if len(polls) == 3 and not during_sample:
                    clock.wall += 900.0  # the laptop sleeps for 15 minutes mid-job
                return len(polls) > 1000

        def read_idle():
            idle = clock.wall - last_activity_wall
            if during_sample and len(polls) == 3:
                clock.wall += 900.0  # suspend after the activity read, before meter clocks
            return idle

        trip_sample: dict = {}
        fired = _inactivity_watchdog_loop(
            get_idle_seconds=read_idle,
            limit_s=600.0,
            poll_s=5.0,
            stop=_Stop(),
            future_done=lambda: False,
            trip_sample=trip_sample,
        )

        # Trip-sample contract: the loop reports the awake-idle value it judged
        # on via trip_sample — sleep-corrected by the meter, so still 600..605 here.
        assert fired is True
        assert 600.0 <= trip_sample["idle_s"] < 605.0
        awake_idle = clock.mono - start_mono
        assert 600.0 <= awake_idle < 605.0


def test_sleep_before_watchdog_thread_starts(monkeypatch):
    """The worker can record activity before the watchdog gets its first timeslice."""
    from agent import activity_tracking, session_activity
    from cron import scheduler

    clock = SimpleNamespace(wall=1000.0, mono=1000.0)
    timer = SimpleNamespace(time=lambda: clock.wall, monotonic=lambda: clock.mono)
    started, finish = threading.Event(), threading.Event()
    interrupted_at = []

    class Agent(activity_tracking.ActivityTrackingMixin):
        def run_conversation(self, *args, **kwargs):
            self._touch_activity("starting new turn")
            started.set()
            finish.wait(20)
            return {"final_response": "finished"}

        def get_activity_summary(self):
            return session_activity.build_activity_snapshot(
                last_activity_at=self._last_activity_ts,
                last_activity_description=self._last_activity_desc)

        def interrupt(self, message, **kwargs):
            interrupted_at.append(clock.mono - 1000.0)
            finish.set()

    original_start, original_wait = threading.Thread.start, threading.Event.wait

    def start(thread):
        if thread.name.startswith("cron-inactivity-"):
            assert started.wait(5), "worker did not start"
            clock.wall += 900
        return original_start(thread)

    def wait(event, timeout=None):
        if threading.current_thread().name.startswith("cron-inactivity-") and timeout == 5.0:
            clock.wall += timeout
            clock.mono += timeout
            return event.is_set()
        return original_wait(event, timeout)

    for module in (activity_tracking, session_activity, scheduler):
        monkeypatch.setattr(module, "time", timer)
    monkeypatch.setattr(threading.Thread, "start", start)
    monkeypatch.setattr(threading.Event, "wait", wait)
    monkeypatch.setattr(scheduler, "_cron_inactivity_seconds", lambda: 600.0)
    try:
        with pytest.raises(TimeoutError):
            scheduler._run_agent_with_watchdog(
                Agent(), "probe", {"schedule": {"kind": "every"}},
                "probe", "probe", "probe", None)
    finally:
        finish.set()
    assert interrupted_at and min(interrupted_at) >= 600.0


def test_timeout_reports_the_idle_sample_the_watchdog_tripped_on(monkeypatch):
    """A run that re-stamps activity between the trip and the raise (a stream resuming after a host
    sleep) must be reported with the idle figure that killed it, not "idle for 0s (limit 600s)"."""
    from cron import scheduler

    finish = threading.Event()

    class Agent:
        def run_conversation(self, *args, **kwargs):
            finish.wait(20)
            return {"final_response": "finished"}

        def get_activity_summary(self):
            # The watchdog sees 700s of silence; every later read sees the fresh re-stamp.
            on_watchdog = threading.current_thread().name.startswith("cron-inactivity-")
            return {"seconds_since_activity": 700.0 if on_watchdog else 0.0,
                    "last_activity_desc": "streaming response"}

        def interrupt(self, message, **kwargs):
            finish.set()

    original_wait = threading.Event.wait

    def wait(event, timeout=None):
        if threading.current_thread().name.startswith("cron-inactivity-") and timeout == 5.0:
            return event.is_set()
        return original_wait(event, timeout)

    monkeypatch.setattr(threading.Event, "wait", wait)
    monkeypatch.setattr(scheduler, "_cron_inactivity_seconds", lambda: 600.0)
    # tripped_idle is the meter-corrected sample: a few hundred microseconds of clock drift
    # turn 700.0 into 699.x before int(), so accept either second — the contract under test
    # is "the tripped sample, not the re-read 0s".
    try:
        with pytest.raises(TimeoutError, match=r"idle for (699|700)s \(limit 600s\)"):
            scheduler._run_agent_with_watchdog(
                Agent(), "probe", {"schedule": {"kind": "every"}},
                "probe", "probe", "probe", None)
    finally:
        finish.set()


def test_timeout_message_rounds_the_trip_sample_like_the_log_line(caplog):
    """The trip sample is wall idle minus the sleep meter's credit, so clock jitter lands it just
    under a whole second; the raised message and the log line must name the same figure."""
    from cron.scheduler_liveness import raise_inactivity_timeout

    agent = SimpleNamespace(get_activity_summary=lambda: {"last_activity_desc": "streaming response"})
    with caplog.at_level("ERROR", logger="cron.scheduler_liveness"), \
            pytest.raises(TimeoutError, match=r"idle for 700s \(limit 600s\)"):
        raise_inactivity_timeout(agent, "probe", 600.0, tripped_idle=699.99997)
    assert "idle for 700s" in caplog.text
