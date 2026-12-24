"""Bounded, thread-safe observations for SQLite write transactions.

Metrics are aggregated per call site in memory. Each site retains a bounded recent sample window
for p50/p95/p99 estimates while lifetime counters remain exact. Recording never includes SQL,
bound values, or user data.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import threading
from typing import Sequence

_SAMPLE_LIMIT = 2048


@dataclass(frozen=True)
class WriteSiteMetrics:
    """Snapshot for one write call site."""

    site: str
    count: int
    commits: int
    failures: int
    slow: int
    rows_changed: int
    wait_ms_total: float
    wait_ms_max: float
    wait_ms_p50: float
    wait_ms_p95: float
    wait_ms_p99: float
    hold_ms_total: float
    hold_ms_max: float
    hold_ms_p50: float
    hold_ms_p95: float
    hold_ms_p99: float


@dataclass
class _SiteState:
    """Mutable accumulator owned by ``WriteObserver``."""

    count: int = 0
    commits: int = 0
    failures: int = 0
    slow: int = 0
    rows_changed: int = 0
    wait_ms_total: float = 0.0
    wait_ms_max: float = 0.0
    hold_ms_total: float = 0.0
    hold_ms_max: float = 0.0
    wait_ms_samples: deque[float] = field(default_factory=lambda: deque(maxlen=_SAMPLE_LIMIT))
    hold_ms_samples: deque[float] = field(default_factory=lambda: deque(maxlen=_SAMPLE_LIMIT))


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


class WriteObserver:
    """Collect per-site wait and lock-hold timings without retaining transaction details."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sites: dict[str, _SiteState] = {}

    def record(
        self,
        site: str,
        *,
        committed: bool,
        slow: bool,
        wait_seconds: float,
        hold_seconds: float,
        rows_changed: int,
    ) -> None:
        wait_ms = max(0.0, float(wait_seconds) * 1000.0)
        hold_ms = max(0.0, float(hold_seconds) * 1000.0)
        with self._lock:
            state = self._sites.setdefault(site, _SiteState())
            state.count += 1
            state.commits += int(committed)
            state.failures += int(not committed)
            state.slow += int(slow)
            state.rows_changed += max(0, int(rows_changed))
            state.wait_ms_total += wait_ms
            state.wait_ms_max = max(state.wait_ms_max, wait_ms)
            state.hold_ms_total += hold_ms
            state.hold_ms_max = max(state.hold_ms_max, hold_ms)
            state.wait_ms_samples.append(wait_ms)
            state.hold_ms_samples.append(hold_ms)

    def snapshot(self) -> tuple[WriteSiteMetrics, ...]:
        with self._lock:
            copied = [
                (
                    site,
                    state.count,
                    state.commits,
                    state.failures,
                    state.slow,
                    state.rows_changed,
                    state.wait_ms_total,
                    state.wait_ms_max,
                    list(state.wait_ms_samples),
                    state.hold_ms_total,
                    state.hold_ms_max,
                    list(state.hold_ms_samples),
                )
                for site, state in sorted(self._sites.items())
            ]
        return tuple(
            WriteSiteMetrics(
                site=site,
                count=count,
                commits=commits,
                failures=failures,
                slow=slow,
                rows_changed=rows_changed,
                wait_ms_total=wait_total,
                wait_ms_max=wait_max,
                wait_ms_p50=_percentile(wait_samples, 0.50),
                wait_ms_p95=_percentile(wait_samples, 0.95),
                wait_ms_p99=_percentile(wait_samples, 0.99),
                hold_ms_total=hold_total,
                hold_ms_max=hold_max,
                hold_ms_p50=_percentile(hold_samples, 0.50),
                hold_ms_p95=_percentile(hold_samples, 0.95),
                hold_ms_p99=_percentile(hold_samples, 0.99),
            )
            for (
                site, count, commits, failures, slow, rows_changed, wait_total, wait_max,
                wait_samples, hold_total, hold_max, hold_samples,
            ) in copied
        )
