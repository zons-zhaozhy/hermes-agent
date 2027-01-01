"""Opt-in total-lifetime cap for one streaming response attempt.

The stale-stream detector bounds the gap BETWEEN chunks and resets on every
chunk, so a stream that keeps yielding data but never finishes (a gateway
trickling chunks, a runaway generation) is never cut. ``agent.stream_max_lifetime``
caps the wall-clock time since the current attempt started; it never resets on
chunk arrival. Default ``0`` = off, so a
legitimately long reasoning stream is never cut unless the user asks for it.
"""

from __future__ import annotations

import logging
import math
import time

logger = logging.getLogger(__name__)


def configured_stream_max_lifetime() -> float:
    """The ``agent.stream_max_lifetime`` value as configured (``0`` = off / absent / unreadable)."""
    try:
        from hermes_cli.config import load_config_readonly

        agent_cfg = (load_config_readonly() or {}).get("agent")
        value = agent_cfg.get("stream_max_lifetime") if isinstance(agent_cfg, dict) else None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    except Exception:  # unreadable config = the documented default (off)
        logger.debug("stream_max_lifetime: config unreadable, cap off", exc_info=True)
    return 0.0


def resolve_stream_max_lifetime(stale_timeout: float | None, request_timeout: float | None = None) -> float:
    """Cap in seconds, ``0`` when disabled. Floored at a finite stale timeout so the
    cap can never cut a stream the stale detector would still be waiting on.

    The yaml key stays opt-in; an explicit per-provider ``request_timeout_seconds`` also caps
    total attempt lifetime when the yaml key is off (the socket read timeout resets on every
    chunk, so a trickling stream otherwise outlives the operator's deadline). The yaml key
    wins when both are set: ``stream_max_lifetime`` above a provider timeout raises the cap."""
    configured = configured_stream_max_lifetime()
    if configured > 0 and math.isfinite(configured):
        cap = configured
    elif request_timeout is not None and request_timeout > 0 and math.isfinite(request_timeout):
        cap = float(request_timeout)
    else:
        return 0.0
    if stale_timeout is not None and math.isfinite(stale_timeout):
        return max(cap, stale_timeout)
    return cap


class StreamLifetimeExceeded(TimeoutError):
    """A stream attempt cut by ``agent.stream_max_lifetime`` or an explicit provider request
    timeout: the stream opened and was still delivering chunks, so the user-facing error names
    the setting that set the cap, not the endpoint."""

    def __init__(self, elapsed: float, cap: float, source: str = "agent.stream_max_lifetime"):
        self.cap = cap
        self.source = source
        super().__init__(
            f"Response still streaming after {elapsed:.0f}s, cut by {source} ({cap:g}s). Raise "
            f"that setting if this model legitimately streams this long; agent.stream_max_lifetime "
            "also overrides a provider timeout.")


class StreamLifetime:
    """Per-call clock: restarts whenever a new stream attempt is dispatched, so each
    retry gets the full cap, and after each kill (the killed attempt may unwind slowly)."""

    def __init__(self, cap: float, source: str = "agent.stream_max_lifetime"):
        self.cap = cap
        self.source = source
        self.attempt = None
        self.started = time.time()

    def exceeded(self, attempt) -> float | None:
        """Elapsed seconds when the cap is exceeded for ``attempt``, else ``None``."""
        if not self.cap:
            return None
        now = time.time()
        if attempt != self.attempt:
            self.attempt, self.started = attempt, now
            return None
        elapsed = now - self.started
        if elapsed <= self.cap:
            return None
        self.started = now
        return elapsed

