"""Shared ``status_line`` rendering for goals.

The owner ``GoalManager`` (gateway or standalone CLI) and the viewer-side
``GatewayGoalManager`` mirror render the same lines; the barrier branch differs by process:
liveness probes belong to the barrier's owner, while a mirror trusts the mirrored fields.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from hermes_cli.goals import GoalState


def status_meta(s: GoalState) -> str:
    """The ``turns/subgoals/contract/gates`` fragment every status_line branch shares.

    Contract:
        Postconditions: returns a non-empty string starting ``"<used>/<max> turns"``.
    """
    turns = f"{s.turns_used}/{s.max_turns} turns"
    sub = (
        f", {len(s.subgoals)} subgoal{'s' if len(s.subgoals) != 1 else ''}"
        if s.subgoals
        else ""
    )
    con = ", contract" if s.has_contract() else ""
    gat = (
        f", {len(s.gates)} gate{'s' if len(s.gates) != 1 else ''}"
        if s.gates
        else ""
    )
    return f"{turns}{sub}{con}{gat}"


def active_status_line(s: GoalState, meta: str, *, remote_barriers: bool = False) -> str:
    """The active branch of ``status_line``. ``remote_barriers`` renders a session/pid barrier
    from the mirrored fields without a liveness probe: the barrier lives in the owner process's
    process_registry / pid namespace, and a viewer process probing its own (empty) registry
    repaints the owner's parked goal as active. The owner's lazy clear plus the mirror refresh
    carry the lifted state instead.

    Contract:
        Preconditions: ``s.status == "active"``.
        Postconditions: starts with ``"⏳ Goal (parked"`` while a barrier renders, else
            ``"⊙ Goal (active"``.
    """
    from hermes_cli.goals import _pid_alive, _session_waiting  # late: the owner's probe seams

    if s.waiting_on_session and (remote_barriers or _session_waiting(s.waiting_on_session)):
        return f"⏳ Goal (parked on {s.waiting_reason or f'session {s.waiting_on_session}'}, {meta}): {s.goal}"
    if s.waiting_on_pid and (remote_barriers or _pid_alive(s.waiting_on_pid)):
        return f"⏳ Goal (parked on {s.waiting_reason or f'pid {s.waiting_on_pid}'}, {meta}): {s.goal}"
    if s.waiting_until and time.time() < s.waiting_until:
        remaining = int(s.waiting_until - time.time())
        wr = s.waiting_reason or f"{remaining}s"
        return f"⏳ Goal (parked {remaining}s — {wr}, {meta}): {s.goal}"
    return f"⊙ Goal (active, {meta}): {s.goal}"


class GoalStatusMixin:
    """Owner-side status introspection shared by goal managers."""

    def is_active(self) -> bool:
        return self._state is not None and self._state.status == "active"

    def awaiting_user(self) -> bool:
        """Paused by a needs-user verdict whose blocker checks are not used up (those resume by themselves)."""
        from hermes_cli.goals.manager import NEEDS_USER_PAUSE_PREFIX  # late: manager imports this mixin
        s = self._state
        return s is not None and s.status == "paused" and (s.paused_reason or "").startswith(NEEDS_USER_PAUSE_PREFIX)

    def judges_after_turn(self) -> bool:
        """Every surface's post-turn hook runs ``evaluate_after_turn`` when this holds."""
        return self.is_active() or self.awaiting_user()

    def blocker_check_due(self) -> bool:
        # Legacy needs_user rows also have timers. Only an explicit external check may run unattended.
        s = self._state
        return (s is not None and s.last_verdict == "needs_external" and self.awaiting_user()
                and 0 < s.next_blocker_check_at <= time.time())

    def has_goal(self) -> bool:
        return self._state is not None and self._state.status in {"active", "paused"}

    def has_contract(self) -> bool:
        return self._state is not None and self._state.has_contract()

    def status_line(self) -> str:
        s = self._state
        if s is None or s.status == "cleared":
            return "No active goal. Set one with /goal <text>."
        meta = status_meta(s)
        if s.status == "active":
            return self._active_status_line(s, meta)
        if s.status == "paused":
            from hermes_cli.goals.manager import GOAL_RESUME_HINT, NEEDS_USER_HINT, NEEDS_USER_PAUSE_PREFIX
            extra = f" — {s.paused_reason}" if s.paused_reason else ""
            if self.awaiting_user():
                return f"⏸ Goal ({NEEDS_USER_HINT}, {meta} — {(s.paused_reason or '')[len(NEEDS_USER_PAUSE_PREFIX):]}): {s.goal}"
            # Nothing else restarts this pause: name the way out ahead of the (often long,
            # width-truncated) reason, or a judge pause reads as permanent.
            from hermes_cli.goals.manager import BUDGET_PAUSE_PREFIX
            hint = (f"/goal continue for {s.max_turns} more turns"
                    if (s.paused_reason or "").startswith(BUDGET_PAUSE_PREFIX) else GOAL_RESUME_HINT)
            return f"⏸ Goal (paused — {hint}, {meta}{extra}): {s.goal}"
        if s.status == "done":
            return f"✓ Goal done ({meta}): {s.goal}"
        return f"Goal ({s.status}, {meta}): {s.goal}"

    def _active_status_line(self, s: GoalState, meta: str) -> str:
        """Owner-process rendering: a barrier counts only while its liveness probe holds."""
        return active_status_line(s, meta)
