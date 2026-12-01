"""Pausing a local goal must retire its durable queued wakes, not leave them ahead of user input."""
from types import SimpleNamespace

import pytest

from gateway.session import SessionStore
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import SessionActor, SessionRef, Submission
from gateway.config import GatewayConfig
from persistence_assembly import open_persistence, profile_scope

ACTOR = SessionActor('human', 'owned', frozenset({'session:submit', 'session:control'}), 'cli')
REF = SessionRef('owned', 's')
GOAL_REQUEST = '["goal-continuation","agent:main:local:dm:s","wake-1"]'


def _authority(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    persistence = open_persistence(profile_scope(home=tmp_path))
    from persistence.conversation.sessions import NewSession

    persistence.sessions.create(NewSession(session_id='s', source='test'))
    store = SessionStore(config=GatewayConfig(), sessions_dir=tmp_path / 'sessions')
    store._db, store._persistence_beside = persistence, lambda pinned: pinned
    runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=False),
                             _adapter_for_source=lambda source: None, session_store=store)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='current',
                                 epoch=persistence.runtime.begin_epoch(instance_id='current'),
                                 persistence=persistence)
    runner.session_authority = authority
    authority.sessions['s'] = LiveSession(SimpleNamespace(platform=None, user_id='human'), 'route')
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    return persistence, authority


def _submit(authority, request_id, text):
    return authority.submit(ACTOR, Submission(request_id=request_id, ref=REF,
                                              payload={'text': text}, intent='queue'))


@pytest.mark.asyncio
async def test_goal_pause_cancel_only_removes_goal_continuations(tmp_path, monkeypatch):
    persistence, authority = _authority(tmp_path, monkeypatch)
    try:
        await _submit(authority, 'user-follow-up', 'finish the user request')
        await _submit(authority, GOAL_REQUEST, '[Continuing toward your standing goal]\nGoal: ship')

        removed = await authority.cancel_goal_continuations('s')

        rows = persistence.admissions.list(session_id='s', pending_only=False)
    finally:
        persistence.close()
    statuses = {row.request_id: (row.status, row.outcome) for row in rows}
    assert removed == 1
    assert statuses == {
        'user-follow-up': ('queued', None),
        GOAL_REQUEST: ('terminal', 'cancelled'),
    }
