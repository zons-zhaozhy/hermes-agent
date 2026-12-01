"""Reclaim only unreachable terminal admission results."""
import json

import pytest

from persistence.sqlite.conversation._store.terminal import ADMISSION_PREFIX, RESULT_PREFIX


@pytest.fixture
def store(backend, scope_a):
    return backend.open(scope_a)


@pytest.fixture
def db(store):
    """The store's StoreHolder, shared with its repositories."""
    return store.holder()


def _put(db, key, value):
    db._execute_write(lambda conn: conn.execute('INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, ?)', (key, json.dumps(value))))


def _result_keys(db):
    with db._read_ctx() as conn:
        return {row[0] for row in conn.execute('SELECT key FROM state_meta WHERE key GLOB ?', (RESULT_PREFIX + '*',))}


def test_prunes_only_results_with_no_live_admission_or_tombstone(db):
    _put(db, ADMISSION_PREFIX + 'tombstone-admission', {'admission_id': 'tombstone-admission'})
    _put(db, RESULT_PREFIX + 'orphan', {'result': {'final_response': 'gone'}})
    _put(db, RESULT_PREFIX + 'live-admission', {'result': {'final_response': 'kept'}})
    _put(db, RESULT_PREFIX + 'tombstone-admission', {'result': {'final_response': 'kept'}})
    db._execute_write(lambda conn: conn.execute(
        """INSERT INTO session_admissions(
               admission_id, request_id, principal_id, target_session_id, lineage_json,
               payload_json, payload_digest, intent, status)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        ('live-admission', 'request-live', 'tester', 'live', json.dumps([]),
         json.dumps({'text': 'hello'}), 'digest', 'queue', 'terminal')))

    assert store.maintenance.prune_orphan_admission_results() == 1
    assert _result_keys(db) == {RESULT_PREFIX + 'live-admission', RESULT_PREFIX + 'tombstone-admission'}
