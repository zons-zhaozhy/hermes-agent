"""Local launch receipts deduplicate identical frozen configs without changing reads."""
import json
from dataclasses import asdict

from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.authority._local import commit_local_session, local_receipt
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.local import CONFIG_BLOB_PREFIX, POLICY_PREFIX
from persistence.sqlite.conversation._store.local_lineage import _commit_local_target
from tests.contracts._scopes import MEDIA_ROOT
import pytest


@pytest.fixture
def store(backend, scope_a):
    return backend.open(scope_a)


@pytest.fixture
def db(store):
    """The store's StoreHolder, shared with its repositories."""
    return store.holder()


def _receipt(tmp_path, request_id):
    from gateway.config import Platform
    from gateway.session import SessionEntry, SessionSource
    from gateway.session_lifecycle import _now
    from gateway.session_policy import build_policy, created_surface
    from persistence.authority.bindings import local_session_id
    sid = local_session_id('profile', 'human', request_id)
    source = SessionSource(platform=Platform.LOCAL, chat_id=sid, user_id='human', chat_type='dm')
    now = _now()
    entry = SessionEntry('local:' + sid, sid, now, now, origin=source, platform=Platform.LOCAL)
    policy = build_policy({'source': 'cli', 'cwd': str(tmp_path), 'model': 'm', 'toolsets': []},
                          {'platform_toolsets': {'cli': []}}, private_secrets={})
    return {
        'profile_id': 'profile', 'principal_id': 'human', 'request_id': request_id,
        'session_id': sid, 'route': entry.session_key, 'entry': entry.to_dict(), 'policy': asdict(policy),
    }, created_surface(policy.source)


def _create_two(db, tmp_path):
    epoch = begin_runtime_epoch(db, instance_id='owner')
    receipts = {}
    for request_id in ('one', 'two'):
        receipt, surface = _receipt(tmp_path, request_id)
        commit_local_session(db, epoch=epoch, receipt=receipt, client_request=None, created_source=surface)
        receipts[request_id] = receipt
    return receipts['one'], receipts['two']


def _rows(db, prefix):
    with db._read_ctx() as conn:
        return conn.execute('SELECT key,value FROM state_meta WHERE key GLOB ?', (prefix + '*',)).fetchall()


def test_identical_config_json_is_deduplicated_and_transparently_restored(db, tmp_path):
    first, second = _create_two(db, tmp_path)
    stored = [json.loads(raw)['policy']['config_json'] for _, raw in _rows(db, POLICY_PREFIX)]
    assert len({value['$hermes_local_config_ref'] for value in stored}) == 1
    assert len(_rows(db, CONFIG_BLOB_PREFIX)) == 1
    config = local_receipt(db, first['session_id'])['policy']['config_json']
    assert isinstance(config, str) and config == local_receipt(db, second['session_id'])['policy']['config_json']


def test_legacy_receipts_are_compacted_safely(store, db, tmp_path):
    first, _second = _create_two(db, tmp_path)
    expected = local_receipt(db, first['session_id'])
    db._execute_write(lambda conn: conn.execute('UPDATE state_meta SET value=? WHERE key=?', (
        json.dumps(expected, ensure_ascii=False, separators=(',', ':')), POLICY_PREFIX + first['session_id'])))

    assert store.maintenance.compact_local_config_receipts() == 1
    assert local_receipt(db, first['session_id']) == expected
    assert len(_rows(db, CONFIG_BLOB_PREFIX)) == 1


def test_receipt_whose_blob_is_gone_is_refused_not_read(store, db, tmp_path):
    first, _second = _create_two(db, tmp_path)
    db._execute_write(lambda conn: conn.executemany('DELETE FROM state_meta WHERE key=?', [
        (key,) for (key, _) in _rows(db, CONFIG_BLOB_PREFIX)]))
    try:
        local_receipt(db, first['session_id'])
    except AuthorityRefusal as refused:
        assert str(refused) == 'storage_unavailable'
    else:
        raise AssertionError('a receipt without its config blob was readable')


def test_config_blob_lifecycle_follows_its_last_receipt(store, db, tmp_path):
    first, second = _create_two(db, tmp_path)
    db._execute_write(lambda conn: conn.execute('DELETE FROM state_meta WHERE key=?', (POLICY_PREFIX + first['session_id'],)))
    assert store.maintenance.prune_orphan_local_config_blobs() == 0
    db._execute_write(lambda conn: conn.execute('DELETE FROM state_meta WHERE key=?', (POLICY_PREFIX + second['session_id'],)))
    assert store.maintenance.prune_orphan_local_config_blobs() == 1
    assert _rows(db, CONFIG_BLOB_PREFIX) == []


def test_lineage_update_keeps_deduplication_and_transparent_restore(db, tmp_path):
    first, _second = _create_two(db, tmp_path)
    stored = local_receipt(db, first['session_id'])
    changed_entry = dict(stored['entry'], session_id='child')
    receipt = dict(stored, entry=changed_entry, lineage=[stored['session_id'], 'child'])
    db._execute_write(lambda conn: _commit_local_target(conn, receipt, changed_entry))
    assert local_receipt(db, first['session_id']) == receipt
    assert len(_rows(db, CONFIG_BLOB_PREFIX)) == 1


def test_auto_prune_pass_compacts_receipts_and_prunes_orphan_blobs(store, db, tmp_path, scope_a):
    from session_retention import run_auto_prune_and_vacuum
    from tests.contracts._scopes import MEDIA_ROOT

    first, _second = _create_two(db, tmp_path)
    legacy = local_receipt(db, first['session_id'])
    db._execute_write(lambda conn: conn.execute('UPDATE state_meta SET value=? WHERE key=?', (
        json.dumps(legacy, ensure_ascii=False, separators=(',', ':')), POLICY_PREFIX + first['session_id'])))
    result = run_auto_prune_and_vacuum(store, None, store_home=scope_a.profile_dir, media_root=MEDIA_ROOT,
                                       retention_days=90, min_interval_hours=0)
    assert 'error' not in result and result['config_receipts_compacted'] == 1
    assert result['config_blobs_pruned'] == 0 and result['orphan_results_pruned'] == 0
    assert local_receipt(db, first['session_id']) == legacy
