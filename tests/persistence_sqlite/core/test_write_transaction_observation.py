"""Write transactions expose bounded, per-site timing without changing their transaction contract."""

from __future__ import annotations

import logging
import threading

import pytest

from persistence.sqlite._holder import StoreHolder


@pytest.fixture()
def holder(tmp_path):
    store = StoreHolder(tmp_path / "state.db")
    try:
        yield store
    finally:
        store.close()


def test_write_metrics_record_committed_site_wait_hold_and_rows(holder):
    def write_probe(conn):
        return conn.execute(
            "INSERT INTO state_meta (key, value) VALUES (?, ?)", ("observed", "committed")
        ).rowcount

    assert holder._execute_write(write_probe) == 1

    metrics = holder.write_metrics()
    assert len(metrics) == 1
    metric = metrics[0]
    assert "test_write_transaction_observation:test_write_metrics_" in metric.site
    assert metric.site.rsplit(" -> ", 1)[-1].endswith("write_probe"), metric.site
    assert (metric.count, metric.commits, metric.failures, metric.rows_changed) == (1, 1, 0, 1)
    assert metric.wait_ms_total >= 0.0
    assert metric.hold_ms_total > 0.0
    assert metric.hold_ms_p50 == metric.hold_ms_p95 == metric.hold_ms_p99
    assert holder.get_meta("observed") == "committed"


def test_failed_write_rolls_back_and_records_failure(holder):
    def failing_write(conn):
        conn.execute(
            "INSERT INTO state_meta (key, value) VALUES (?, ?)", ("rolled-back", "secret")
        )
        raise RuntimeError("probe failure")

    with pytest.raises(RuntimeError, match="probe failure"):
        holder._execute_write(failing_write)

    metric = holder.write_metrics()[0]
    assert (metric.count, metric.commits, metric.failures, metric.rows_changed) == (1, 0, 1, 0)
    assert holder.get_meta("rolled-back") is None


def test_waiting_for_writer_mutex_is_measured_and_slow_write_is_logged(holder, monkeypatch, caplog):
    monkeypatch.setattr(holder, "_SLOW_WRITE_WAIT_S", 0.01)
    monkeypatch.setattr(holder, "_SLOW_WRITE_HOLD_S", 0.01)
    monkeypatch.setattr(holder, "_WRITE_PATIENCE_S", 60.0)
    outcomes = []

    def write_probe(conn):
        outcomes.append(conn.execute(
            "UPDATE state_meta SET value = ? WHERE key = ?", ("secret-new-value", "missing")
        ).rowcount)

    holder._lock.acquire()
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            worker = threading.Thread(target=lambda: holder._execute_write(write_probe), name="waiter")
            worker.start()
            worker.join(0.1)
            assert worker.is_alive(), "write escaped the deliberately held writer mutex"
            holder._lock.release()
            worker.join(5)
    finally:
        if holder._lock.locked():
            holder._lock.release()

    assert not worker.is_alive()
    assert outcomes == [0]
    metric = holder.write_metrics()[0]
    assert metric.wait_ms_max >= 50.0
    assert metric.hold_ms_total >= 0.0
    assert metric.slow == 1
    lines = [record.getMessage() for record in caplog.records if "slow state.db write" in record.getMessage()]
    assert len(lines) == 1, lines
    assert "write_probe" in lines[0]
    assert "wait_ms=" in lines[0] and "hold_ms=" in lines[0] and "rows=0" in lines[0]
    assert "secret-new-value" not in lines[0] and "UPDATE" not in lines[0]
