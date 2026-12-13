"""Tests for the append-only SQLite ledger and its hash chain.

Every test runs against a temporary database (``tmp_path``) or an in-memory
ledger; nothing touches the network or a real ledger.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pytest

from veritygate.errors import LedgerError
from veritygate.ledger import Ledger, LedgerValidationError, build_anchor, verify_anchor
from veritygate.models import (
    EVENT_PREDICTION,
    EVENT_VERIFICATION,
    GENESIS_HASH,
    Prediction,
    canonical_json,
    chain_hash,
)

FIXED_NOW = datetime(2026, 4, 15, 12, 0, 0, tzinfo=timezone.utc)

RECORD_KEYS = {
    "prediction_id",
    "agent_id",
    "domain",
    "statement",
    "confidence",
    "created_at",
    "horizon",
    "metric",
    "target",
    "evidence_refs",
    "metadata",
    "schema_version",
    "prev_hash",
    "record_hash",
    "status",
    "verification_count",
    "latest_verification",
    "due",
    "resolved",
    "outcome_credit",
    "age_days",
    "verifications",
}


def _fixed_clock() -> datetime:
    return FIXED_NOW


@contextmanager
def _raw_connection(path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open a plain autocommit connection for out-of-band SQL assertions."""
    connection = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
    try:
        yield connection
    finally:
        connection.close()


def test_register_and_read_roundtrip(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db", clock=_fixed_clock)
    try:
        prediction = ledger.register_prediction(
            statement="The migration ships by 2026-04-30.",
            confidence=0.7,
            agent_id="demo",
            domain="software_estimation",
            horizon="2026-04-30",
            metric="delivery date",
            target="migration",
            evidence_refs=["[1]", "https://example.test/review"],
            metadata={"source": "test"},
        )
        assert prediction.prediction_id.startswith("pred_")
        assert prediction.created_at == "2026-04-15T12:00:00Z"
        assert prediction.prev_hash == GENESIS_HASH

        record = ledger.get_prediction(prediction.prediction_id)
        assert record is not None
        assert set(record) == RECORD_KEYS
        assert record["statement"] == "The migration ships by 2026-04-30."
        assert record["confidence"] == 0.7
        assert record["agent_id"] == "demo"
        assert record["domain"] == "software_estimation"
        assert record["horizon"] == "2026-04-30"
        assert record["metric"] == "delivery date"
        assert record["target"] == "migration"
        assert record["evidence_refs"] == ["[1]", "https://example.test/review"]
        assert record["metadata"] == {"source": "test"}
        assert record["schema_version"] == 1
        assert record["status"] == "pending"
        assert record["verification_count"] == 0
        assert record["latest_verification"] is None
        assert record["resolved"] is False
        assert record["outcome_credit"] is None
        assert record["verifications"] == []
        assert record["due"] is False
        assert record["age_days"] == 0
        assert record["prev_hash"] == GENESIS_HASH
        assert record["record_hash"] == prediction.record_hash
    finally:
        ledger.close()


def test_chain_links_and_payload_is_canonical(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "chain.db", clock=_fixed_clock)
    try:
        first = ledger.register_prediction(statement="First forecast.", confidence=0.6)
        second = ledger.register_prediction(statement="Second forecast.", confidence=0.7)
        verification = ledger.verify_prediction(
            first.prediction_id, "confirmed", observed="Observed on time.", note="Reviewed."
        )

        assert first.record_hash == chain_hash(
            GENESIS_HASH, EVENT_PREDICTION, first.signing_payload()
        )
        assert second.prev_hash == first.record_hash
        assert second.record_hash == chain_hash(
            first.record_hash, EVENT_PREDICTION, second.signing_payload()
        )
        assert verification.prev_hash == second.record_hash
        assert verification.record_hash == chain_hash(
            second.record_hash, EVENT_VERIFICATION, verification.signing_payload()
        )

        with _raw_connection(ledger.path) as probe:
            rows = probe.execute(
                "SELECT event_type, payload_json FROM events ORDER BY seq ASC"
            ).fetchall()
        assert [row[0] for row in rows] == ["prediction", "prediction", "verification"]
        assert rows[0][1] == canonical_json(first.signing_payload())
        assert rows[2][1] == canonical_json(verification.signing_payload())
    finally:
        ledger.close()


def test_status_derivation_and_reverification(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "status.db", clock=_fixed_clock)
    try:
        prediction = ledger.register_prediction(
            statement="Latency drops by 20 percent.", confidence=0.65, horizon="2026-05-01"
        )
        pending = ledger.get_prediction(prediction.prediction_id)
        assert pending["status"] == "pending"
        assert pending["due"] is False

        first = ledger.verify_prediction(
            prediction.prediction_id, "failed", observed="Latency unchanged."
        )
        after_failure = ledger.get_prediction(prediction.prediction_id)
        assert after_failure["status"] == "failed"
        assert after_failure["resolved"] is True
        assert after_failure["outcome_credit"] == 0.0
        assert after_failure["verification_count"] == 1
        assert after_failure["latest_verification"]["verification_id"] == first.verification_id

        second = ledger.verify_prediction(
            prediction.prediction_id, "partial", note="Reclassified after the audit."
        )
        after_partial = ledger.get_prediction(prediction.prediction_id)
        assert after_partial["status"] == "partial"
        assert after_partial["outcome_credit"] == 0.5
        assert after_partial["verification_count"] == 2
        assert after_partial["latest_verification"]["verification_id"] == second.verification_id
        assert [item["outcome"] for item in after_partial["verifications"]] == [
            "failed",
            "partial",
        ]
        assert after_partial["verifications"][0]["verification_id"] == first.verification_id
        assert len({item["record_hash"] for item in after_partial["verifications"]}) == 2
        assert after_partial["resolved"] is True

        report = ledger.audit()
        assert report.ok is True
        assert report.event_count == 3
        assert report.prediction_count == 1
        assert report.verification_count == 2
    finally:
        ledger.close()


def test_void_outcome_has_no_credit(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "void.db", clock=_fixed_clock)
    try:
        prediction = ledger.register_prediction(statement="A void forecast.", confidence=0.5)
        ledger.verify_prediction(prediction.prediction_id, "void", note="Question retired.")
        record = ledger.get_prediction(prediction.prediction_id)
        assert record["status"] == "void"
        assert record["resolved"] is True
        assert record["outcome_credit"] is None
    finally:
        ledger.close()


def test_due_listing_uses_the_injected_clock(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "due.db", clock=_fixed_clock)
    try:
        overdue = ledger.register_prediction(
            statement="Overdue forecast.", confidence=0.6, horizon="2026-04-10"
        )
        today = ledger.register_prediction(
            statement="Due today forecast.", confidence=0.6, horizon="2026-04-15"
        )
        future = ledger.register_prediction(
            statement="Future forecast.", confidence=0.6, horizon="2026-04-20"
        )
        resolved = ledger.register_prediction(
            statement="Resolved forecast.", confidence=0.6, horizon="2026-04-01"
        )
        ledger.verify_prediction(resolved.prediction_id, "confirmed")

        due = ledger.list_due()
        assert [item["prediction_id"] for item in due] == [
            overdue.prediction_id,
            today.prediction_id,
        ]
        assert all(item["due"] is True for item in due)
        assert all(item["status"] == "pending" for item in due)

        assert ledger.get_prediction(future.prediction_id)["due"] is False
        assert ledger.get_prediction(resolved.prediction_id)["due"] is False

        at_early = ledger.list_due(at="2026-04-05")
        assert at_early == []
        at_late = ledger.list_due(at="2026-04-12")
        assert [item["prediction_id"] for item in at_late] == [overdue.prediction_id]
        assert at_late[0]["due"] is True
    finally:
        ledger.close()


def test_horizon_less_prediction_is_never_due(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "nohorizon.db", clock=_fixed_clock)
    try:
        prediction = ledger.register_prediction(statement="No horizon forecast.", confidence=0.5)
        assert ledger.list_due() == []
        assert ledger.get_prediction(prediction.prediction_id)["due"] is False
    finally:
        ledger.close()


def test_list_predictions_filters_and_pagination(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "list.db", clock=_fixed_clock)
    try:
        older = ledger.register_prediction(
            statement="Older alpha forecast.",
            confidence=0.7,
            agent_id="alpha",
            domain="research_analysis",
            created_at="2026-01-01T00:00:00Z",
        )
        newer = ledger.register_prediction(
            statement="Newer beta forecast.",
            confidence=0.4,
            agent_id="beta",
            domain="software_estimation",
            created_at="2026-02-01T00:00:00Z",
        )
        ledger.verify_prediction(older.prediction_id, "confirmed")

        everything = ledger.list_predictions()
        assert [item["prediction_id"] for item in everything] == [
            newer.prediction_id,
            older.prediction_id,
        ]

        confirmed = ledger.list_predictions(status="confirmed")
        assert [item["prediction_id"] for item in confirmed] == [older.prediction_id]
        pending = ledger.list_predictions(status="pending")
        assert [item["prediction_id"] for item in pending] == [newer.prediction_id]
        assert ledger.list_predictions(status="all") == everything
        assert [item["prediction_id"] for item in ledger.list_predictions(agent_id="beta")] == [
            newer.prediction_id
        ]
        assert [
            item["prediction_id"]
            for item in ledger.list_predictions(domain="research_analysis")
        ] == [older.prediction_id]
        assert ledger.list_predictions(limit=0) == []
        assert len(ledger.list_predictions(limit=1)) == 1
        assert [item["prediction_id"] for item in ledger.list_predictions(limit=5, offset=1)] == [
            older.prediction_id
        ]
        assert ledger.list_predictions(offset=5) == []

        with pytest.raises(LedgerValidationError):
            ledger.list_predictions(status="unknown")
        with pytest.raises(LedgerValidationError):
            ledger.list_predictions(limit=-1)
        with pytest.raises(LedgerValidationError):
            ledger.list_predictions(offset=-2)
    finally:
        ledger.close()


def test_due_only_filter(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "dueonly.db", clock=_fixed_clock)
    try:
        due = ledger.register_prediction(
            statement="Due forecast.", confidence=0.5, horizon="2026-04-01"
        )
        ledger.register_prediction(
            statement="Future forecast.", confidence=0.5, horizon="2026-06-01"
        )
        only_due = ledger.list_predictions(due_only=True)
        assert [item["prediction_id"] for item in only_due] == [due.prediction_id]
    finally:
        ledger.close()


def test_counts(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "counts.db", clock=_fixed_clock)
    try:
        empty = ledger.counts()
        assert empty == {
            "events": 0,
            "predictions": 0,
            "verifications": 0,
            "pending": 0,
            "confirmed": 0,
            "failed": 0,
            "partial": 0,
            "void": 0,
            "resolved": 0,
            "due": 0,
        }

        first = ledger.register_prediction(
            statement="First forecast.", confidence=0.6, horizon="2026-04-01"
        )
        second = ledger.register_prediction(statement="Second forecast.", confidence=0.6)
        third = ledger.register_prediction(statement="Third forecast.", confidence=0.6)
        ledger.verify_prediction(first.prediction_id, "confirmed")
        ledger.verify_prediction(second.prediction_id, "failed")
        ledger.verify_prediction(second.prediction_id, "partial")

        counts = ledger.counts()
        assert counts["events"] == 6
        assert counts["predictions"] == 3
        assert counts["verifications"] == 3
        assert counts["confirmed"] == 1
        assert counts["partial"] == 1
        assert counts["failed"] == 0
        assert counts["void"] == 0
        assert counts["pending"] == 1
        assert counts["resolved"] == 2
        assert ledger.get_prediction(third.prediction_id)["status"] == "pending"
    finally:
        ledger.close()


def test_get_prediction_unknown_returns_none(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "unknown.db")
    try:
        assert ledger.get_prediction("pred_missing") is None
        with pytest.raises(LedgerError):
            ledger.verify_prediction("pred_missing", "confirmed")
    finally:
        ledger.close()


def test_audit_of_empty_ledger(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "empty.db", clock=_fixed_clock)
    try:
        report = ledger.audit()
        assert report.ok is True
        assert report.event_count == 0
        assert report.prediction_count == 0
        assert report.verification_count == 0
        assert report.head_hash == GENESIS_HASH
        assert report.first_broken_seq is None
        assert report.errors == []
    finally:
        ledger.close()


def test_audit_head_hash_matches_last_event(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "head.db", clock=_fixed_clock)
    try:
        ledger.register_prediction(statement="First forecast.", confidence=0.6)
        last = ledger.verify_prediction(
            ledger.list_predictions()[0]["prediction_id"], "confirmed"
        )
        report = ledger.audit()
        assert report.ok is True
        assert report.head_hash == last.record_hash
        assert report.first_broken_seq is None
    finally:
        ledger.close()


def test_sql_update_and_delete_are_rejected_by_triggers(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "triggers.db", clock=_fixed_clock)
    try:
        prediction = ledger.register_prediction(statement="Guard test.", confidence=0.5)
        with _raw_connection(ledger.path) as probe:
            trigger_names = {
                row[0]
                for row in probe.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'trigger'"
                )
            }
            assert {"events_no_update", "events_no_delete"} <= trigger_names

            with pytest.raises(sqlite3.DatabaseError) as update_error:
                probe.execute("UPDATE events SET payload_json = '{}' WHERE seq = 1")
            assert "append-only" in str(update_error.value).lower()

            with pytest.raises(sqlite3.DatabaseError) as delete_error:
                probe.execute("DELETE FROM events WHERE seq = 1")
            assert "append-only" in str(delete_error.value).lower()

        record = ledger.get_prediction(prediction.prediction_id)
        assert record is not None
        assert record["statement"] == "Guard test."
        assert ledger.audit().ok is True
    finally:
        ledger.close()


def test_tampering_payload_is_detected_after_dropping_triggers(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "tamper-payload.db", clock=_fixed_clock)
    try:
        first = ledger.register_prediction(statement="First forecast.", confidence=0.6)
        ledger.register_prediction(statement="Second forecast.", confidence=0.7)
        ledger.verify_prediction(first.prediction_id, "confirmed")
        assert ledger.audit().ok is True

        with _raw_connection(ledger.path) as probe:
            probe.execute("DROP TRIGGER events_no_update")
            probe.execute(
                "UPDATE events SET payload_json = ? WHERE seq = 2",
                (canonical_json({"statement": "rewritten after the fact"}),),
            )

        report = ledger.audit()
        assert report.ok is False
        assert report.first_broken_seq == 2
        assert report.event_count == 3
        assert report.prediction_count == 2
        assert report.verification_count == 1
        assert any("record_hash" in error for error in report.errors)
        assert any("event 2" in error for error in report.errors)
    finally:
        ledger.close()


def test_tampering_prev_hash_is_detected(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "tamper-link.db", clock=_fixed_clock)
    try:
        ledger.register_prediction(statement="First forecast.", confidence=0.6)
        ledger.register_prediction(statement="Second forecast.", confidence=0.7)
        ledger.register_prediction(statement="Third forecast.", confidence=0.8)

        with _raw_connection(ledger.path) as probe:
            probe.execute("DROP TRIGGER events_no_update")
            probe.execute("UPDATE events SET prev_hash = ? WHERE seq = 3", ("f" * 64,))

        report = ledger.audit()
        assert report.ok is False
        assert report.first_broken_seq == 3
        assert any("prev_hash" in error for error in report.errors)
    finally:
        ledger.close()


def test_deleting_an_event_is_detected_as_a_chain_break(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "tamper-delete.db", clock=_fixed_clock)
    try:
        ledger.register_prediction(statement="First forecast.", confidence=0.6)
        ledger.register_prediction(statement="Second forecast.", confidence=0.7)
        ledger.register_prediction(statement="Third forecast.", confidence=0.8)

        with _raw_connection(ledger.path) as probe:
            probe.execute("DROP TRIGGER events_no_delete")
            probe.execute("DELETE FROM events WHERE seq = 2")

        report = ledger.audit()
        assert report.ok is False
        assert report.first_broken_seq == 3
        assert report.event_count == 2
    finally:
        ledger.close()


def test_audit_never_raises_on_corruption(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "corrupt.db", clock=_fixed_clock)
    try:
        ledger.register_prediction(statement="First forecast.", confidence=0.6)
        with _raw_connection(ledger.path) as probe:
            probe.execute("DROP TRIGGER events_no_update")
            probe.execute("UPDATE events SET payload_json = 'not json' WHERE seq = 1")
        report = ledger.audit()
        assert report.ok is False
        assert report.first_broken_seq == 1
        assert any("not valid JSON" in error for error in report.errors)

        with _raw_connection(ledger.path) as probe:
            probe.execute("DROP TABLE events")
        dropped = ledger.audit()
        assert dropped.ok is False
        assert dropped.errors
        assert dropped.first_broken_seq is None
    finally:
        ledger.close()


def test_export_jsonl(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "export.db", clock=_fixed_clock)
    try:
        prediction = ledger.register_prediction(
            statement="Export forecast.", confidence=0.65, horizon="2026-05-01"
        )
        verification = ledger.verify_prediction(
            prediction.prediction_id, "partial", observed="Half of the target.", note="Mid-year."
        )
        target = tmp_path / "events.jsonl"
        count = ledger.export_jsonl(target)
        assert count == 2

        lines = target.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        records = [json.loads(line) for line in lines]
        assert [record["seq"] for record in records] == [1, 2]
        assert [record["event_type"] for record in records] == [
            "prediction",
            "verification",
        ]
        for record in records:
            assert set(record) == {
                "seq",
                "event_type",
                "event_id",
                "prediction_id",
                "prev_hash",
                "record_hash",
                "payload",
            }
        assert records[0]["event_id"] == prediction.prediction_id
        assert records[0]["payload"] == prediction.signing_payload()
        assert records[1]["event_id"] == verification.verification_id
        assert records[1]["payload"] == verification.signing_payload()
        assert records[1]["prev_hash"] == records[0]["record_hash"]
    finally:
        ledger.close()


def test_export_of_empty_ledger_returns_zero(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "empty-export.db")
    try:
        target = tmp_path / "empty.jsonl"
        assert ledger.export_jsonl(target) == 0
        assert target.read_text(encoding="utf-8") == ""
    finally:
        ledger.close()


def test_wal_journal_mode_on_file_database(tmp_path: Path) -> None:
    path = tmp_path / "wal.db"
    ledger = Ledger(path, clock=_fixed_clock)
    try:
        assert ledger.path == str(path.resolve())
        with _raw_connection(path) as probe:
            mode = probe.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"
    finally:
        ledger.close()


def test_in_memory_ledger(tmp_path: Path) -> None:
    ledger = Ledger()
    try:
        assert ledger.path == ":memory:"
        prediction = ledger.register_prediction(
            statement="In-memory forecast.", confidence=0.55, horizon="2026-06-01"
        )
        ledger.verify_prediction(prediction.prediction_id, "confirmed")
        record = ledger.get_prediction(prediction.prediction_id)
        assert record is not None
        assert record["status"] == "confirmed"
        assert ledger.counts()["events"] == 2
        assert ledger.audit().ok is True
    finally:
        ledger.close()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"statement": "", "confidence": 0.5},
        {"statement": "   ", "confidence": 0.5},
        {"statement": 42, "confidence": 0.5},
        {"statement": "ok", "confidence": -0.01},
        {"statement": "ok", "confidence": 1.01},
        {"statement": "ok", "confidence": float("nan")},
        {"statement": "ok", "confidence": "not-a-number"},
        {"statement": "ok", "confidence": 0.5, "horizon": "2026/04/30"},
        {"statement": "ok", "confidence": 0.5, "horizon": "2026-02-31"},
        {"statement": "ok", "confidence": 0.5, "horizon": "next quarter"},
        {"statement": "ok", "confidence": 0.5, "agent_id": ""},
        {"statement": "ok", "confidence": 0.5, "domain": "   "},
        {"statement": "ok", "confidence": 0.5, "prediction_id": ""},
        {"statement": "ok", "confidence": 0.5, "created_at": "not-a-date"},
        {"statement": "ok", "confidence": 0.5, "metadata": {"nested": object()}},
        {"statement": "ok", "confidence": 0.5, "metadata": ["not", "a", "mapping"]},
        {"statement": "ok", "confidence": 0.5, "evidence_refs": [1, 2, 3]},
        {"statement": "ok", "confidence": 0.5, "evidence_refs": "single string"},
    ],
)
def test_invalid_registration_inputs_are_rejected(
    tmp_path: Path, kwargs: dict
) -> None:
    ledger = Ledger(tmp_path / "invalid.db")
    try:
        with pytest.raises(LedgerError):
            ledger.register_prediction(**kwargs)
        assert ledger.counts()["events"] == 0
        assert ledger.audit().ok is True
    finally:
        ledger.close()


def test_invalid_verification_inputs_are_rejected(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "invalid-verify.db", clock=_fixed_clock)
    try:
        prediction = ledger.register_prediction(statement="Valid forecast.", confidence=0.5)
        with pytest.raises(LedgerError):
            ledger.verify_prediction(prediction.prediction_id, "maybe")
        with pytest.raises(LedgerError):
            ledger.verify_prediction(prediction.prediction_id, "")
        with pytest.raises(LedgerError):
            ledger.verify_prediction(prediction.prediction_id, "confirmed", observed=17)
        with pytest.raises(LedgerError):
            ledger.verify_prediction(prediction.prediction_id, "confirmed", verified_at="soon")
        with pytest.raises(LedgerError):
            ledger.verify_prediction("", "confirmed")
        assert ledger.counts()["verifications"] == 0
        assert ledger.audit().ok is True
    finally:
        ledger.close()


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "duplicates.db", clock=_fixed_clock)
    try:
        prediction = ledger.register_prediction(
            statement="Fixed identifier forecast.",
            confidence=0.5,
            prediction_id="pred_fixed",
        )
        with pytest.raises(LedgerError):
            ledger.register_prediction(
                statement="Clashing forecast.",
                confidence=0.5,
                prediction_id="pred_fixed",
            )
        ledger.verify_prediction(
            prediction.prediction_id, "confirmed", verification_id="ver_fixed"
        )
        with pytest.raises(LedgerError):
            ledger.verify_prediction(
                prediction.prediction_id, "failed", verification_id="ver_fixed"
            )
        assert ledger.counts()["predictions"] == 1
        assert ledger.counts()["verifications"] == 1
    finally:
        ledger.close()


def test_clock_injection_and_backdating(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "clock.db", clock=_fixed_clock)
    try:
        current = ledger.register_prediction(statement="Clock forecast.", confidence=0.5)
        assert current.created_at == "2026-04-15T12:00:00Z"
        backdated = ledger.register_prediction(
            statement="Backdated forecast.",
            confidence=0.5,
            created_at="2025-12-01T00:00:00+00:00",
        )
        assert backdated.created_at == "2025-12-01T00:00:00Z"
        record = ledger.get_prediction(backdated.prediction_id)
        assert record is not None
        assert record["age_days"] == 135

        verification = ledger.verify_prediction(current.prediction_id, "confirmed")
        assert verification.verified_at == "2026-04-15T12:00:00Z"
        explicit = ledger.verify_prediction(
            current.prediction_id, "partial", verified_at="2026-02-01T00:00:00Z"
        )
        assert explicit.verified_at == "2026-02-01T00:00:00Z"
        assert ledger.get_prediction(current.prediction_id)["status"] == "partial"
    finally:
        ledger.close()


def test_close_is_idempotent_and_blocks_further_appends(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "close.db")
    ledger.register_prediction(statement="Closing forecast.", confidence=0.5)
    ledger.close()
    ledger.close()
    with pytest.raises(LedgerError):
        ledger.register_prediction(statement="Too late.", confidence=0.5)
    report = ledger.audit()
    assert report.ok is False
    assert report.errors


def test_concurrent_registration_produces_a_valid_chain(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "threads.db", clock=_fixed_clock)
    failures: list[BaseException] = []

    def worker(worker_id: int) -> None:
        try:
            for index in range(5):
                ledger.register_prediction(
                    statement=f"Worker {worker_id} forecast {index}.",
                    confidence=0.5,
                )
        except BaseException as exc:  # pragma: no cover - failure path
            failures.append(exc)

    try:
        threads = [threading.Thread(target=worker, args=(index,)) for index in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert failures == []
        assert ledger.counts()["predictions"] == 20
        report = ledger.audit()
        assert report.ok is True
        assert report.event_count == 20
        assert report.prediction_count == 20
        records = ledger.list_predictions()
        assert len(records) == 20
        assert len({record["prediction_id"] for record in records}) == 20
        assert len({record["record_hash"] for record in records}) == 20
    finally:
        ledger.close()


def test_two_connections_share_one_global_chain(tmp_path: Path) -> None:
    path = tmp_path / "shared.db"
    first = Ledger(path, clock=_fixed_clock)
    second = Ledger(path, clock=_fixed_clock)
    try:
        from_first = first.register_prediction(
            statement="Written by the first connection.", confidence=0.6
        )
        from_second = second.register_prediction(
            statement="Written by the second connection.", confidence=0.7
        )
        first.verify_prediction(from_second.prediction_id, "confirmed")

        assert from_second.prev_hash == from_first.record_hash
        report = first.audit()
        assert report.ok is True
        assert report.event_count == 3
        assert report.head_hash == second.audit().head_hash
        assert second.get_prediction(from_first.prediction_id) is not None
        assert first.counts()["predictions"] == 2
    finally:
        first.close()
        second.close()


def test_context_manager_closes_the_ledger(tmp_path: Path) -> None:
    with Ledger(tmp_path / "context.db") as ledger:
        ledger.register_prediction(statement="Context forecast.", confidence=0.5)
        assert ledger.counts()["predictions"] == 1
    with pytest.raises(LedgerError):
        ledger.register_prediction(statement="Closed.", confidence=0.5)


def test_prediction_dataclass_reconstruction_matches_stored_payload(
    tmp_path: Path,
) -> None:
    ledger = Ledger(tmp_path / "reconstruct.db", clock=_fixed_clock)
    try:
        stored = ledger.register_prediction(
            statement="Reconstruction forecast.",
            confidence=0.42,
            horizon="2026-12-31",
            metadata={"tag": "reconstruct"},
        )
        record = ledger.get_prediction(stored.prediction_id)
        rebuilt = Prediction(
            prediction_id=record["prediction_id"],
            agent_id=record["agent_id"],
            domain=record["domain"],
            statement=record["statement"],
            confidence=record["confidence"],
            created_at=record["created_at"],
            prev_hash=record["prev_hash"],
            record_hash=record["record_hash"],
            horizon=record["horizon"],
            metric=record["metric"],
            target=record["target"],
            evidence_refs=record["evidence_refs"],
            metadata=record["metadata"],
            schema_version=record["schema_version"],
        )
        assert rebuilt.signing_payload() == stored.signing_payload()
        assert rebuilt.to_dict() == stored.to_dict()
    finally:
        ledger.close()


# ----------------------------------------------------------------------
# projection tables: derived cache over the event log
# ----------------------------------------------------------------------
def test_projection_rows_match_events_after_mixed_operations(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "projection.db", clock=_fixed_clock)
    try:
        first = ledger.register_prediction(
            statement="First projected forecast.",
            confidence=0.7,
            horizon="2026-05-01",
            agent_id="alpha",
            domain="research_analysis",
            evidence_refs=["[1]"],
            metadata={"tag": "one"},
        )
        second = ledger.register_prediction(
            statement="Second projected forecast.", confidence=0.4, agent_id="beta"
        )
        ledger.verify_prediction(
            first.prediction_id, "failed", observed="late", note="first pass"
        )
        ledger.verify_prediction(
            first.prediction_id, "partial", observed="half", note="second pass"
        )
        ledger.verify_prediction(second.prediction_id, "void", note="retired")

        with _raw_connection(ledger.path) as probe:
            probe.row_factory = sqlite3.Row
            prediction_rows = [
                dict(row)
                for row in probe.execute(
                    "SELECT * FROM predictions_projection ORDER BY seq ASC"
                )
            ]
            verification_rows = [
                dict(row)
                for row in probe.execute(
                    "SELECT * FROM verifications_projection ORDER BY seq ASC"
                )
            ]
            index_names = {
                row[0]
                for row in probe.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'index'"
                )
            }

        assert len(prediction_rows) == 2
        assert len(verification_rows) == 3
        assert {
            "idx_predictions_projection_agent_domain",
            "idx_predictions_projection_horizon",
            "idx_verifications_projection_prediction",
        } <= index_names

        projected = prediction_rows[0]
        assert projected["seq"] == 1
        assert projected["prediction_id"] == first.prediction_id
        assert projected["statement"] == "First projected forecast."
        assert projected["confidence"] == 0.7
        assert projected["horizon"] == "2026-05-01"
        assert projected["agent_id"] == "alpha"
        assert projected["domain"] == "research_analysis"
        assert projected["prev_hash"] == GENESIS_HASH
        assert projected["record_hash"] == first.record_hash
        assert json.loads(projected["evidence_refs_json"]) == ["[1]"]
        assert json.loads(projected["metadata_json"]) == {"tag": "one"}
        assert [row["outcome"] for row in verification_rows] == [
            "failed",
            "partial",
            "void",
        ]
        assert [row["prediction_id"] for row in verification_rows] == [
            first.prediction_id,
            first.prediction_id,
            second.prediction_id,
        ]

        assert ledger.audit().ok is True
        assert ledger.rebuild_projections() == ledger.counts()["events"] == 5
        assert ledger.audit().ok is True
    finally:
        ledger.close()


def test_reads_use_projections_not_the_event_log(tmp_path: Path, monkeypatch) -> None:
    ledger = Ledger(tmp_path / "no-scan.db", clock=_fixed_clock)
    try:
        prediction = ledger.register_prediction(
            statement="Projected read forecast.",
            confidence=0.8,
            horizon="2026-04-01",
        )
        ledger.verify_prediction(prediction.prediction_id, "confirmed")

        def explode() -> None:
            raise AssertionError("reads must not load the event log")

        monkeypatch.setattr(ledger, "_load_events", explode)

        record = ledger.get_prediction(prediction.prediction_id)
        assert record is not None
        assert record["status"] == "confirmed"
        assert set(record) == RECORD_KEYS
        assert [
            item["prediction_id"] for item in ledger.list_predictions()
        ] == [prediction.prediction_id]
        assert ledger.list_predictions(status="confirmed")[0]["status"] == "confirmed"
        assert ledger.list_due() == []
        counts = ledger.counts()
        assert counts["events"] == 2
        assert counts["predictions"] == 1
        assert counts["verifications"] == 1
        assert counts["confirmed"] == 1
        assert counts["pending"] == 0
    finally:
        ledger.close()


def test_projection_tables_are_rebuilt_on_open(tmp_path: Path) -> None:
    path = tmp_path / "migrate.db"
    ledger = Ledger(path, clock=_fixed_clock)
    prediction = ledger.register_prediction(
        statement="Migration forecast.", confidence=0.6, horizon="2026-05-01"
    )
    ledger.verify_prediction(
        prediction.prediction_id, "confirmed", observed="on time", note="reviewed"
    )
    ledger.close()

    with _raw_connection(path) as probe:
        probe.execute("DROP TABLE predictions_projection")
        probe.execute("DROP TABLE verifications_projection")

    reopened = Ledger(path, clock=_fixed_clock)
    try:
        assert reopened.projection_rebuilt is True
        assert reopened.projection_error is None
        record = reopened.get_prediction(prediction.prediction_id)
        assert record is not None
        assert record["status"] == "confirmed"
        assert record["verification_count"] == 1
        assert reopened.counts()["verifications"] == 1
        assert reopened.list_predictions()[0]["statement"] == "Migration forecast."
        assert reopened.audit().ok is True
    finally:
        reopened.close()

    clean = Ledger(path, clock=_fixed_clock)
    try:
        assert clean.projection_rebuilt is False
        assert clean.projection_error is None
        assert clean.audit().ok is True
    finally:
        clean.close()


def test_audit_detects_projection_drift_and_rebuild_repairs(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "drift.db", clock=_fixed_clock)
    try:
        prediction = ledger.register_prediction(
            statement="Drift forecast.", confidence=0.5
        )
        ledger.verify_prediction(prediction.prediction_id, "confirmed", note="ok")
        assert ledger.audit().ok is True

        with _raw_connection(ledger.path) as probe:
            probe.execute(
                "UPDATE predictions_projection SET statement = ? WHERE prediction_id = ?",
                ("rewritten after the fact", prediction.prediction_id),
            )
            probe.execute(
                "UPDATE verifications_projection SET outcome = 'failed' "
                "WHERE prediction_id = ?",
                (prediction.prediction_id,),
            )

        drifted = ledger.audit()
        assert drifted.ok is False
        projection_errors = [
            error for error in drifted.errors if error.startswith("projection:")
        ]
        assert projection_errors
        assert any("statement" in error for error in projection_errors)
        assert any("outcome" in error for error in projection_errors)
        # The chain itself is untouched, so the first broken seq stays None.
        assert drifted.first_broken_seq is None

        with _raw_connection(ledger.path) as probe:
            probe.execute(
                "DELETE FROM verifications_projection WHERE prediction_id = ?",
                (prediction.prediction_id,),
            )

        missing = ledger.audit()
        assert missing.ok is False
        assert any(
            "has no verifications_projection row" in error
            for error in missing.errors
        )
        assert ledger.counts()["confirmed"] == 0

        assert ledger.rebuild_projections() == 2
        assert ledger.projection_rebuilt is True
        repaired = ledger.audit()
        assert repaired.ok is True
        assert repaired.errors == []
        record = ledger.get_prediction(prediction.prediction_id)
        assert record is not None
        assert record["statement"] == "Drift forecast."
        assert record["status"] == "confirmed"
        assert ledger.counts()["confirmed"] == 1
    finally:
        ledger.close()


def test_projection_failure_rolls_back_the_event(tmp_path: Path, monkeypatch) -> None:
    ledger = Ledger(tmp_path / "rollback.db", clock=_fixed_clock)
    try:
        def explode(*args, **kwargs) -> None:
            raise RuntimeError("projection write failed")

        monkeypatch.setattr(ledger, "_insert_projection", explode)
        with pytest.raises(RuntimeError):
            ledger.register_prediction(
                statement="Rolled back forecast.", confidence=0.5
            )

        assert ledger.counts()["events"] == 0
        assert ledger.counts()["predictions"] == 0
        assert ledger.audit().ok is True

        monkeypatch.undo()
        prediction = ledger.register_prediction(
            statement="Second attempt.", confidence=0.5
        )
        assert ledger.get_prediction(prediction.prediction_id) is not None
        assert ledger.counts()["predictions"] == 1
    finally:
        ledger.close()


# ----------------------------------------------------------------------
# external anchor files
# ----------------------------------------------------------------------
def test_build_anchor_roundtrip(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "anchor.db", clock=_fixed_clock)
    try:
        first = ledger.register_prediction(
            statement="Anchored forecast.", confidence=0.7, horizon="2026-05-01"
        )
        second = ledger.register_prediction(
            statement="Second anchored forecast.", confidence=0.5
        )
        ledger.verify_prediction(
            first.prediction_id, "failed", observed="late", note="first review"
        )
        ledger.verify_prediction(
            first.prediction_id, "partial", observed="half", note="second review"
        )
        ledger.verify_prediction(second.prediction_id, "confirmed")

        directory = tmp_path / "anchor"
        anchor = build_anchor(ledger, directory)
        export_path = directory / "ledger.jsonl"
        anchor_path = directory / "anchor.json"
        assert export_path.is_file()
        assert anchor_path.is_file()

        assert anchor["schema_version"] == 1
        assert anchor["event_count"] == 5
        assert anchor["prediction_count"] == 2
        assert anchor["verification_count"] == 3
        assert anchor["genesis_hash"] == GENESIS_HASH
        assert anchor["head_hash"] == ledger.audit().head_hash
        assert anchor["export_file"] == "ledger.jsonl"
        assert anchor["export_bytes"] == export_path.stat().st_size
        assert len(anchor["export_sha256"]) == 64
        assert isinstance(anchor["chain_algorithm"], str)
        assert anchor["chain_algorithm"]
        assert anchor["created_at"].endswith("Z")

        loaded = json.loads(anchor_path.read_text(encoding="utf-8"))
        assert loaded == anchor

        result = verify_anchor(anchor_path, export_path)
        assert result["ok"] is True
        assert result["errors"] == []
        assert result["event_count"] == 5
        assert result["prediction_count"] == 2
        assert result["verification_count"] == 3
        assert result["head_hash"] == anchor["head_hash"]
        assert result["export_sha256"] == anchor["export_sha256"]
    finally:
        ledger.close()


def test_anchor_detects_payload_tamper(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "anchor-payload.db", clock=_fixed_clock)
    try:
        ledger.register_prediction(statement="First anchored forecast.", confidence=0.6)
        ledger.register_prediction(statement="Second anchored forecast.", confidence=0.7)
        directory = tmp_path / "anchor-payload"
        build_anchor(ledger, directory)
        export_path = directory / "ledger.jsonl"

        lines = export_path.read_text(encoding="utf-8").splitlines()
        record = json.loads(lines[1])
        record["payload"]["statement"] = "rewritten after the fact"
        lines[1] = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        export_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        result = verify_anchor(directory / "anchor.json", export_path)
        assert result["ok"] is False
        assert any("record_hash" in error for error in result["errors"])
        assert any("sha256" in error for error in result["errors"])
    finally:
        ledger.close()


def test_anchor_detects_head_tamper(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "anchor-head.db", clock=_fixed_clock)
    try:
        ledger.register_prediction(statement="Anchored forecast.", confidence=0.6)
        directory = tmp_path / "anchor-head"
        build_anchor(ledger, directory)
        anchor_path = directory / "anchor.json"

        anchor_doc = json.loads(anchor_path.read_text(encoding="utf-8"))
        anchor_doc["head_hash"] = "f" * 64
        anchor_path.write_text(
            json.dumps(anchor_doc, sort_keys=True), encoding="utf-8"
        )

        result = verify_anchor(anchor_path, directory / "ledger.jsonl")
        assert result["ok"] is False
        assert any("head_hash" in error for error in result["errors"])
    finally:
        ledger.close()


def test_anchor_detects_record_hash_tamper(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "anchor-hash.db", clock=_fixed_clock)
    try:
        ledger.register_prediction(statement="First anchored forecast.", confidence=0.6)
        ledger.register_prediction(statement="Second anchored forecast.", confidence=0.7)
        directory = tmp_path / "anchor-hash"
        build_anchor(ledger, directory)
        export_path = directory / "ledger.jsonl"

        lines = export_path.read_text(encoding="utf-8").splitlines()
        record = json.loads(lines[0])
        record["record_hash"] = "0" * 64
        lines[0] = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        export_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        result = verify_anchor(directory / "anchor.json", export_path)
        assert result["ok"] is False
        assert any(
            "record_hash does not match the payload" in error
            for error in result["errors"]
        )
        # The following event no longer links to the tampered hash either.
        assert any("prev_hash" in error for error in result["errors"])
    finally:
        ledger.close()


def test_anchor_detects_out_of_order_export(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "anchor-order.db", clock=_fixed_clock)
    try:
        ledger.register_prediction(statement="First anchored forecast.", confidence=0.6)
        ledger.register_prediction(statement="Second anchored forecast.", confidence=0.7)
        directory = tmp_path / "anchor-order"
        build_anchor(ledger, directory)
        export_path = directory / "ledger.jsonl"

        lines = export_path.read_text(encoding="utf-8").splitlines()
        lines[0], lines[1] = lines[1], lines[0]
        export_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        result = verify_anchor(directory / "anchor.json", export_path)
        assert result["ok"] is False
        assert any("genesis" in error for error in result["errors"])
        assert any("out of sequence order" in error for error in result["errors"])
    finally:
        ledger.close()


def test_anchor_detects_export_byte_tamper(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "anchor-bytes.db", clock=_fixed_clock)
    try:
        ledger.register_prediction(statement="Anchored forecast.", confidence=0.6)
        directory = tmp_path / "anchor-bytes"
        build_anchor(ledger, directory)
        export_path = directory / "ledger.jsonl"

        export_path.write_bytes(export_path.read_bytes() + b"\n")
        result = verify_anchor(directory / "anchor.json", export_path)
        assert result["ok"] is False
        assert any("sha256" in error for error in result["errors"])
    finally:
        ledger.close()


def test_anchor_missing_files_reports_errors(tmp_path: Path) -> None:
    result = verify_anchor(
        tmp_path / "missing-anchor.json", tmp_path / "missing-export.jsonl"
    )
    assert result["ok"] is False
    assert any("anchor file not found" in error for error in result["errors"])
    assert any("export file not found" in error for error in result["errors"])
    assert result["head_hash"] is None
    assert result["export_sha256"] is None
    assert result["event_count"] == 0


def test_anchor_empty_ledger_is_valid(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "anchor-empty.db")
    try:
        directory = tmp_path / "anchor-empty"
        anchor = build_anchor(ledger, directory)
        assert anchor["event_count"] == 0
        assert anchor["prediction_count"] == 0
        assert anchor["verification_count"] == 0
        assert anchor["head_hash"] == GENESIS_HASH
        assert anchor["export_bytes"] == 0
        assert anchor["export_sha256"] == hashlib.sha256(b"").hexdigest()

        result = verify_anchor(directory / "anchor.json", directory / "ledger.jsonl")
        assert result["ok"] is True
        assert result["errors"] == []
        assert result["event_count"] == 0
        assert result["head_hash"] == GENESIS_HASH
    finally:
        ledger.close()


def test_anchor_json_is_deterministic_except_created_at(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "anchor-deterministic.db", clock=_fixed_clock)
    try:
        ledger.register_prediction(statement="Deterministic forecast.", confidence=0.6)
        directory = tmp_path / "anchor-deterministic"
        first = build_anchor(ledger, directory)
        first_bytes = (directory / "ledger.jsonl").read_bytes()
        first_document = json.loads(
            (directory / "anchor.json").read_text(encoding="utf-8")
        )

        second = build_anchor(ledger, directory)
        second_bytes = (directory / "ledger.jsonl").read_bytes()
        second_document = json.loads(
            (directory / "anchor.json").read_text(encoding="utf-8")
        )

        assert first_bytes == second_bytes
        first_without_time = {
            key: value for key, value in first.items() if key != "created_at"
        }
        second_without_time = {
            key: value for key, value in second.items() if key != "created_at"
        }
        assert first_without_time == second_without_time
        first_document.pop("created_at")
        second_document.pop("created_at")
        assert first_document == second_document
        assert verify_anchor(directory / "anchor.json", directory / "ledger.jsonl")[
            "ok"
        ] is True
    finally:
        ledger.close()


def test_build_anchor_requires_a_ledger(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        build_anchor(object(), tmp_path / "anchor-type")
