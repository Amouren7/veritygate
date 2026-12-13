"""Append-only SQLite prediction ledger with a global hash chain.

The ledger is the durable memory of VerityGate: every registered prediction and
every verification is an immutable event appended to one SQLite table whose rows
are linked by :func:`veritygate.models.chain_hash`. Two independent layers
protect that history:

1. the public API exposes no mutation method, and
2. SQLite triggers abort any ``UPDATE`` or ``DELETE`` on the ``events`` table.

:meth:`Ledger.audit` recomputes every payload hash and every ``prev_hash`` link
from what is actually stored, so a database edited after dropping the triggers
is still detected and reported with the first broken sequence number.

Predictions and verifications are reconstructed from the event log rather than
from mutable rows: re-verifying a prediction appends a second verification event
and only the latest one defines the current status, while the earlier
verification stays in the audit trail.

Reads are served from two derived projection tables
(``predictions_projection`` and ``verifications_projection``) so listing the
ledger never has to decode and replay the whole event log in Python. The
projections are a pure cache: ``events`` stays the single source of truth, the
hash chain is computed only from event rows, and the projection tables are
deliberately mutable so they can be rebuilt. Every append writes the event and
the projection row in one transaction; :meth:`Ledger.audit` verifies that the
two agree, and :meth:`Ledger.rebuild_projections` repairs drift.

The connection is shared by the FastAPI server, so every statement is guarded by
a re-entrant lock and the SQLite connection is opened with
``check_same_thread=False`` and a 5 second busy timeout.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from collections.abc import Callable, Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from veritygate.errors import LedgerError, ValidationError
from veritygate.models import (
    EVENT_PREDICTION,
    EVENT_VERIFICATION,
    GENESIS_HASH,
    SCHEMA_VERSION,
    AuditReport,
    Outcome,
    Prediction,
    Verification,
    canonical_json,
    chain_hash,
    new_id,
    outcome_credit,
    parse_iso,
    to_iso,
    utc_now,
    validate_confidence,
)

__all__ = ["Ledger", "LedgerValidationError"]

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_STATUSES = ("pending", "confirmed", "failed", "partial", "void")

_SELECT_EVENTS = (
    "SELECT seq, event_id, event_type, prediction_id, payload_json, "
    "prev_hash, record_hash, created_at FROM events ORDER BY seq ASC"
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    event_type TEXT NOT NULL,
    prediction_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    record_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_prediction_id ON events(prediction_id);
CREATE INDEX IF NOT EXISTS idx_events_event_type ON events(event_type);

CREATE TRIGGER IF NOT EXISTS events_no_update
BEFORE UPDATE ON events
BEGIN
    SELECT RAISE(ABORT, 'veritygate ledger is append-only: UPDATE on events is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS events_no_delete
BEFORE DELETE ON events
BEGIN
    SELECT RAISE(ABORT, 'veritygate ledger is append-only: DELETE on events is forbidden');
END;

CREATE TABLE IF NOT EXISTS predictions_projection (
    prediction_id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL UNIQUE,
    agent_id TEXT NOT NULL,
    domain TEXT NOT NULL,
    statement TEXT NOT NULL,
    confidence REAL NOT NULL,
    horizon TEXT NOT NULL DEFAULT '',
    metric TEXT NOT NULL DEFAULT '',
    target TEXT NOT NULL DEFAULT '',
    evidence_refs_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    record_hash TEXT NOT NULL,
    schema_version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS verifications_projection (
    verification_id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL UNIQUE,
    prediction_id TEXT NOT NULL,
    outcome TEXT NOT NULL,
    observed TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    verified_at TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    record_hash TEXT NOT NULL,
    schema_version INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_projection_agent_domain
    ON predictions_projection(agent_id, domain);
CREATE INDEX IF NOT EXISTS idx_predictions_projection_horizon
    ON predictions_projection(horizon);
CREATE INDEX IF NOT EXISTS idx_verifications_projection_prediction
    ON verifications_projection(prediction_id);
"""


class LedgerValidationError(LedgerError, ValidationError):
    """A ledger operation received an input that failed validation.

    The class inherits from both :class:`~veritygate.errors.LedgerError` and
    :class:`~veritygate.errors.ValidationError`, so callers can catch either the
    ledger family or the user-input family without losing information. This also
    lets the HTTP layer distinguish a bad request from a corrupted ledger.
    """


def _require_text(value: Any, field: str) -> str:
    """Return a stripped non-empty string or raise ``LedgerValidationError``."""
    if not isinstance(value, str):
        raise LedgerValidationError(f"{field} must be a string, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise LedgerValidationError(f"{field} must not be empty")
    return text


def _optional_text(value: Any, field: str) -> str:
    """Return a stripped string, mapping ``None`` to the empty string."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise LedgerValidationError(f"{field} must be a string, got {type(value).__name__}")
    return value.strip()


def _require_confidence(value: Any) -> float:
    """Validate a probability in ``[0, 1]`` with the shared model helper."""
    try:
        return validate_confidence(value)
    except ValueError as exc:
        raise LedgerValidationError(str(exc)) from exc


def _validate_horizon(value: Any) -> str:
    """Accept only ``YYYY-MM-DD`` horizons, or the empty string."""
    text = _optional_text(value, "horizon")
    if not text:
        return ""
    if not _ISO_DATE.match(text):
        raise LedgerValidationError(f"horizon must be YYYY-MM-DD, got {text!r}")
    try:
        date.fromisoformat(text)
    except ValueError as exc:
        raise LedgerValidationError(f"horizon {text!r} is not a real calendar date") from exc
    return text


def _validate_metadata(value: Any) -> dict[str, Any]:
    """Copy a mapping and normalise it through canonical JSON.

    Normalising here means the in-memory prediction and the payload a reader
    reconstructs from the database are identical, including key ordering and the
    conversion of tuples or enums to their JSON representation.
    """
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise LedgerValidationError("metadata must be a mapping")
    payload = dict(value)
    try:
        normalised = json.loads(canonical_json(payload))
    except (TypeError, ValueError) as exc:
        raise LedgerValidationError(f"metadata must be JSON serializable: {exc}") from exc
    if not isinstance(normalised, dict):
        raise LedgerValidationError("metadata must encode to a JSON object")
    return normalised


def _validate_evidence_refs(value: Any) -> list[str]:
    """Accept a sequence of strings (not a bare string) and strip each item."""
    if value is None:
        return []
    if isinstance(value, str):
        raise LedgerValidationError("evidence_refs must be a sequence of strings, not a string")
    try:
        items = list(value)
    except TypeError as exc:
        raise LedgerValidationError("evidence_refs must be a sequence of strings") from exc
    refs: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise LedgerValidationError(
                f"evidence_refs must contain only strings, got {type(item).__name__}"
            )
        refs.append(item.strip())
    return refs


def _validate_outcome(value: Any) -> str:
    """Normalise an outcome name to its canonical lowercase value."""
    if isinstance(value, Outcome):
        return value.value
    try:
        return Outcome(str(value).strip().lower()).value
    except ValueError as exc:
        allowed = ", ".join(item.value for item in Outcome)
        raise LedgerValidationError(
            f"unknown outcome {value!r}; expected one of {allowed}"
        ) from exc


def _resolve_path(path: Any) -> str:
    """Resolve the SQLite target, creating its parent directory."""
    if isinstance(path, str):
        text = path
    else:
        try:
            text = os.fspath(path)
        except TypeError as exc:
            raise LedgerValidationError(
                f"ledger path must be a string or path-like object, got {type(path).__name__}"
            ) from exc
        if not isinstance(text, str):
            raise LedgerValidationError("ledger path must resolve to a string")
    text = text.strip()
    if text in ("", ":memory:"):
        return ":memory:"
    try:
        target = Path(text).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise LedgerError(f"cannot prepare ledger directory for {text!r}: {exc}") from exc
    return str(target)


def _prediction_from_projection(row: Mapping[str, Any]) -> Prediction:
    """Rebuild a :class:`Prediction` from one projection row."""
    try:
        evidence_refs = json.loads(row["evidence_refs_json"])
        metadata = json.loads(row["metadata_json"])
        return Prediction(
            prediction_id=str(row["prediction_id"]),
            agent_id=str(row["agent_id"]),
            domain=str(row["domain"]),
            statement=str(row["statement"]),
            confidence=float(row["confidence"]),
            created_at=str(row["created_at"]),
            prev_hash=str(row["prev_hash"]),
            record_hash=str(row["record_hash"]),
            horizon=str(row["horizon"]),
            metric=str(row["metric"]),
            target=str(row["target"]),
            evidence_refs=list(evidence_refs or []),
            metadata=dict(metadata or {}),
            schema_version=int(row["schema_version"]),
        )
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        raise LedgerError(
            "stored prediction projection is corrupt; run rebuild_projections()"
        ) from exc


def _verification_from_projection(row: Mapping[str, Any]) -> Verification:
    """Rebuild a :class:`Verification` from one projection row."""
    try:
        return Verification(
            verification_id=str(row["verification_id"]),
            prediction_id=str(row["prediction_id"]),
            outcome=str(row["outcome"]),
            verified_at=str(row["verified_at"]),
            prev_hash=str(row["prev_hash"]),
            record_hash=str(row["record_hash"]),
            observed=str(row["observed"]),
            note=str(row["note"]),
            schema_version=int(row["schema_version"]),
        )
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        raise LedgerError(
            "stored verification projection is corrupt; run rebuild_projections()"
        ) from exc


_UNREADABLE = object()


def _decode_event_payload(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Decode an event row payload, returning ``None`` when it is unreadable."""
    try:
        payload = json.loads(row["payload_json"])
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    return payload if isinstance(payload, dict) else None


def _decode_json_column(row: Mapping[str, Any], column: str) -> Any:
    """Decode a JSON projection column, returning the ``_UNREADABLE`` sentinel on failure."""
    try:
        return json.loads(row[column])
    except (TypeError, ValueError, KeyError, IndexError):
        return _UNREADABLE


def _build_record(
    prediction: Prediction,
    verifications: list[Verification],
    now: datetime,
    reference_date: date,
) -> dict[str, Any]:
    """Assemble the public record dictionary for one reconstructed prediction."""
    latest = verifications[-1] if verifications else None
    status = latest.outcome if latest is not None else "pending"
    credit = outcome_credit(status) if latest is not None else None
    record = prediction.to_dict()
    record.update(
        {
            "status": status,
            "verification_count": len(verifications),
            "latest_verification": latest.to_dict() if latest is not None else None,
            "due": bool(
                status == "pending"
                and prediction.horizon
                and prediction.horizon <= reference_date.isoformat()
            ),
            "resolved": latest is not None,
            "outcome_credit": credit,
            "age_days": _age_days(prediction.created_at, now),
            "verifications": [item.to_dict() for item in verifications],
        }
    )
    return record


def _age_days(created_at: str, now: datetime) -> int:
    """Whole days between a creation timestamp and the reference moment."""
    try:
        created = parse_iso(created_at)
    except (TypeError, ValueError):
        return 0
    return max(0, (now - created).days)


class Ledger:
    """An append-only prediction ledger stored in SQLite.

    Parameters
    ----------
    path:
        File path, or ``":memory:"`` for a temporary in-memory ledger. The
        parent directory is created when missing.
    clock:
        Callable returning the current timezone-aware ``datetime``. Injecting a
        clock keeps tests deterministic and lets demo seeds backdate events.
    """

    _LATEST_OUTCOME_SQL = (
        "COALESCE((SELECT v.outcome FROM verifications_projection v "
        "WHERE v.prediction_id = p.prediction_id ORDER BY v.seq DESC LIMIT 1), 'pending')"
    )

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._clock: Callable[[], datetime] = clock if clock is not None else utc_now
        self._lock = threading.RLock()
        self._closed = False
        self._path = _resolve_path(path)
        try:
            self._conn = sqlite3.connect(
                self._path,
                timeout=5.0,
                check_same_thread=False,
                isolation_level=None,
            )
        except sqlite3.Error as exc:
            raise LedgerError(f"cannot open ledger at {self._path!r}: {exc}") from exc
        self._conn.row_factory = sqlite3.Row
        try:
            self._configure()
            self._create_schema()
        except sqlite3.Error as exc:
            self._conn.close()
            self._closed = True
            raise LedgerError(f"cannot initialise ledger at {self._path!r}: {exc}") from exc
        self._projection_rebuilt = False
        self._projection_error: str | None = None
        try:
            self._sync_projections()
        except Exception as exc:  # never make a readable ledger unopenable
            self._projection_error = str(exc)

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    @property
    def path(self) -> str:
        """The resolved SQLite target, or ``":memory:"``."""
        return self._path

    @property
    def projection_rebuilt(self) -> bool:
        """True when the projections were rebuilt on open or by an explicit rebuild."""
        return self._projection_rebuilt

    @property
    def projection_error(self) -> str | None:
        """Reason the automatic projection refresh on open failed, if it did."""
        return self._projection_error

    def close(self) -> None:
        """Close the underlying connection; safe to call more than once."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._conn.close()
            except sqlite3.Error as exc:  # pragma: no cover - defensive
                raise LedgerError(f"cannot close ledger at {self._path!r}: {exc}") from exc

    def __enter__(self) -> "Ledger":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def _configure(self) -> None:
        """Apply the durability and concurrency pragmas.

        WAL keeps readers and the single writer from blocking each other, a 5
        second busy timeout absorbs short write contention from a second
        process, and ``synchronous=FULL`` makes an append durable before
        :meth:`register_prediction` or :meth:`verify_prediction` returns. The
        ordering cost is negligible for a ledger and protects the audit trail.
        """
        with self._lock:
            cursor = self._conn.cursor()
            cursor.execute("PRAGMA busy_timeout = 5000")
            if self._path != ":memory:":
                cursor.execute("PRAGMA journal_mode = WAL")
                cursor.fetchone()
            cursor.execute("PRAGMA synchronous = FULL")
            cursor.close()

    def _create_schema(self) -> None:
        """Create the single events table, its indexes and the guard triggers."""
        with self._lock:
            self._conn.executescript(_SCHEMA_SQL)

    def _ensure_open(self) -> None:
        """Raise when the ledger has already been closed."""
        if self._closed:
            raise LedgerError(f"ledger at {self._path!r} is closed")

    def _now(self) -> datetime:
        """Current clock value normalised to UTC."""
        value = self._clock()
        if not isinstance(value, datetime):
            raise LedgerError("the ledger clock must return a datetime instance")
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def _timestamp(self, value: Any, field: str) -> str:
        """Normalise a user supplied timestamp, defaulting to the injected clock."""
        if value is None:
            return to_iso(self._now())
        if isinstance(value, datetime):
            return to_iso(value)
        text = str(value).strip()
        if not text:
            raise LedgerValidationError(f"{field} must not be empty when provided")
        try:
            return to_iso(parse_iso(text))
        except (TypeError, ValueError) as exc:
            raise LedgerValidationError(
                f"{field} must be an ISO-8601 timestamp, got {text!r}"
            ) from exc

    # ------------------------------------------------------------------
    # projection maintenance
    # ------------------------------------------------------------------
    def _insert_projection(
        self,
        event_type: str,
        seq: int,
        payload: Mapping[str, Any],
        prev_hash: str,
        record_hash: str,
    ) -> None:
        """Insert the derived row for one event inside the caller's transaction."""
        if event_type == EVENT_PREDICTION:
            self._insert_prediction_projection(seq, payload, prev_hash, record_hash)
        elif event_type == EVENT_VERIFICATION:
            self._insert_verification_projection(seq, payload, prev_hash, record_hash)
        else:
            raise LedgerError(f"unknown event type {event_type!r}; cannot project it")

    def _insert_prediction_projection(
        self,
        seq: int,
        payload: Mapping[str, Any],
        prev_hash: str,
        record_hash: str,
    ) -> None:
        """Write one derived prediction row; the caller owns the transaction."""
        try:
            self._conn.execute(
                "INSERT INTO predictions_projection (prediction_id, seq, agent_id, domain, "
                "statement, confidence, horizon, metric, target, evidence_refs_json, "
                "metadata_json, created_at, prev_hash, record_hash, schema_version) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(payload["prediction_id"]),
                    seq,
                    str(payload["agent_id"]),
                    str(payload["domain"]),
                    str(payload["statement"]),
                    float(payload["confidence"]),
                    str(payload.get("horizon") or ""),
                    str(payload.get("metric") or ""),
                    str(payload.get("target") or ""),
                    canonical_json(list(payload.get("evidence_refs") or [])),
                    canonical_json(dict(payload.get("metadata") or {})),
                    str(payload["created_at"]),
                    prev_hash,
                    record_hash,
                    int(payload.get("schema_version", SCHEMA_VERSION)),
                ),
            )
        except KeyError as exc:
            raise LedgerError(f"prediction payload is missing {exc}") from exc

    def _insert_verification_projection(
        self,
        seq: int,
        payload: Mapping[str, Any],
        prev_hash: str,
        record_hash: str,
    ) -> None:
        """Write one derived verification row; the caller owns the transaction."""
        try:
            self._conn.execute(
                "INSERT INTO verifications_projection (verification_id, seq, prediction_id, "
                "outcome, observed, note, verified_at, prev_hash, record_hash, schema_version) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(payload["verification_id"]),
                    seq,
                    str(payload["prediction_id"]),
                    str(payload["outcome"]),
                    str(payload.get("observed") or ""),
                    str(payload.get("note") or ""),
                    str(payload["verified_at"]),
                    prev_hash,
                    record_hash,
                    int(payload.get("schema_version", SCHEMA_VERSION)),
                ),
            )
        except KeyError as exc:
            raise LedgerError(f"verification payload is missing {exc}") from exc

    def _projections_match_events(self) -> bool:
        """Cheap structural parity test: counts, sequence and record-hash links."""
        with self._lock:
            event_counts: dict[str, int] = {}
            for row in self._conn.execute(
                "SELECT event_type, COUNT(*) FROM events GROUP BY event_type"
            ):
                event_counts[str(row[0])] = int(row[1])
            expected_predictions = event_counts.get(EVENT_PREDICTION, 0)
            expected_verifications = event_counts.get(EVENT_VERIFICATION, 0)
            stored_predictions = int(
                self._conn.execute("SELECT COUNT(*) FROM predictions_projection").fetchone()[0]
            )
            stored_verifications = int(
                self._conn.execute("SELECT COUNT(*) FROM verifications_projection").fetchone()[0]
            )
            if stored_predictions != expected_predictions:
                return False
            if stored_verifications != expected_verifications:
                return False
            matched_predictions = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM events e "
                    "JOIN predictions_projection p ON p.seq = e.seq "
                    "AND p.prediction_id = e.event_id AND p.record_hash = e.record_hash "
                    "WHERE e.event_type = ?",
                    (EVENT_PREDICTION,),
                ).fetchone()[0]
            )
            matched_verifications = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM events e "
                    "JOIN verifications_projection v ON v.seq = e.seq "
                    "AND v.verification_id = e.event_id AND v.record_hash = e.record_hash "
                    "WHERE e.event_type = ?",
                    (EVENT_VERIFICATION,),
                ).fetchone()[0]
            )
            return (
                matched_predictions == expected_predictions
                and matched_verifications == expected_verifications
            )

    def _sync_projections(self) -> None:
        """Rebuild the projections on open when they are missing or structurally stale."""
        with self._lock:
            if self._projections_match_events():
                return
            self.rebuild_projections()

    # ------------------------------------------------------------------
    # append operations
    # ------------------------------------------------------------------
    def _append(
        self,
        event_type: str,
        prediction_id: str,
        payload: Mapping[str, Any],
        created_at: str,
        event_id: str,
    ) -> tuple[str, str]:
        """Append one event to the global chain and return ``(prev, record)`` hashes."""
        try:
            payload_json = canonical_json(dict(payload))
        except TypeError as exc:
            raise LedgerValidationError(f"event payload is not JSON serializable: {exc}") from exc
        with self._lock:
            self._ensure_open()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT record_hash FROM events ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                prev_hash = str(row["record_hash"]) if row is not None else GENESIS_HASH
                record_hash = chain_hash(prev_hash, event_type, dict(payload))
                cursor = self._conn.execute(
                    "INSERT INTO events (event_id, event_type, prediction_id, payload_json, "
                    "prev_hash, record_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        event_id,
                        event_type,
                        prediction_id,
                        payload_json,
                        prev_hash,
                        record_hash,
                        created_at,
                    ),
                )
                seq = int(cursor.lastrowid)
                self._insert_projection(event_type, seq, dict(payload), prev_hash, record_hash)
                self._conn.execute("COMMIT")
            except sqlite3.IntegrityError as exc:
                self._rollback()
                raise LedgerError(f"cannot append event {event_id!r}: {exc}") from exc
            except sqlite3.Error as exc:
                self._rollback()
                raise LedgerError(f"cannot append event {event_id!r}: {exc}") from exc
            except BaseException:
                self._rollback()
                raise
            return prev_hash, record_hash

    def _rollback(self) -> None:
        """Roll back the open transaction, ignoring an already aborted one."""
        try:
            self._conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def register_prediction(
        self,
        *,
        statement: str,
        confidence: float,
        agent_id: str = "default",
        domain: str = "general",
        horizon: str = "",
        metric: str = "",
        target: str = "",
        evidence_refs: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        prediction_id: str | None = None,
        created_at: str | None = None,
    ) -> Prediction:
        """Append one prediction event and return the signed record.

        ``horizon`` is an ISO date (``YYYY-MM-DD``) or the empty string.
        ``created_at`` defaults to the injected clock and is always stored as a
        second-precision UTC ISO-8601 string.
        """
        statement_text = _require_text(statement, "statement")
        confidence_value = _require_confidence(confidence)
        agent = _require_text(agent_id, "agent_id")
        domain_name = _require_text(domain, "domain")
        horizon_value = _validate_horizon(horizon)
        metric_value = _optional_text(metric, "metric")
        target_value = _optional_text(target, "target")
        refs = _validate_evidence_refs(evidence_refs)
        meta = _validate_metadata(metadata)
        key = new_id("pred") if prediction_id is None else _require_text(
            prediction_id, "prediction_id"
        )
        created = self._timestamp(created_at, "created_at")

        prediction = Prediction(
            prediction_id=key,
            agent_id=agent,
            domain=domain_name,
            statement=statement_text,
            confidence=confidence_value,
            created_at=created,
            prev_hash="",
            record_hash="",
            horizon=horizon_value,
            metric=metric_value,
            target=target_value,
            evidence_refs=refs,
            metadata=meta,
        )
        with self._lock:
            self._ensure_open()
            if (
                self._conn.execute(
                    "SELECT 1 FROM events WHERE event_id = ? LIMIT 1", (key,)
                ).fetchone()
                is not None
            ):
                raise LedgerError(f"event id {key!r} already exists in the ledger")
            prev_hash, record_hash = self._append(
                EVENT_PREDICTION, key, prediction.signing_payload(), created, key
            )
        prediction.prev_hash = prev_hash
        prediction.record_hash = record_hash
        return prediction

    def verify_prediction(
        self,
        prediction_id: str,
        outcome: str,
        *,
        observed: str = "",
        note: str = "",
        verification_id: str | None = None,
        verified_at: str | None = None,
    ) -> Verification:
        """Append a verification event for an existing prediction.

        Verifications are append-only; appending a second one changes the
        reported status to the latest outcome while keeping the earlier event.
        """
        prediction_key = _require_text(prediction_id, "prediction_id")
        outcome_value = _validate_outcome(outcome)
        observed_text = _optional_text(observed, "observed")
        note_text = _optional_text(note, "note")
        verification_key = new_id("ver") if verification_id is None else _require_text(
            verification_id, "verification_id"
        )
        verified = self._timestamp(verified_at, "verified_at")

        verification = Verification(
            verification_id=verification_key,
            prediction_id=prediction_key,
            outcome=outcome_value,
            verified_at=verified,
            prev_hash="",
            record_hash="",
            observed=observed_text,
            note=note_text,
        )
        with self._lock:
            self._ensure_open()
            known = self._conn.execute(
                "SELECT 1 FROM events WHERE event_type = ? AND prediction_id = ? LIMIT 1",
                (EVENT_PREDICTION, prediction_key),
            ).fetchone()
            if known is None:
                raise LedgerError(f"unknown prediction {prediction_key!r}")
            if (
                self._conn.execute(
                    "SELECT 1 FROM events WHERE event_id = ? LIMIT 1", (verification_key,)
                ).fetchone()
                is not None
            ):
                raise LedgerError(f"event id {verification_key!r} already exists in the ledger")
            prev_hash, record_hash = self._append(
                EVENT_VERIFICATION,
                prediction_key,
                verification.signing_payload(),
                verified,
                verification_key,
            )
        verification.prev_hash = prev_hash
        verification.record_hash = record_hash
        return verification

    # ------------------------------------------------------------------
    # reads
    # ------------------------------------------------------------------
    def _load_events(self) -> list[dict[str, Any]]:
        """Read every event row and decode its canonical payload."""
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(_SELECT_EVENTS).fetchall()
        events: list[dict[str, Any]] = []
        for row in rows:
            try:
                payload = json.loads(row["payload_json"])
            except (TypeError, ValueError) as exc:
                raise LedgerError(
                    f"event {row['seq']}: stored payload is not valid JSON"
                ) from exc
            if not isinstance(payload, dict):
                raise LedgerError(f"event {row['seq']}: stored payload is not a JSON object")
            events.append(
                {
                    "seq": int(row["seq"]),
                    "event_id": str(row["event_id"]),
                    "event_type": str(row["event_type"]),
                    "prediction_id": str(row["prediction_id"]),
                    "payload": payload,
                    "prev_hash": str(row["prev_hash"]),
                    "record_hash": str(row["record_hash"]),
                    "created_at": str(row["created_at"]),
                }
            )
        return events

    def _verifications_for(
        self, prediction_ids: list[str]
    ) -> dict[str, list[Verification]]:
        """Load verification projections for a batch of prediction ids.

        Verification rows are returned in append order so the last element is the
        latest verification for a prediction.
        """
        buckets: dict[str, list[Verification]] = {key: [] for key in prediction_ids}
        if not buckets:
            return buckets
        keys = list(buckets)
        with self._lock:
            self._ensure_open()
            for start in range(0, len(keys), 500):
                chunk = keys[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    "SELECT * FROM verifications_projection "
                    f"WHERE prediction_id IN ({placeholders}) ORDER BY seq ASC",
                    chunk,
                ).fetchall()
                for row in rows:
                    key = str(row["prediction_id"])
                    bucket = buckets.get(key)
                    if bucket is not None:
                        bucket.append(_verification_from_projection(row))
        return buckets

    def _records_from_rows(
        self, rows: list[sqlite3.Row], reference_date: date
    ) -> list[dict[str, Any]]:
        """Build public records for projection rows, loading verifications in one query."""
        if not rows:
            return []
        moment = self._now()
        buckets = self._verifications_for([str(row["prediction_id"]) for row in rows])
        records: list[dict[str, Any]] = []
        for row in rows:
            prediction = _prediction_from_projection(row)
            records.append(
                _build_record(
                    prediction,
                    buckets.get(prediction.prediction_id, []),
                    moment,
                    reference_date,
                )
            )
        return records

    def _reference_date(self, at: str | datetime | None) -> date:
        """Resolve the reference date for ``due`` calculations."""
        if at is None:
            return self._now().date()
        if isinstance(at, datetime):
            moment = at if at.tzinfo is not None else at.replace(tzinfo=timezone.utc)
            return moment.astimezone(timezone.utc).date()
        if isinstance(at, date):
            return at
        text = str(at).strip()
        if _ISO_DATE.match(text):
            try:
                return date.fromisoformat(text)
            except ValueError as exc:
                raise LedgerValidationError(
                    f"at {text!r} is not a real calendar date"
                ) from exc
        try:
            return parse_iso(text).date()
        except (TypeError, ValueError) as exc:
            raise LedgerValidationError(
                f"at must be a YYYY-MM-DD date or an ISO-8601 timestamp, got {text!r}"
            ) from exc

    def get_prediction(self, prediction_id: str) -> dict[str, Any] | None:
        """Return the record for one prediction, or ``None`` when unknown.

        The lookup is a primary-key read of the derived projection; it never
        replays the event log.
        """
        key = _require_text(prediction_id, "prediction_id")
        reference = self._reference_date(None)
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT * FROM predictions_projection WHERE prediction_id = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        buckets = self._verifications_for([key])
        return _build_record(
            _prediction_from_projection(row),
            buckets.get(key, []),
            self._now(),
            reference,
        )

    def list_predictions(
        self,
        *,
        status: str | None = None,
        domain: str | None = None,
        agent_id: str | None = None,
        due_only: bool = False,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List reconstructed records, newest first, from the projection tables.

        ``limit`` of ``None`` returns every remaining record; ``limit=0``
        returns none. Ordering is deterministic: creation time descending, then
        append order descending.
        """
        wanted_status = _normalise_status(status)
        reference = self._reference_date(None)
        offset_value = _validate_offset(offset)
        limit_value: int | None = None
        if limit is not None:
            limit_value = _validate_limit(limit)

        clauses: list[str] = []
        params: list[Any] = []
        if wanted_status is not None:
            clauses.append(f"{self._LATEST_OUTCOME_SQL} = ?")
            params.append(wanted_status)
        if domain is not None:
            clauses.append("p.domain = ?")
            params.append(_require_text(domain, "domain"))
        if agent_id is not None:
            clauses.append("p.agent_id = ?")
            params.append(_require_text(agent_id, "agent_id"))
        if due_only:
            clauses.append(
                f"{self._LATEST_OUTCOME_SQL} = 'pending' "
                "AND p.horizon <> '' AND p.horizon <= ?"
            )
            params.append(reference.isoformat())

        sql = "SELECT * FROM predictions_projection p"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY p.created_at DESC, p.seq DESC LIMIT ? OFFSET ?"
        params.extend([-1 if limit_value is None else limit_value, offset_value])

        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(sql, params).fetchall()
        return self._records_from_rows(list(rows), reference)

    def list_due(self, at: str | None = None) -> list[dict[str, Any]]:
        """List pending predictions whose horizon is on or before ``at``.

        ``at`` defaults to the ledger clock. Results are ordered by horizon and
        then creation time, so the most overdue prediction comes first.
        """
        reference = self._reference_date(at)
        sql = (
            "SELECT * FROM predictions_projection p "
            f"WHERE {self._LATEST_OUTCOME_SQL} = 'pending' "
            "AND p.horizon <> '' AND p.horizon <= ? "
            "ORDER BY p.horizon ASC, p.created_at ASC, p.seq ASC"
        )
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(sql, (reference.isoformat(),)).fetchall()
        return self._records_from_rows(list(rows), reference)

    def counts(self) -> dict[str, int]:
        """Return event and status counters, including ``due`` and ``resolved``.

        The counters come from the projection tables plus a single ``COUNT(*)``
        on the events table for the total event count; no payload is decoded.
        """
        reference = self._reference_date(None)
        with self._lock:
            self._ensure_open()
            event_total = int(
                self._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            )
            prediction_total = int(
                self._conn.execute("SELECT COUNT(*) FROM predictions_projection").fetchone()[0]
            )
            verification_total = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM verifications_projection"
                ).fetchone()[0]
            )
            status_rows = self._conn.execute(
                "SELECT "
                f"{self._LATEST_OUTCOME_SQL} AS status, COUNT(*) AS total "
                "FROM predictions_projection p GROUP BY status"
            ).fetchall()
            due_total = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM predictions_projection p "
                    f"WHERE {self._LATEST_OUTCOME_SQL} = 'pending' "
                    "AND p.horizon <> '' AND p.horizon <= ?",
                    (reference.isoformat(),),
                ).fetchone()[0]
            )
        status_counts = {str(row["status"]): int(row["total"]) for row in status_rows}
        summary: dict[str, int] = {
            "events": event_total,
            "predictions": prediction_total,
            "verifications": verification_total,
        }
        for name in _STATUSES:
            summary[name] = status_counts.get(name, 0)
        summary["resolved"] = prediction_total - summary["pending"]
        summary["due"] = due_total
        return summary

    # ------------------------------------------------------------------
    # integrity and export
    # ------------------------------------------------------------------
    def rebuild_projections(self) -> int:
        """Rebuild both derived projection tables from the event log.

        The projections are a cache and may be deleted or modified by other
        tools, so this method recreates them atomically inside one transaction
        and returns the number of events written. It repairs the drift that
        :meth:`audit` reports as ``projection:`` errors.
        """
        with self._lock:
            self._ensure_open()
            self._create_schema()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                events = self._load_events()
                self._conn.execute("DELETE FROM predictions_projection")
                self._conn.execute("DELETE FROM verifications_projection")
                for event in events:
                    self._insert_projection(
                        event["event_type"],
                        event["seq"],
                        event["payload"],
                        event["prev_hash"],
                        event["record_hash"],
                    )
                self._conn.execute("COMMIT")
            except sqlite3.Error as exc:
                self._rollback()
                raise LedgerError(f"cannot rebuild ledger projections: {exc}") from exc
            except BaseException:
                self._rollback()
                raise
            self._projection_rebuilt = True
            return len(events)

    def audit(self) -> AuditReport:
        """Recompute the chain and report the first broken sequence number.

        The method never raises for a corrupted or partially deleted ledger: it
        returns an :class:`~veritygate.models.AuditReport` with ``ok=False``, a
        human-readable error list and the lowest sequence number that no longer
        matches the chain.

        Scope of the guarantee: the chain proves that every stored event is the
        one that was appended and that events were not edited, reordered or
        removed in the middle. Removing the newest events leaves a shorter but
        internally consistent chain, so deployments that need to detect
        truncation should anchor ``head_hash`` somewhere outside the database
        (a log line, a release artefact, or an external counter).
        """
        errors: list[str] = []
        broken: list[int] = []
        rows: list[sqlite3.Row] = []
        try:
            with self._lock:
                if self._closed:
                    return AuditReport(
                        ok=False,
                        event_count=0,
                        prediction_count=0,
                        verification_count=0,
                        head_hash=GENESIS_HASH,
                        errors=["ledger is closed; audit not performed"],
                    )
                rows = list(self._conn.execute(_SELECT_EVENTS).fetchall())
        except Exception as exc:
            return AuditReport(
                ok=False,
                event_count=0,
                prediction_count=0,
                verification_count=0,
                head_hash=GENESIS_HASH,
                errors=[f"cannot read the events table: {exc}"],
            )

        expected_prev = GENESIS_HASH
        head_hash = GENESIS_HASH
        seen_ids: set[str] = set()
        prediction_ids: set[str] = set()
        verification_refs: list[tuple[int, str]] = []
        predictions = 0
        verifications = 0
        try:
            for row in rows:
                seq = int(row["seq"])
                event_type = row["event_type"]
                event_id = row["event_id"]
                prediction_id = row["prediction_id"]
                prev_hash = row["prev_hash"]
                record_hash = row["record_hash"]
                created_at = row["created_at"]
                payload_json = row["payload_json"]

                try:
                    payload = json.loads(payload_json)
                except (TypeError, ValueError) as exc:
                    errors.append(f"event {seq}: payload_json is not valid JSON ({exc})")
                    broken.append(seq)
                    expected_prev = record_hash
                    head_hash = record_hash
                    continue
                if not isinstance(payload, dict):
                    errors.append(f"event {seq}: payload_json must decode to a JSON object")
                    broken.append(seq)
                    expected_prev = record_hash
                    head_hash = record_hash
                    continue

                if event_type not in (EVENT_PREDICTION, EVENT_VERIFICATION):
                    errors.append(f"event {seq}: unknown event_type {event_type!r}")
                    broken.append(seq)

                try:
                    canonical_payload = canonical_json(payload)
                except (TypeError, ValueError) as exc:
                    canonical_payload = None
                    errors.append(f"event {seq}: payload cannot be re-canonicalised ({exc})")
                    broken.append(seq)
                if canonical_payload is not None and canonical_payload != payload_json:
                    errors.append(
                        f"event {seq}: payload_json is not the canonical signing payload"
                    )
                    broken.append(seq)

                if prev_hash != expected_prev:
                    errors.append(f"event {seq}: prev_hash does not link to the previous event")
                    broken.append(seq)

                if not isinstance(event_id, str) or not event_id:
                    errors.append(f"event {seq}: event_id is empty")
                    broken.append(seq)
                elif event_id in seen_ids:
                    errors.append(f"event {seq}: duplicate event_id {event_id!r}")
                    broken.append(seq)
                else:
                    seen_ids.add(event_id)

                try:
                    recomputed = chain_hash(str(prev_hash), str(event_type), payload)
                except (TypeError, ValueError) as exc:
                    recomputed = None
                    errors.append(f"event {seq}: record_hash cannot be recomputed ({exc})")
                    broken.append(seq)
                if recomputed is not None and recomputed != record_hash:
                    errors.append(f"event {seq}: record_hash does not match the stored payload")
                    broken.append(seq)

                if event_type == EVENT_PREDICTION:
                    predictions += 1
                    prediction_ids.add(str(prediction_id))
                    if payload.get("prediction_id") != prediction_id:
                        errors.append(
                            f"event {seq}: prediction payload id does not match the row"
                        )
                        broken.append(seq)
                    if event_id != prediction_id:
                        errors.append(
                            f"event {seq}: prediction event_id must equal prediction_id"
                        )
                        broken.append(seq)
                    if payload.get("created_at") != created_at:
                        errors.append(
                            f"event {seq}: row created_at does not match the prediction payload"
                        )
                        broken.append(seq)
                elif event_type == EVENT_VERIFICATION:
                    verifications += 1
                    verification_refs.append((seq, str(prediction_id)))
                    if payload.get("verification_id") != event_id:
                        errors.append(
                            f"event {seq}: verification payload id does not match the row"
                        )
                        broken.append(seq)
                    if payload.get("prediction_id") != prediction_id:
                        errors.append(
                            f"event {seq}: verification payload prediction does not match the row"
                        )
                        broken.append(seq)
                    if payload.get("verified_at") != created_at:
                        errors.append(
                            f"event {seq}: row created_at does not match the verification time"
                        )
                        broken.append(seq)
                    try:
                        Outcome(str(payload.get("outcome", "")).lower())
                    except ValueError:
                        errors.append(
                            f"event {seq}: outcome {payload.get('outcome')!r} is not valid"
                        )
                        broken.append(seq)

                expected_prev = record_hash
                head_hash = record_hash

            for seq, prediction_id in verification_refs:
                if prediction_id not in prediction_ids:
                    errors.append(
                        f"event {seq}: verification references unknown prediction "
                        f"{prediction_id!r}"
                    )
                    broken.append(seq)

            self._audit_projections(rows, errors)
        except Exception as exc:  # pragma: no cover - defensive guard
            errors.append(f"audit aborted: {exc}")

        return AuditReport(
            ok=not errors,
            event_count=len(rows),
            prediction_count=predictions,
            verification_count=verifications,
            head_hash=head_hash,
            first_broken_seq=min(broken) if broken else None,
            errors=errors,
        )

    def _audit_projections(
        self, event_rows: list[sqlite3.Row], errors: list[str]
    ) -> None:
        """Compare every projection row with the event that produced it.

        Drift is reported with a ``projection:`` prefix and makes the audit fail;
        :meth:`rebuild_projections` repairs it. The check is defensive: a
        malformed projection row becomes an error rather than an exception.
        """
        try:
            with self._lock:
                if self._closed:
                    errors.append("projection: ledger is closed, parity not checked")
                    return
                prediction_rows = list(
                    self._conn.execute(
                        "SELECT * FROM predictions_projection ORDER BY seq ASC"
                    ).fetchall()
                )
                verification_rows = list(
                    self._conn.execute(
                        "SELECT * FROM verifications_projection ORDER BY seq ASC"
                    ).fetchall()
                )
        except Exception as exc:
            errors.append(f"projection: cannot read projection tables ({exc})")
            return

        drift = 0

        def report(message: str) -> None:
            nonlocal drift
            if drift < 50:
                errors.append(f"projection: {message}")
            elif drift == 50:
                errors.append("projection: further drift suppressed after 50 errors")
            drift += 1

        events_by_seq: dict[int, sqlite3.Row] = {}
        event_prediction_ids: set[str] = set()
        expected_prediction_seqs: set[int] = set()
        expected_verification_seqs: set[int] = set()
        for row in event_rows:
            try:
                seq = int(row["seq"])
            except (TypeError, ValueError):
                continue
            events_by_seq[seq] = row
            if row["event_type"] == EVENT_PREDICTION:
                expected_prediction_seqs.add(seq)
                event_prediction_ids.add(str(row["event_id"]))
            elif row["event_type"] == EVENT_VERIFICATION:
                expected_verification_seqs.add(seq)

        if len(prediction_rows) != len(expected_prediction_seqs):
            report(
                f"predictions_projection has {len(prediction_rows)} rows but events hold "
                f"{len(expected_prediction_seqs)} prediction events"
            )
        if len(verification_rows) != len(expected_verification_seqs):
            report(
                f"verifications_projection has {len(verification_rows)} rows but events hold "
                f"{len(expected_verification_seqs)} verification events"
            )

        projected_prediction_seqs: set[int] = set()
        projected_prediction_ids: set[str] = set()
        for row in prediction_rows:
            try:
                seq = int(row["seq"])
            except (TypeError, ValueError):
                report("predictions_projection contains a row with an invalid seq")
                continue
            projected_prediction_seqs.add(seq)
            prediction_key = str(row["prediction_id"])
            projected_prediction_ids.add(prediction_key)
            event = events_by_seq.get(seq)
            if event is None:
                report(f"prediction {prediction_key!r} has no event at seq {seq}")
                continue
            if event["event_type"] != EVENT_PREDICTION:
                report(
                    f"seq {seq} holds a {event['event_type']} event but has a "
                    "prediction projection row"
                )
                continue
            payload = _decode_event_payload(event)
            if payload is None:
                report(
                    f"event {seq} payload is unreadable; prediction projection "
                    "cannot be verified"
                )
                continue
            try:
                expected_fields = (
                    ("prediction_id", prediction_key, str(payload.get("prediction_id"))),
                    ("agent_id", str(row["agent_id"]), str(payload.get("agent_id"))),
                    ("domain", str(row["domain"]), str(payload.get("domain"))),
                    ("statement", str(row["statement"]), str(payload.get("statement"))),
                    ("horizon", str(row["horizon"]), str(payload.get("horizon") or "")),
                    ("metric", str(row["metric"]), str(payload.get("metric") or "")),
                    ("target", str(row["target"]), str(payload.get("target") or "")),
                    ("created_at", str(row["created_at"]), str(payload.get("created_at"))),
                    (
                        "schema_version",
                        int(row["schema_version"]),
                        int(payload.get("schema_version", SCHEMA_VERSION)),
                    ),
                    ("prev_hash", str(row["prev_hash"]), str(event["prev_hash"])),
                    ("record_hash", str(row["record_hash"]), str(event["record_hash"])),
                )
                stored_confidence = float(row["confidence"])
                expected_confidence = float(payload.get("confidence"))
                evidence = _decode_json_column(row, "evidence_refs_json")
                expected_evidence = list(payload.get("evidence_refs") or [])
                metadata = _decode_json_column(row, "metadata_json")
                expected_metadata = dict(payload.get("metadata") or {})
            except Exception as exc:
                report(
                    f"prediction projection at seq {seq} could not be compared ({exc})"
                )
                continue
            for field, stored, expected in expected_fields:
                if stored != expected:
                    report(
                        f"prediction {prediction_key!r} at seq {seq} {field} "
                        "differs from the event payload"
                    )
            if stored_confidence != expected_confidence:
                report(
                    f"prediction {prediction_key!r} at seq {seq} confidence "
                    "differs from the event payload"
                )
            if evidence is _UNREADABLE:
                report(
                    f"prediction {prediction_key!r} at seq {seq} evidence_refs_json "
                    "is not valid JSON"
                )
            elif evidence != expected_evidence:
                report(
                    f"prediction {prediction_key!r} at seq {seq} evidence_refs "
                    "differ from the event payload"
                )
            if metadata is _UNREADABLE:
                report(
                    f"prediction {prediction_key!r} at seq {seq} metadata_json "
                    "is not valid JSON"
                )
            elif metadata != expected_metadata:
                report(
                    f"prediction {prediction_key!r} at seq {seq} metadata "
                    "differs from the event payload"
                )

        projected_verification_seqs: set[int] = set()
        known_prediction_ids = projected_prediction_ids | event_prediction_ids
        for row in verification_rows:
            try:
                seq = int(row["seq"])
            except (TypeError, ValueError):
                report("verifications_projection contains a row with an invalid seq")
                continue
            projected_verification_seqs.add(seq)
            verification_key = str(row["verification_id"])
            prediction_key = str(row["prediction_id"])
            if prediction_key not in known_prediction_ids:
                report(
                    f"verification {verification_key!r} references unknown "
                    f"prediction {prediction_key!r}"
                )
            event = events_by_seq.get(seq)
            if event is None:
                report(f"verification {verification_key!r} has no event at seq {seq}")
                continue
            if event["event_type"] != EVENT_VERIFICATION:
                report(
                    f"seq {seq} holds a {event['event_type']} event but has a "
                    "verification projection row"
                )
                continue
            payload = _decode_event_payload(event)
            if payload is None:
                report(
                    f"event {seq} payload is unreadable; verification projection "
                    "cannot be verified"
                )
                continue
            try:
                expected_fields = (
                    (
                        "verification_id",
                        verification_key,
                        str(payload.get("verification_id")),
                    ),
                    ("prediction_id", prediction_key, str(payload.get("prediction_id"))),
                    ("outcome", str(row["outcome"]), str(payload.get("outcome"))),
                    ("observed", str(row["observed"]), str(payload.get("observed") or "")),
                    ("note", str(row["note"]), str(payload.get("note") or "")),
                    (
                        "verified_at",
                        str(row["verified_at"]),
                        str(payload.get("verified_at")),
                    ),
                    (
                        "schema_version",
                        int(row["schema_version"]),
                        int(payload.get("schema_version", SCHEMA_VERSION)),
                    ),
                    ("prev_hash", str(row["prev_hash"]), str(event["prev_hash"])),
                    ("record_hash", str(row["record_hash"]), str(event["record_hash"])),
                )
            except Exception as exc:
                report(
                    f"verification projection at seq {seq} could not be compared ({exc})"
                )
                continue
            for field, stored, expected in expected_fields:
                if stored != expected:
                    report(
                        f"verification {verification_key!r} at seq {seq} {field} "
                        "differs from the event payload"
                    )

        for seq in sorted(expected_prediction_seqs - projected_prediction_seqs):
            report(f"event {seq} has no predictions_projection row")
        for seq in sorted(expected_verification_seqs - projected_verification_seqs):
            report(f"event {seq} has no verifications_projection row")

    def export_jsonl(self, path: str | Path) -> int:
        """Write one JSON object per event and return the number of lines."""
        target = Path(path).expanduser()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise LedgerError(f"cannot create export directory {target.parent}: {exc}") from exc
        events = self._load_events()
        try:
            with target.open("w", encoding="utf-8", newline="\n") as handle:
                for event in events:
                    record = {
                        "seq": event["seq"],
                        "event_type": event["event_type"],
                        "event_id": event["event_id"],
                        "prediction_id": event["prediction_id"],
                        "prev_hash": event["prev_hash"],
                        "record_hash": event["record_hash"],
                        "payload": event["payload"],
                    }
                    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
                    handle.write("\n")
        except OSError as exc:
            raise LedgerError(f"cannot write ledger export to {target}: {exc}") from exc
        return len(events)


def _normalise_status(value: Any) -> str | None:
    """Map a status filter to a canonical value, or ``None`` for no filter."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise LedgerValidationError(
            f"status must be a string, got {type(value).__name__}"
        )
    text = value.strip().lower()
    if text in ("", "all", "any"):
        return None
    if text not in _STATUSES:
        allowed = ", ".join(_STATUSES)
        raise LedgerValidationError(f"unknown status {value!r}; expected one of {allowed}")
    return text


def _validate_limit(value: Any) -> int:
    """Validate a pagination limit."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise LedgerValidationError("limit must be an integer or None")
    if value < 0:
        raise LedgerValidationError("limit must not be negative")
    return value


def _validate_offset(value: Any) -> int:
    """Validate a pagination offset."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise LedgerValidationError("offset must be an integer")
    if value < 0:
        raise LedgerValidationError("offset must not be negative")
    return value
