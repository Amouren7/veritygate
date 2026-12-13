"""Shared data model for VerityGate.

Every public object is a plain dataclass with ``to_dict`` so the CLI, HTTP
API, MCP server and tests can serialize it without extra adapters. The module
has no third-party dependencies and must stay that way: the rest of the
package imports it, and import cycles are not acceptable.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

SCHEMA_VERSION = 1
GENESIS_HASH = "0" * 64
EVENT_PREDICTION = "prediction"
EVENT_VERIFICATION = "verification"


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def to_iso(value: datetime) -> str:
    """Format a datetime as a second-precision UTC ISO-8601 string."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    value = value.astimezone(timezone.utc).replace(microsecond=0)
    return value.isoformat().replace("+00:00", "Z")


def iso_now() -> str:
    """Current UTC time formatted with :func:`to_iso`."""
    return to_iso(utc_now())


def parse_iso(value: str) -> datetime:
    """Parse an ISO-8601 timestamp and normalise it to UTC."""
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _json_default(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return to_iso(value)
    raise TypeError(f"cannot serialize object of type {type(value)!r}")


def canonical_json(value: Any) -> str:
    """Stable JSON encoding used as input to ledger hashes."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )


def new_id(prefix: str) -> str:
    """Return a short unique identifier with a readable prefix."""
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


def chain_hash(prev_hash: str, event_type: str, payload: dict[str, Any]) -> str:
    """Hash one ledger event, binding it to its predecessor.

    The exact formula is part of the public contract; the audit routine
    recomputes it independently so that a modified database row is detected.
    """
    material = f"{prev_hash}\n{event_type}\n{canonical_json(payload)}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class _StrEnum(str, Enum):
    def __str__(self) -> str:  # pragma: no cover - convenience only
        return self.value


class ClaimType(_StrEnum):
    """The four claim families VerityGate understands."""

    FACTUAL_ASSERTION = "FACTUAL_ASSERTION"
    CAUSAL_CLAIM = "CAUSAL_CLAIM"
    QUANTITATIVE_ESTIMATE = "QUANTITATIVE_ESTIMATE"
    FALSIFIABLE_FORECAST = "FALSIFIABLE_FORECAST"


class OverclaimPattern(_StrEnum):
    """The six overclaim families detected by the rule engine."""

    PSEUDO_PRECISION = "PSEUDO_PRECISION"
    UNWINDOWED_PROBABILITY = "UNWINDOWED_PROBABILITY"
    ABSOLUTE_CERTAINTY = "ABSOLUTE_CERTAINTY"
    BLACKBOX_THIRD_PARTY = "BLACKBOX_THIRD_PARTY"
    INTERNAL_CONTRADICTION = "INTERNAL_CONTRADICTION"
    UNSUPPORTED_CAUSAL_LEAP = "UNSUPPORTED_CAUSAL_LEAP"


class Severity(_StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self]


_SEVERITY_RANK = {
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class Outcome(_StrEnum):
    """Resolution states for a registered prediction."""

    CONFIRMED = "confirmed"
    FAILED = "failed"
    PARTIAL = "partial"
    VOID = "void"


def outcome_credit(outcome: str | Outcome) -> float | None:
    """Map an outcome to a Brier-score credit.

    ``partial`` receives half credit, ``void`` is excluded from scoring and
    returns ``None``. The mapping is intentionally public so reports can
    state exactly how partial hits are counted.
    """
    try:
        normalised = Outcome(str(outcome).lower())
    except ValueError as exc:
        allowed = ", ".join(item.value for item in Outcome)
        raise ValueError(f"unknown outcome {outcome!r}; expected one of {allowed}") from exc
    return {
        Outcome.CONFIRMED: 1.0,
        Outcome.PARTIAL: 0.5,
        Outcome.FAILED: 0.0,
        Outcome.VOID: None,
    }[normalised]


def validate_confidence(value: float) -> float:
    """Validate and return a probability in the closed interval [0, 1]."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence must be a number between 0 and 1") from exc
    if not 0.0 <= number <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    return number


@dataclass(slots=True)
class Claim:
    """One atomic assertion extracted from an agent draft.

    ``start`` and ``end`` are code-point offsets into the original draft so a
    user interface can highlight the exact sentence without re-searching text.
    """

    claim_id: str
    claim_type: ClaimType
    text: str
    start: int
    end: int
    confidence: float | None = None
    target: str | None = None
    metric: str | None = None
    horizon: str | None = None
    evidence_refs: list[str] = field(default_factory=list)
    qualifiers: list[str] = field(default_factory=list)
    source_sentence: str = ""

    def __post_init__(self) -> None:
        if self.confidence is not None:
            self.confidence = validate_confidence(self.confidence)
        if not self.claim_id:
            self.claim_id = new_id("claim")

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "claim_type": self.claim_type.value,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "confidence": self.confidence,
            "target": self.target,
            "metric": self.metric,
            "horizon": self.horizon,
            "evidence_refs": list(self.evidence_refs),
            "qualifiers": list(self.qualifiers),
            "source_sentence": self.source_sentence,
        }


@dataclass(slots=True)
class Violation:
    """One overclaim finding produced by a detector."""

    rule_id: str
    pattern: OverclaimPattern
    severity: Severity
    start: int
    end: int
    excerpt: str
    message: str
    suggestion: str
    claim_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "pattern": self.pattern.value,
            "severity": self.severity.value,
            "severity_rank": self.severity.rank,
            "start": self.start,
            "end": self.end,
            "excerpt": self.excerpt,
            "message": self.message,
            "suggestion": self.suggestion,
            "claim_id": self.claim_id,
        }


@dataclass(slots=True)
class GateResult:
    """The complete outcome of running one draft through the gate."""

    draft: str
    policy_id: str
    claims: list[Claim] = field(default_factory=list)
    violations: list[Violation] = field(default_factory=list)
    blocked: bool = False
    risk_score: float = 0.0
    rewritten_text: str | None = None
    rewrite_applied: bool = False
    iterations: int = 0
    adjusted_confidences: dict[str, float] = field(default_factory=dict)
    feedback_brief: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def highest_severity(self) -> Severity | None:
        if not self.violations:
            return None
        return max((item.severity for item in self.violations), key=lambda item: item.rank)

    def to_dict(self) -> dict[str, Any]:
        highest = self.highest_severity
        return {
            "draft": self.draft,
            "policy_id": self.policy_id,
            "claims": [item.to_dict() for item in self.claims],
            "violations": [item.to_dict() for item in self.violations],
            "blocked": self.blocked,
            "risk_score": round(self.risk_score, 4),
            "highest_severity": highest.value if highest else None,
            "rewritten_text": self.rewritten_text,
            "rewrite_applied": self.rewrite_applied,
            "iterations": self.iterations,
            "adjusted_confidences": dict(self.adjusted_confidences),
            "feedback_brief": self.feedback_brief,
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class Prediction:
    """An immutable prediction event stored in the ledger."""

    prediction_id: str
    agent_id: str
    domain: str
    statement: str
    confidence: float
    created_at: str
    prev_hash: str
    record_hash: str
    horizon: str = ""
    metric: str = ""
    target: str = ""
    evidence_refs: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.confidence = validate_confidence(self.confidence)

    def signing_payload(self) -> dict[str, Any]:
        """Fields covered by the ledger hash (chain fields excluded)."""
        return {
            "prediction_id": self.prediction_id,
            "agent_id": self.agent_id,
            "domain": self.domain,
            "statement": self.statement,
            "confidence": self.confidence,
            "created_at": self.created_at,
            "horizon": self.horizon,
            "metric": self.metric,
            "target": self.target,
            "evidence_refs": list(self.evidence_refs),
            "metadata": dict(self.metadata),
            "schema_version": self.schema_version,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self.signing_payload()
        payload.update({"prev_hash": self.prev_hash, "record_hash": self.record_hash})
        return payload


@dataclass(slots=True)
class Verification:
    """An append-only resolution event attached to a prediction."""

    verification_id: str
    prediction_id: str
    outcome: str
    verified_at: str
    prev_hash: str
    record_hash: str
    observed: str = ""
    note: str = ""
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        try:
            self.outcome = Outcome(str(self.outcome).lower()).value
        except ValueError as exc:
            allowed = ", ".join(item.value for item in Outcome)
            raise ValueError(f"unknown outcome {self.outcome!r}; expected one of {allowed}") from exc

    def signing_payload(self) -> dict[str, Any]:
        return {
            "verification_id": self.verification_id,
            "prediction_id": self.prediction_id,
            "outcome": self.outcome,
            "verified_at": self.verified_at,
            "observed": self.observed,
            "note": self.note,
            "schema_version": self.schema_version,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self.signing_payload()
        payload.update({"prev_hash": self.prev_hash, "record_hash": self.record_hash})
        return payload


@dataclass(slots=True)
class ReliabilityBin:
    """One equal-width bin of the reliability diagram."""

    index: int
    lower: float
    upper: float
    count: int = 0
    mean_confidence: float | None = None
    accuracy: float | None = None
    gap: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "lower": round(self.lower, 4),
            "upper": round(self.upper, 4),
            "count": self.count,
            "mean_confidence": self.mean_confidence,
            "accuracy": self.accuracy,
            "gap": self.gap,
        }


@dataclass(slots=True)
class CalibrationReport:
    """Calibration statistics over a set of resolved predictions."""

    n: int
    brier_score: float | None = None
    log_loss: float | None = None
    ece: float | None = None
    overconfidence_bias: float | None = None
    mean_confidence: float | None = None
    accuracy: float | None = None
    bins: list[ReliabilityBin] = field(default_factory=list)
    n_bins: int = 10
    computed_at: str = field(default_factory=iso_now)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def has_data(self) -> bool:
        return self.n > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "brier_score": self.brier_score,
            "log_loss": self.log_loss,
            "ece": self.ece,
            "overconfidence_bias": self.overconfidence_bias,
            "mean_confidence": self.mean_confidence,
            "accuracy": self.accuracy,
            "n_bins": self.n_bins,
            "bins": [item.to_dict() for item in self.bins],
            "computed_at": self.computed_at,
            "meta": dict(self.meta),
        }


@dataclass(slots=True)
class AuditReport:
    """Result of verifying the ledger hash chain."""

    ok: bool
    event_count: int
    prediction_count: int
    verification_count: int
    head_hash: str
    first_broken_seq: int | None = None
    errors: list[str] = field(default_factory=list)
    checked_at: str = field(default_factory=iso_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "event_count": self.event_count,
            "prediction_count": self.prediction_count,
            "verification_count": self.verification_count,
            "head_hash": self.head_hash,
            "first_broken_seq": self.first_broken_seq,
            "errors": list(self.errors),
            "checked_at": self.checked_at,
        }
