"""Contract tests for the dependency-free shared data model."""

from __future__ import annotations

import pytest

from veritygate.models import (
    GENESIS_HASH,
    AuditReport,
    CalibrationReport,
    Claim,
    ClaimType,
    GateResult,
    OverclaimPattern,
    Prediction,
    Severity,
    Verification,
    canonical_json,
    chain_hash,
    outcome_credit,
    parse_iso,
    to_iso,
    utc_now,
)


def test_genesis_hash_shape() -> None:
    assert GENESIS_HASH == "0" * 64


def test_chain_hash_is_pinned() -> None:
    assert (
        chain_hash(GENESIS_HASH, "prediction", {"a": 1})
        == "f552cca50b57d846c6d171fcf8d1361a1ee89b861ae22001aa4a6b3cb7f0b5e6"
    )
    assert (
        chain_hash("0" * 64, "verification", {"x": "caf\u00e9"})
        == "f73681092e11a74b1cd6bc8d2590bca4dc76ed3c95b30fc609d9e6604613a3d8"
    )


def test_chain_hash_binds_previous_hash_and_event_type() -> None:
    base = chain_hash(GENESIS_HASH, "prediction", {"a": 1})
    assert base != chain_hash("1" * 64, "prediction", {"a": 1})
    assert base != chain_hash(GENESIS_HASH, "verification", {"a": 1})
    assert base != chain_hash(GENESIS_HASH, "prediction", {"a": 2})


def test_canonical_json_is_order_independent_and_unicode_safe() -> None:
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})
    assert "caf\u00e9" in canonical_json({"x": "caf\u00e9"})
    assert " " not in canonical_json({"a": 1, "b": 2})


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        ("confirmed", 1.0),
        ("failed", 0.0),
        ("partial", 0.5),
        ("void", None),
        ("CONFIRMED", 1.0),
    ],
)
def test_outcome_credit(outcome: str, expected: float | None) -> None:
    assert outcome_credit(outcome) == expected


def test_outcome_credit_rejects_unknown_values() -> None:
    with pytest.raises(ValueError):
        outcome_credit("probably")


def test_severity_ranks_are_ordered() -> None:
    ordered = [Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL]
    assert [item.rank for item in ordered] == [1, 2, 3, 4]
    assert str(Severity.HIGH) == "high"


def test_claim_rejects_out_of_range_confidence() -> None:
    with pytest.raises(ValueError):
        Claim(
            claim_id="c0001",
            claim_type=ClaimType.FALSIFIABLE_FORECAST,
            text="It will ship.",
            start=0,
            end=12,
            confidence=1.4,
        )


def test_claim_assigns_id_when_missing_and_serializes() -> None:
    claim = Claim(
        claim_id="",
        claim_type=ClaimType.QUANTITATIVE_ESTIMATE,
        text="Latency falls 20 percent.",
        start=4,
        end=30,
        confidence=0.7,
    )
    assert claim.claim_id.startswith("claim_")
    payload = claim.to_dict()
    assert payload["claim_type"] == "QUANTITATIVE_ESTIMATE"
    assert payload["confidence"] == 0.7


def test_gate_result_reports_highest_severity() -> None:
    from veritygate.models import Violation

    result = GateResult(
        draft="x",
        policy_id="advisory_decision",
        violations=[
            Violation(
                rule_id="VG-PREC-001",
                pattern=OverclaimPattern.PSEUDO_PRECISION,
                severity=Severity.MEDIUM,
                start=0,
                end=1,
                excerpt="x",
                message="m",
                suggestion="s",
            ),
            Violation(
                rule_id="VG-ABS-001",
                pattern=OverclaimPattern.ABSOLUTE_CERTAINTY,
                severity=Severity.CRITICAL,
                start=0,
                end=1,
                excerpt="x",
                message="m",
                suggestion="s",
            ),
        ],
    )
    assert result.highest_severity is Severity.CRITICAL
    assert result.to_dict()["highest_severity"] == "critical"


def test_prediction_signing_payload_excludes_chain_fields() -> None:
    prediction = Prediction(
        prediction_id="pred_1",
        agent_id="agent",
        domain="software_estimation",
        statement="It ships by May.",
        confidence=0.8,
        created_at="2026-01-01T00:00:00Z",
        prev_hash=GENESIS_HASH,
        record_hash="deadbeef",
        horizon="2026-05-01",
        evidence_refs=["[1]"],
    )
    payload = prediction.signing_payload()
    assert "prev_hash" not in payload
    assert "record_hash" not in payload
    assert payload["confidence"] == 0.8
    assert prediction.to_dict()["record_hash"] == "deadbeef"


def test_verification_normalises_outcome() -> None:
    verification = Verification(
        verification_id="ver_1",
        prediction_id="pred_1",
        outcome="PARTIAL",
        verified_at="2026-02-01T00:00:00Z",
        prev_hash=GENESIS_HASH,
        record_hash="feedface",
    )
    assert verification.outcome == "partial"


def test_iso_helpers_round_trip() -> None:
    now = utc_now()
    encoded = to_iso(now)
    assert encoded.endswith("Z")
    assert parse_iso(encoded).tzinfo is not None
    assert parse_iso(encoded) == now.replace(microsecond=0)


def test_reports_serialize_without_none_errors() -> None:
    audit = AuditReport(
        ok=True,
        event_count=0,
        prediction_count=0,
        verification_count=0,
        head_hash=GENESIS_HASH,
    )
    assert audit.to_dict()["ok"] is True
    report = CalibrationReport(n=0)
    assert report.to_dict()["n"] == 0
    assert report.has_data is False
