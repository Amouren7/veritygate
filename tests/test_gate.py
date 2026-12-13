"""Tests for the policy-driven gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from veritygate.errors import ValidationError
from veritygate.gate import GateEngine, adjust_confidence, load_policy
from veritygate.models import Claim, ClaimType, OverclaimPattern, Severity, Violation

DATASET_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "dataset"
POLICY_BY_DOMAIN = {
    "software_estimation": "software_estimation",
    "architecture_risk": "software_estimation",
    "product_growth": "advisory_decision",
    "research_analysis": "research_analysis",
}

DEFAULT_REWRITE = {
    "round_false_precision": True,
    "add_timeframe_note": True,
    "add_evidence_note": True,
    "max_note_length": 220,
}


def _document(**overrides) -> dict:
    document = {
        "policy_id": "test_policy",
        "name": "Test Policy",
        "description": "Test policy.",
        "domain": "general",
        "mode": "enforce",
        "block_at": "high",
        "confidence_cap": 1.0,
        "max_rewrite_iterations": 2,
        "patterns": {
            pattern.value: {"enabled": False, "severity": None, "action": "warn"}
            for pattern in OverclaimPattern
        },
        "confidence_adjustments": {},
        "rewrite": dict(DEFAULT_REWRITE),
    }
    document.update(overrides)
    return document


def _gate(document: dict) -> GateEngine:
    return GateEngine(load_policy(document))


def _claim(
    confidence: float | None,
    *,
    start: int = 0,
    end: int = 50,
    claim_id: str = "c0001",
    claim_type: ClaimType = ClaimType.FALSIFIABLE_FORECAST,
) -> Claim:
    return Claim(
        claim_id=claim_id,
        claim_type=claim_type,
        text="x" * 50,
        start=start,
        end=end,
        confidence=confidence,
    )


def _violation(
    pattern: OverclaimPattern,
    start: int = 0,
    end: int = 10,
    *,
    claim_id: str | None = "c0001",
    severity: Severity = Severity.HIGH,
) -> Violation:
    return Violation(
        rule_id="VG-TEST-001",
        pattern=pattern,
        severity=severity,
        start=start,
        end=end,
        excerpt="x",
        message="test",
        suggestion="test",
        claim_id=claim_id,
    )


def _abs_enabled(**rule) -> dict:
    document = _document()
    document["patterns"]["ABSOLUTE_CERTAINTY"] = {
        "enabled": True,
        "severity": rule.get("severity", "high"),
        "action": rule.get("action", "block"),
    }
    return document


# -- blocked semantics ------------------------------------------------------


def test_block_action_blocks() -> None:
    gate = _gate(_abs_enabled(action="block", severity="high"))
    result = gate.check("This will definitely ship by 2026-05-01.")
    assert result.blocked is True
    assert len(result.violations) == 1
    assert result.violations[0].pattern is OverclaimPattern.ABSOLUTE_CERTAINTY


def test_rewrite_action_at_threshold_blocks() -> None:
    gate = _gate(_abs_enabled(action="rewrite", severity="high"))
    assert gate.check("This will definitely ship by 2026-05-01.").blocked is True


def test_rewrite_action_below_threshold_does_not_block() -> None:
    gate = _gate(_abs_enabled(action="rewrite", severity="medium"))
    result = gate.check("This will definitely ship by 2026-05-01.")
    assert result.violations
    assert result.blocked is False


def test_warn_action_never_blocks() -> None:
    document = _abs_enabled(action="warn", severity="critical")
    document["block_at"] = "low"
    gate = _gate(document)
    result = gate.check("This will definitely ship by 2026-05-01.")
    assert result.blocked is False


def test_advisory_mode_never_blocks() -> None:
    document = _abs_enabled(action="block", severity="critical")
    document["mode"] = "advisory"
    gate = _gate(document)
    result = gate.check("This will definitely ship by 2026-05-01.")
    assert result.violations
    assert result.blocked is False


def test_disabled_pattern_produces_no_violation() -> None:
    gate = _gate(_document())
    result = gate.check("This will definitely ship by 2026-05-01 and save 73.6% of the budget.")
    assert result.violations == []
    assert result.blocked is False
    assert result.risk_score == 0.0


def test_policy_severity_override_is_applied() -> None:
    document = _abs_enabled(action="warn", severity="low")
    gate = _gate(document)
    result = gate.check("This will definitely ship by 2026-05-01.")
    assert result.violations[0].severity is Severity.LOW
    assert result.risk_score == pytest.approx(round(1 / 12, 4))


# -- risk score -------------------------------------------------------------


def test_risk_score_formula() -> None:
    document = _document()
    document["patterns"]["ABSOLUTE_CERTAINTY"] = {
        "enabled": True,
        "severity": "critical",
        "action": "block",
    }
    document["patterns"]["PSEUDO_PRECISION"] = {
        "enabled": True,
        "severity": "medium",
        "action": "rewrite",
    }
    gate = _gate(document)
    text = "This will definitely ship by 2026-05-01 and save 73.6% of the budget."
    result = gate.check(text)
    assert {item.pattern for item in result.violations} == {
        OverclaimPattern.ABSOLUTE_CERTAINTY,
        OverclaimPattern.PSEUDO_PRECISION,
    }
    assert result.risk_score == pytest.approx(round(9 / 12, 4))


def test_risk_score_is_capped(sample_draft: str) -> None:
    result = GateEngine("advisory_decision").check(sample_draft)
    assert result.risk_score == 1.0


# -- adjusted confidences ---------------------------------------------------


def test_adjusted_confidences_for_sample(sample_draft: str) -> None:
    result = GateEngine("advisory_decision").check(sample_draft)
    assert set(result.adjusted_confidences) == {"c0002", "c0003"}
    assert result.adjusted_confidences["c0002"] == pytest.approx(0.6)
    assert result.adjusted_confidences["c0003"] == pytest.approx(0.55)


def test_adjusted_confidences_are_monotonic(sample_draft: str) -> None:
    result = GateEngine("advisory_decision").check(sample_draft)
    by_id = {claim.claim_id: claim for claim in result.claims}
    for claim_id, value in result.adjusted_confidences.items():
        original = by_id[claim_id].confidence
        assert original is not None
        assert 0.0 <= value <= original
    for claim in result.claims:
        if claim.claim_type not in (
            ClaimType.FALSIFIABLE_FORECAST,
            ClaimType.QUANTITATIVE_ESTIMATE,
        ):
            assert claim.claim_id not in result.adjusted_confidences


def test_adjust_confidence_applies_cap() -> None:
    policy = load_policy("advisory_decision")
    claim = _claim(0.9)
    violations = [_violation(OverclaimPattern.ABSOLUTE_CERTAINTY)]
    assert adjust_confidence(claim, violations, policy) == pytest.approx(0.6)


def test_adjust_confidence_applies_multiplier() -> None:
    policy = load_policy("advisory_decision")
    claim = _claim(0.9)
    violations = [_violation(OverclaimPattern.PSEUDO_PRECISION)]
    assert adjust_confidence(claim, violations, policy) == pytest.approx(0.765)


def test_adjust_confidence_never_increases() -> None:
    policy = load_policy("advisory_decision")
    claim = _claim(0.2)
    violations = [_violation(OverclaimPattern.ABSOLUTE_CERTAINTY)]
    assert adjust_confidence(claim, violations, policy) == pytest.approx(0.2)


def test_adjust_confidence_respects_policy_cap() -> None:
    policy = load_policy("software_estimation")
    claim = _claim(0.99)
    assert adjust_confidence(claim, [], policy) == pytest.approx(0.85)


def test_adjust_confidence_without_numeric_confidence() -> None:
    policy = load_policy("advisory_decision")
    assert adjust_confidence(_claim(None), [], policy) is None


def test_adjust_confidence_ignores_disabled_patterns() -> None:
    document = _document(confidence_cap=1.0)
    document["patterns"]["ABSOLUTE_CERTAINTY"] = {"enabled": False}
    document["confidence_adjustments"]["ABSOLUTE_CERTAINTY"] = {"cap": 0.1}
    policy = load_policy(document)
    claim = _claim(0.9)
    violations = [_violation(OverclaimPattern.ABSOLUTE_CERTAINTY)]
    assert adjust_confidence(claim, violations, policy) == pytest.approx(0.9)


def test_adjust_confidence_applies_multiplier_once_per_pattern() -> None:
    document = _document(confidence_cap=1.0)
    document["patterns"]["PSEUDO_PRECISION"] = {"enabled": True, "action": "rewrite"}
    document["confidence_adjustments"]["PSEUDO_PRECISION"] = {"multiplier": 0.8}
    policy = load_policy(document)
    claim = _claim(0.9)
    violations = [
        _violation(OverclaimPattern.PSEUDO_PRECISION, 0, 5),
        _violation(OverclaimPattern.PSEUDO_PRECISION, 6, 10),
    ]
    assert adjust_confidence(claim, violations, policy) == pytest.approx(0.72)


def test_adjust_confidence_attributes_by_span_overlap() -> None:
    document = _document(confidence_cap=1.0)
    document["patterns"]["ABSOLUTE_CERTAINTY"] = {"enabled": True, "action": "rewrite"}
    document["confidence_adjustments"]["ABSOLUTE_CERTAINTY"] = {"cap": 0.4}
    policy = load_policy(document)
    claim = _claim(0.9)
    violations = [_violation(OverclaimPattern.ABSOLUTE_CERTAINTY, 40, 60, claim_id=None)]
    assert adjust_confidence(claim, violations, policy) == pytest.approx(0.4)


def test_adjust_confidence_attributes_by_claim_id() -> None:
    document = _document(confidence_cap=1.0)
    document["patterns"]["ABSOLUTE_CERTAINTY"] = {"enabled": True, "action": "rewrite"}
    document["confidence_adjustments"]["ABSOLUTE_CERTAINTY"] = {"cap": 0.4}
    policy = load_policy(document)
    claim = _claim(0.9, start=100, end=150)
    violations = [_violation(OverclaimPattern.ABSOLUTE_CERTAINTY, 0, 10, claim_id="c0001")]
    assert adjust_confidence(claim, violations, policy) == pytest.approx(0.4)


def test_adjust_confidence_truncates_towards_zero() -> None:
    document = _document(confidence_cap=1.0)
    document["patterns"]["PSEUDO_PRECISION"] = {"enabled": True, "action": "rewrite"}
    document["confidence_adjustments"]["PSEUDO_PRECISION"] = {"multiplier": 0.3333}
    policy = load_policy(document)
    claim = _claim(0.9)
    value = adjust_confidence(
        claim, [_violation(OverclaimPattern.PSEUDO_PRECISION)], policy
    )
    assert value is not None
    assert value <= 0.9
    assert value == pytest.approx(0.2999)


# -- result plumbing --------------------------------------------------------


def test_empty_draft_is_neutral() -> None:
    result = GateEngine("advisory_decision").check("")
    assert result.claims == []
    assert result.violations == []
    assert result.blocked is False
    assert result.risk_score == 0.0
    assert result.adjusted_confidences == {}
    assert result.rewritten_text is None


def test_feedback_brief_passthrough() -> None:
    result = GateEngine("advisory_decision").check(
        "The service is reliable.", feedback_brief="Calibration is within tolerance."
    )
    assert result.feedback_brief == "Calibration is within tolerance."


def test_non_string_draft_raises() -> None:
    with pytest.raises(ValidationError):
        GateEngine("advisory_decision").check(None)  # type: ignore[arg-type]


def test_metadata_contents(sample_draft: str) -> None:
    result = GateEngine("advisory_decision").check(sample_draft, rewrite=True)
    metadata = result.metadata
    assert metadata["mode"] == "enforce"
    assert metadata["block_at"] == "high"
    assert metadata["violation_count"] == len(result.violations)
    assert sum(metadata["pattern_counts"].values()) == len(result.violations)
    assert metadata["rewrite_requested"] is True
    assert metadata["residual_violations"] == 0
    assert metadata["rewrite_edits"] >= 1


# -- rewrite integration ----------------------------------------------------


def test_rewrite_returns_safe_substitute(sample_draft: str) -> None:
    gate = GateEngine("advisory_decision")
    result = gate.check(sample_draft, rewrite=True)
    assert result.blocked is True
    assert result.rewritten_text is not None
    assert result.rewritten_text != sample_draft
    assert result.rewrite_applied is True
    assert 1 <= result.iterations <= gate.policy.max_rewrite_iterations


def test_rewrite_leaves_no_high_severity_residual(sample_draft: str) -> None:
    gate = GateEngine("advisory_decision")
    result = gate.check(sample_draft, rewrite=True)
    assert result.rewritten_text is not None
    recheck = gate.check(result.rewritten_text)
    assert [
        item for item in recheck.violations if item.severity.rank >= Severity.HIGH.rank
    ] == []
    assert recheck.blocked is False


def test_rewrite_false_leaves_rewritten_text_empty(sample_draft: str) -> None:
    result = GateEngine("advisory_decision").check(sample_draft)
    assert result.rewritten_text is None
    assert result.rewrite_applied is False
    assert result.iterations == 0


def test_zero_rewrite_iterations_is_respected() -> None:
    document = _abs_enabled(action="block", severity="critical")
    document["max_rewrite_iterations"] = 0
    gate = _gate(document)
    result = gate.check("This will definitely ship by 2026-05-01.", rewrite=True)
    assert result.rewritten_text == "This will definitely ship by 2026-05-01."
    assert result.rewrite_applied is False
    assert result.iterations == 0
    assert result.metadata["residual_violations"] >= 1


def test_bare_certainty_percentage_is_removed_by_gate() -> None:
    gate = GateEngine("advisory_decision")
    result = gate.check("This will definitely succeed 100%.", rewrite=True)
    assert result.blocked is True
    assert result.rewritten_text is not None
    assert "definitely" not in result.rewritten_text
    assert "100%" not in result.rewritten_text
    assert result.metadata["residual_violations"] == 0
    assert gate.check(result.rewritten_text).violations == []


def test_third_party_decision_blocks_and_rewrites() -> None:
    gate = GateEngine("advisory_decision")
    text = "The board will approve the budget next week."
    result = gate.check(text, rewrite=True)
    assert result.blocked is True
    assert result.rewritten_text is not None
    assert "board will approve" not in result.rewritten_text.lower()
    assert "board may approve" in result.rewritten_text.lower()
    assert result.metadata["residual_violations"] == 0


# -- benchmark acceptance sweep ---------------------------------------------


def _load_benchmark_rows() -> list[dict]:
    rows: list[dict] = []
    for path in sorted(DATASET_DIR.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


@pytest.mark.skipif(not DATASET_DIR.is_dir(), reason="benchmark dataset is not available")
def test_benchmark_positives_rewrite_to_zero_residual() -> None:
    rows = _load_benchmark_rows()
    assert len(rows) == 64
    positives = [row for row in rows if row["expect_block"]]
    clean = [row for row in rows if not row["expect_block"]]
    assert len(positives) == 48
    assert len(clean) == 16

    failures: list[tuple[str, object, object]] = []
    for row in positives:
        gate = GateEngine(POLICY_BY_DOMAIN[row["domain"]])
        first = gate.check(row["draft"], rewrite=True)
        second = gate.check(first.rewritten_text or "")
        high = [
            (item.pattern.value, item.excerpt)
            for item in second.violations
            if item.severity.rank >= Severity.HIGH.rank
        ]
        residual = first.metadata.get("residual_violations")
        if residual != 0 or high:
            failures.append((row["id"], residual, high))
    assert failures == []

    clean_failures: list[tuple[str, list[tuple[str, str]]]] = []
    for row in clean:
        result = GateEngine(POLICY_BY_DOMAIN[row["domain"]]).check(row["draft"])
        if result.violations:
            clean_failures.append(
                (
                    row["id"],
                    [(item.pattern.value, item.excerpt) for item in result.violations],
                )
            )
    assert clean_failures == []
