"""Cross-module integration tests.

These tests exercise the full VerityGate loop through the public modules:
draft -> claims -> gate decision -> safe rewrite -> ledger -> verification ->
calibration -> feedback brief. They complement the module-level suites.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from veritygate.calibration import CalibrationEngine, CalibrationFeedbackInjector
from veritygate.gate import GateEngine, builtin_policy_ids, load_policy
from veritygate.ledger import Ledger


def _register_resolved(
    ledger: Ledger,
    *,
    agent_id: str = "integration-agent",
    domain: str = "product_growth",
    confidence: float = 0.95,
    outcome: str = "failed",
    count: int = 1,
) -> list[str]:
    ids: list[str] = []
    horizon = (date.today() - timedelta(days=3)).isoformat()
    for index in range(count):
        prediction = ledger.register_prediction(
            statement=f"Integration forecast {index} for the launch.",
            confidence=confidence,
            horizon=horizon,
            domain=domain,
            agent_id=agent_id,
            metric="adoption",
            target="launch",
            evidence_refs=["[integration]"],
        )
        ledger.verify_prediction(
            prediction.prediction_id,
            outcome,
            observed="Synthetic verification used by the integration suite.",
        )
        ids.append(prediction.prediction_id)
    return ids


def test_full_closed_loop(tmp_path, sample_draft):
    ledger = Ledger(tmp_path / "loop.db")
    try:
        engine = GateEngine("advisory_decision")
        result = engine.check(sample_draft, rewrite=True)

        assert result.claims, "the extractor must return claims for a substantive draft"
        assert result.violations, "an overclaiming draft must produce violations"
        assert result.blocked is True
        assert result.rewritten_text
        assert result.rewritten_text != sample_draft
        assert result.adjusted_confidences
        assert all(0.0 <= value <= 1.0 for value in result.adjusted_confidences.values())

        _register_resolved(ledger, confidence=0.95, outcome="failed", count=4)
        _register_resolved(ledger, confidence=0.8, outcome="confirmed", count=2)

        report = CalibrationEngine(ledger).report(agent_id="integration-agent")
        assert report.n == 6
        assert report.brier_score is not None
        assert report.ece is not None
        assert report.overconfidence_bias is not None
        assert report.overconfidence_bias > 0.3

        brief = CalibrationFeedbackInjector(ledger, min_samples=5).brief("integration-agent")
        assert "overconfidence gap" in brief
        assert "Lower stated confidence" in brief

        audit = ledger.audit()
        assert audit.ok is True
        assert audit.event_count == 12
        assert audit.prediction_count == 6
        assert audit.verification_count == 6

        exported = tmp_path / "export.jsonl"
        assert ledger.export_jsonl(exported) == 12
        lines = exported.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 12
    finally:
        ledger.close()


@pytest.mark.parametrize("policy_id", builtin_policy_ids())
def test_every_builtin_policy_pack_is_usable(policy_id, clean_draft, sample_draft):
    policy = load_policy(policy_id)
    assert policy.policy_id == policy_id
    assert 0.0 < policy.confidence_cap <= 1.0

    engine = GateEngine(policy)
    clean = engine.check(clean_draft, rewrite=True)
    assert clean.blocked is False
    assert clean.violations == []

    risky = engine.check(sample_draft, rewrite=True)
    assert risky.violations, f"policy {policy_id} failed to flag an obvious overclaim draft"
    if risky.blocked:
        assert risky.rewritten_text is not None


def test_due_predictions_feed_the_verification_queue(tmp_path):
    ledger = Ledger(tmp_path / "due.db")
    try:
        past = (date.today() - timedelta(days=2)).isoformat()
        future = (date.today() + timedelta(days=30)).isoformat()
        due = ledger.register_prediction(
            statement="The staged rollout reaches 10 percent adoption in two weeks.",
            confidence=0.7,
            horizon=past,
            domain="product_growth",
        )
        ledger.register_prediction(
            statement="The next release ships within one quarter.",
            confidence=0.6,
            horizon=future,
            domain="software_estimation",
        )

        due_items = ledger.list_due()
        assert [item["prediction_id"] for item in due_items] == [due.prediction_id]
        assert due_items[0]["status"] == "pending"
        assert due_items[0]["due"] is True

        ledger.verify_prediction(due.prediction_id, "partial", observed="Reached 6 percent.")
        assert ledger.list_due() == []
        record = ledger.get_prediction(due.prediction_id)
        assert record is not None
        assert record["status"] == "partial"
        assert record["outcome_credit"] == 0.5
    finally:
        ledger.close()


def test_feedback_escalates_from_no_data_to_actionable(tmp_path):
    ledger = Ledger(tmp_path / "feedback.db")
    try:
        injector = CalibrationFeedbackInjector(ledger, min_samples=5)
        empty = injector.brief("fresh-agent")
        assert "No resolved predictions are on record" in empty

        _register_resolved(ledger, agent_id="fresh-agent", confidence=0.9, outcome="confirmed", count=1)
        insufficient = injector.brief("fresh-agent")
        assert "below the 5-sample threshold" in insufficient

        _register_resolved(ledger, agent_id="fresh-agent", confidence=0.95, outcome="failed", count=5)
        actionable = injector.brief("fresh-agent")
        assert "overconfidence gap" in actionable
        assert "Lower stated confidence" in actionable

        section = injector.prompt_section("fresh-agent")
        assert section.startswith("## Calibration feedback")
        assert "overconfidence gap" in section
    finally:
        ledger.close()


def test_rewrite_is_safe_to_deliver_again(clean_draft):
    engine = GateEngine("advisory_decision")
    result = engine.check(clean_draft, rewrite=True)
    assert result.rewritten_text is None or result.rewritten_text == clean_draft
    assert result.blocked is False
