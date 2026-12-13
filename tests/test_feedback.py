"""Tests for the calibration feedback injector.

The injector must render one deterministic English brief for the five documented
cases and wrap it in a ``## Calibration feedback`` prompt section. No emoji, no
timestamps, no randomness.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from veritygate.calibration import CalibrationEngine, CalibrationFeedbackInjector
from veritygate.ledger import Ledger

NOW = datetime(2026, 3, 1, 12, 0, 0, tzinfo=timezone.utc)
CREATED = "2026-02-01T00:00:00Z"
VERIFIED = "2026-02-25T00:00:00Z"


def _add_rows(
    ledger: Ledger,
    rows: list[tuple[float, str | None]],
    *,
    agent_id: str = "default",
    domain: str = "general",
) -> None:
    """Append predictions and their verifications to an open ledger."""
    for index, (confidence, outcome) in enumerate(rows):
        prediction = ledger.register_prediction(
            statement=f"Forecast {index} for calibration feedback.",
            confidence=confidence,
            agent_id=agent_id,
            domain=domain,
            created_at=CREATED,
            horizon="2026-02-20",
        )
        if outcome is not None:
            ledger.verify_prediction(
                prediction.prediction_id, outcome, verified_at=VERIFIED
            )


def _build(
    tmp_path: Path,
    rows: list[tuple[float, str | None]],
    *,
    agent_id: str = "default",
    domain: str = "general",
    name: str = "feedback.db",
) -> Ledger:
    ledger = Ledger(tmp_path / name, clock=lambda: NOW)
    _add_rows(ledger, rows, agent_id=agent_id, domain=domain)
    return ledger


def _injector(ledger: Ledger, **kwargs) -> CalibrationFeedbackInjector:
    kwargs.setdefault("clock", lambda: NOW)
    return CalibrationFeedbackInjector(ledger, **kwargs)


def test_brief_for_no_data(tmp_path: Path) -> None:
    ledger = _build(tmp_path, [])
    try:
        brief = _injector(ledger).brief()
        assert "No resolved predictions are on record" in brief
        assert "all agents" in brief
        assert "Brier" not in brief
        assert brief.isascii()
    finally:
        ledger.close()


def test_pending_predictions_still_count_as_no_data(tmp_path: Path) -> None:
    ledger = _build(tmp_path, [(0.9, None), (0.7, None)])
    try:
        brief = _injector(ledger).brief()
        assert "No resolved predictions are on record" in brief
    finally:
        ledger.close()


def test_brief_below_sample_threshold(tmp_path: Path) -> None:
    ledger = _build(tmp_path, [(0.9, "confirmed"), (0.8, "failed")])
    try:
        brief = _injector(ledger).brief()
        assert "below the 5-sample threshold" in brief
        assert "Only 2 resolved predictions are on record" in brief

        custom = _injector(ledger, min_samples=3).brief()
        assert "below the 3-sample threshold" in custom

        single = _build(tmp_path, [(0.9, "confirmed")], name="single.db")
        try:
            single_brief = _injector(single).brief()
            assert "below the 5-sample threshold" in single_brief
            assert "Only 1 resolved prediction is on record" in single_brief
        finally:
            single.close()
    finally:
        ledger.close()


def test_brief_for_overconfidence(tmp_path: Path) -> None:
    ledger = _build(tmp_path, [(0.9, "failed")] * 5)
    try:
        brief = _injector(ledger).brief()
        assert "overconfidence gap" in brief
        assert "Lower stated confidence" in brief
        assert "90 percentage points" in brief
        assert "Brier 0.81" in brief
        assert "ECE 0.90" in brief
        assert "underconfidence" not in brief
        assert brief.isascii()
    finally:
        ledger.close()


def test_brief_for_underconfidence(tmp_path: Path) -> None:
    ledger = _build(tmp_path, [(0.5, "confirmed")] * 5)
    try:
        brief = _injector(ledger).brief()
        assert "underconfidence gap" in brief
        assert "50 percentage points" in brief
        assert "Brier 0.25" in brief
        assert "ECE 0.50" in brief
        assert "overconfidence" not in brief
        assert brief.isascii()
    finally:
        ledger.close()


def test_brief_for_calibrated_data(tmp_path: Path) -> None:
    ledger = _build(tmp_path, [(0.8, "confirmed")] * 4 + [(0.8, "failed")])
    try:
        brief = _injector(ledger).brief()
        assert "Calibration is within" in brief
        assert "0 percentage points" in brief
        assert "Brier 0.16" in brief
        assert "ECE 0.00" in brief
        assert "gap" in brief
        assert brief.isascii()
    finally:
        ledger.close()


def test_thresholds_are_configurable(tmp_path: Path) -> None:
    small_positive = [
        (0.51, "confirmed"),
        (0.51, "confirmed"),
        (0.5, "failed"),
        (0.5, "failed"),
    ]
    ledger = _build(tmp_path, small_positive)
    try:
        within = _injector(ledger, min_samples=4).brief()
        assert "Calibration is within" in within

        strict = _injector(
            ledger, min_samples=4, overconfidence_threshold=0.002
        ).brief()
        assert "overconfidence gap" in strict
        assert "Calibration is within" not in strict
    finally:
        ledger.close()

    small_negative = [
        (0.49, "confirmed"),
        (0.49, "confirmed"),
        (0.5, "failed"),
        (0.5, "failed"),
    ]
    ledger = _build(tmp_path, small_negative, name="negative.db")
    try:
        within = _injector(ledger, min_samples=4).brief()
        assert "Calibration is within" in within

        strict = _injector(
            ledger, min_samples=4, underconfidence_threshold=-0.002
        ).brief()
        assert "underconfidence gap" in strict
        assert "Calibration is within" not in strict
    finally:
        ledger.close()


def test_single_sample_is_reported_when_threshold_is_one(tmp_path: Path) -> None:
    ledger = _build(tmp_path, [(0.9, "failed")])
    try:
        brief = _injector(ledger, min_samples=1).brief()
        assert "overconfidence gap" in brief
        assert "below the" not in brief
    finally:
        ledger.close()


def test_window_days_override_changes_the_sample(tmp_path: Path) -> None:
    ledger = _build(tmp_path, [(0.9, "failed")] * 5)
    try:
        injector = _injector(ledger)
        assert "overconfidence gap" in injector.brief(window_days=7)
        short = injector.brief(window_days=2)
        assert "No resolved predictions are on record" in short
        assert "last 2 days" in short
    finally:
        ledger.close()


def test_agent_scoping(tmp_path: Path) -> None:
    alpha = _build(tmp_path, [(0.9, "failed")] * 5, agent_id="alpha", name="alpha.db")
    beta = Ledger(tmp_path / "beta.db", clock=lambda: NOW)
    try:
        for index, outcome in enumerate(["confirmed", "confirmed", "confirmed", "confirmed", "failed"]):
            prediction = beta.register_prediction(
                statement=f"Beta forecast {index}.",
                confidence=0.8,
                agent_id="beta",
                created_at=CREATED,
                horizon="2026-02-20",
            )
            beta.verify_prediction(prediction.prediction_id, outcome, verified_at=VERIFIED)

        alpha_brief = _injector(alpha).brief("alpha")
        beta_brief = _injector(beta).brief("beta")
        assert "agent 'alpha'" in alpha_brief
        assert "overconfidence gap" in alpha_brief
        assert "agent 'beta'" in beta_brief
        assert "Calibration is within" in beta_brief
        assert alpha_brief != beta_brief

        missing = _injector(alpha).brief("gamma")
        assert "No resolved predictions are on record" in missing
        assert "agent 'gamma'" in missing
    finally:
        alpha.close()
        beta.close()


def test_domain_scope_uses_only_that_domain(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "domains.db", clock=lambda: NOW)
    try:
        _add_rows(ledger, [(0.9, "failed")] * 5, domain="software_estimation")
        _add_rows(
            ledger,
            [(0.8, "confirmed")] * 4 + [(0.8, "failed")],
            domain="product_growth",
        )
        injector = _injector(ledger)

        software = injector.brief(domain="software_estimation")
        assert "overconfidence gap" in software
        assert "across 5 resolved predictions" in software
        assert "90 percentage points" in software
        assert "Brier 0.81" in software
        assert "Brier 0.16" not in software

        growth = injector.brief(domain="product_growth")
        assert "Calibration is within" in growth
        assert "across 5 resolved predictions" in growth
        assert "0 percentage points" in growth
        assert "Brier 0.16" in growth
        assert "overconfidence gap" not in growth

        everything = injector.brief()
        assert "across 10 resolved predictions" in everything
        assert "45 percentage points" in everything
        assert everything == injector.brief(domain=None)

        section = injector.prompt_section(domain="software_estimation")
        assert section.startswith("## Calibration feedback")
        assert "across 5 resolved predictions" in section
        assert "Brier 0.81" in section

        missing = injector.brief(domain="research_analysis")
        assert "No resolved predictions are on record" in missing
        assert "Brier" not in missing
    finally:
        ledger.close()


def test_domain_scope_combines_with_agent_scope(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "domain-agent.db", clock=lambda: NOW)
    try:
        _add_rows(
            ledger,
            [(0.9, "failed")] * 5,
            agent_id="alpha",
            domain="software_estimation",
        )
        _add_rows(
            ledger,
            [(0.8, "confirmed")] * 4 + [(0.8, "failed")],
            agent_id="beta",
            domain="software_estimation",
        )
        injector = _injector(ledger)

        alpha = injector.brief("alpha", domain="software_estimation")
        assert "agent 'alpha'" in alpha
        assert "overconfidence gap" in alpha
        assert "across 5 resolved predictions" in alpha

        beta = injector.brief("beta", domain="software_estimation")
        assert "agent 'beta'" in beta
        assert "Calibration is within" in beta
        assert "across 5 resolved predictions" in beta

        wrong_scope = injector.brief("alpha", domain="product_growth")
        assert "No resolved predictions are on record" in wrong_scope
    finally:
        ledger.close()


def test_prompt_section_wraps_the_brief(tmp_path: Path) -> None:
    ledger = _build(tmp_path, [(0.9, "failed")] * 5)
    empty_ledger = _build(tmp_path, [], name="empty.db")
    try:
        injector = _injector(ledger)
        brief = injector.brief()
        section = injector.prompt_section()
        assert section.startswith("## Calibration feedback")
        assert brief in section
        assert section.endswith("\n")
        assert section.isascii()
        assert "not audience-facing evidence" in section

        empty = _injector(empty_ledger)
        assert "## Calibration feedback" in empty.prompt_section()
        assert "No resolved predictions are on record" in empty.prompt_section()
    finally:
        ledger.close()
        empty_ledger.close()


def test_brief_is_deterministic(tmp_path: Path) -> None:
    ledger = _build(tmp_path, [(0.9, "failed")] * 5)
    try:
        injector = _injector(ledger)
        first = injector.brief()
        second = injector.brief()
        assert first == second
        assert _injector(ledger).brief() == first
        assert injector.prompt_section() == injector.prompt_section()
    finally:
        ledger.close()


def test_injector_accepts_an_engine(tmp_path: Path) -> None:
    ledger = _build(tmp_path, [(0.9, "failed")] * 5)
    try:
        engine = CalibrationEngine(ledger, clock=lambda: NOW)
        from_engine = CalibrationFeedbackInjector(engine)
        from_ledger = _injector(ledger)
        assert from_engine.engine is engine
        assert from_engine.brief() == from_ledger.brief()
    finally:
        ledger.close()


def test_constructor_and_runtime_validation(tmp_path: Path) -> None:
    ledger = _build(tmp_path, [])
    try:
        with pytest.raises(ValueError):
            CalibrationFeedbackInjector(ledger, min_samples=0)
        with pytest.raises(ValueError):
            CalibrationFeedbackInjector(ledger, window_days=0)
        with pytest.raises(ValueError):
            CalibrationFeedbackInjector(ledger, overconfidence_threshold=2.0)
        with pytest.raises(ValueError):
            CalibrationFeedbackInjector(
                ledger,
                overconfidence_threshold=-0.2,
                underconfidence_threshold=0.2,
            )
        with pytest.raises(TypeError):
            CalibrationFeedbackInjector(None)
        with pytest.raises(TypeError):
            CalibrationFeedbackInjector(object())

        injector = _injector(ledger)
        with pytest.raises(ValueError):
            injector.brief(window_days=0)
    finally:
        ledger.close()


def test_all_outputs_are_ascii(tmp_path: Path) -> None:
    cases = [
        [],
        [(0.9, "confirmed"), (0.8, "failed")],
        [(0.9, "failed")] * 5,
        [(0.5, "confirmed")] * 5,
        [(0.8, "confirmed")] * 4 + [(0.8, "failed")],
    ]
    for index, rows in enumerate(cases):
        ledger = _build(tmp_path, rows, name=f"ascii-{index}.db")
        try:
            injector = _injector(ledger)
            for text in (injector.brief(), injector.prompt_section()):
                assert text.isascii()
                assert not any(ord(character) > 127 for character in text)
        finally:
            ledger.close()
