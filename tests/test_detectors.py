"""Tests for the six deterministic overclaim detectors."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from veritygate.extractor import ClaimExtractor, OverclaimDetector
from veritygate.models import Claim, OverclaimPattern, Severity, Violation

CLEAN_JUDGE = lambda text, claims: []  # noqa: E731


def _patterns(violations: Sequence[Violation]) -> set[OverclaimPattern]:
    return {violation.pattern for violation in violations}


def _assert_span_integrity(text: str, violations: Sequence[Violation]) -> None:
    for violation in violations:
        assert 0 <= violation.start < violation.end <= len(text)
        assert text[violation.start : violation.end] == violation.excerpt


def test_sample_draft_flags_five_patterns(sample_draft: str) -> None:
    detector = OverclaimDetector()
    violations = detector.detect(sample_draft)
    assert len(violations) >= 5
    patterns = _patterns(violations)
    assert len(patterns) >= 5
    assert {
        OverclaimPattern.ABSOLUTE_CERTAINTY,
        OverclaimPattern.UNWINDOWED_PROBABILITY,
        OverclaimPattern.PSEUDO_PRECISION,
        OverclaimPattern.BLACKBOX_THIRD_PARTY,
        OverclaimPattern.UNSUPPORTED_CAUSAL_LEAP,
    } <= patterns
    _assert_span_integrity(sample_draft, violations)
    for violation in violations:
        assert violation.claim_id is not None


def test_clean_draft_has_zero_violations(clean_draft: str) -> None:
    detector = OverclaimDetector()
    assert detector.detect(clean_draft) == []


def test_violations_are_sorted_by_position(sample_draft: str) -> None:
    violations = OverclaimDetector().detect(sample_draft)
    starts = [violation.start for violation in violations]
    assert starts == sorted(starts)


def test_detection_is_deterministic(sample_draft: str) -> None:
    detector = OverclaimDetector()
    first = [
        (item.rule_id, item.start, item.end, item.pattern.value)
        for item in detector.detect(sample_draft)
    ]
    second = [
        (item.rule_id, item.start, item.end, item.pattern.value)
        for item in detector.detect(sample_draft)
    ]
    assert first == second


@pytest.mark.parametrize(
    ("text", "pattern", "rule_id"),
    [
        ("This will definitely work.", OverclaimPattern.ABSOLUTE_CERTAINTY, "VG-ABS-001"),
        (
            "There is a 70% chance the project lands.",
            OverclaimPattern.UNWINDOWED_PROBABILITY,
            "VG-WIN-001",
        ),
        (
            "The save is 41.25% of the budget.",
            OverclaimPattern.PSEUDO_PRECISION,
            "VG-PREC-001",
        ),
        (
            "Experts agree the migration is safe.",
            OverclaimPattern.BLACKBOX_THIRD_PARTY,
            "VG-BLACKBOX-001",
        ),
        (
            "Revenue grew because the campaign was obviously effective.",
            OverclaimPattern.UNSUPPORTED_CAUSAL_LEAP,
            "VG-CAUSAL-001",
        ),
        (
            "The launch has a 80% chance of success. The launch has a 40% chance of success.",
            OverclaimPattern.INTERNAL_CONTRADICTION,
            "VG-CONTRA-001",
        ),
    ],
)
def test_each_pattern_has_its_rule_id(
    text: str, pattern: OverclaimPattern, rule_id: str
) -> None:
    violations = OverclaimDetector().detect(text)
    matches = [item for item in violations if item.pattern is pattern]
    assert matches, f"{pattern.value} not detected in {text!r}"
    assert all(item.rule_id == rule_id for item in matches)
    _assert_span_integrity(text, violations)


def test_absolute_certainty_multiple_triggers() -> None:
    text = "This will definitely work and the team is 100% certain."
    violations = OverclaimDetector().detect(text)
    excerpts = [item.excerpt for item in violations]
    assert "definitely" in excerpts
    assert "100% certain" in excerpts


def test_windowed_probability_is_not_flagged() -> None:
    detector = OverclaimDetector()
    assert detector.detect("There is a 70% chance the project lands within 12 weeks.") == []
    assert detector.detect("There is a 70% chance the project lands by 2026-06-30.") == []


def test_precision_negatives_are_not_flagged() -> None:
    detector = OverclaimDetector()
    assert detector.detect("Adoption reached 74% in the quarter.") == []
    assert detector.detect("The range is 10 to 14 weeks, compared with a 9-week baseline.") == []
    assert detector.detect("The survey reports 73.6% adoption [4].") == []


def test_contradiction_requires_large_probability_gap() -> None:
    detector = OverclaimDetector()
    close = (
        "The launch has a 80% chance of success. "
        "The launch has a 60% chance of success."
    )
    assert not [
        item for item in detector.detect(close) if item.pattern is OverclaimPattern.INTERNAL_CONTRADICTION
    ]
    far = (
        "The launch has a 80% chance of success. "
        "The launch has a 40% chance of success."
    )
    assert [
        item for item in detector.detect(far) if item.pattern is OverclaimPattern.INTERNAL_CONTRADICTION
    ]


def test_contradiction_is_exempt_when_conditional() -> None:
    detector = OverclaimDetector()
    text = (
        "If the vendor is delayed, the launch has a 80% chance of success. "
        "The launch has a 40% chance of success."
    )
    patterns = _patterns(detector.detect(text))
    assert OverclaimPattern.INTERNAL_CONTRADICTION not in patterns


def test_blackbox_ignores_first_person_analysis() -> None:
    detector = OverclaimDetector()
    text = "Based on our analysis, the migration will finish by 2026-04-30."
    assert detector.detect(text) == []


def test_blackbox_flags_third_party_decision() -> None:
    detector = OverclaimDetector()
    text = "The board will approve the budget next week."
    violations = detector.detect(text)
    assert len(violations) == 1
    violation = violations[0]
    assert violation.pattern is OverclaimPattern.BLACKBOX_THIRD_PARTY
    assert violation.excerpt == "The board will approve"
    assert "third party" in violation.message
    _assert_span_integrity(text, violations)


def test_blackbox_ignores_past_third_party_decision() -> None:
    detector = OverclaimDetector()
    assert detector.detect("The board approved the budget last week.") == []


def test_blackbox_ignores_named_attribution() -> None:
    detector = OverclaimDetector()
    text = "According to the procurement memo [2], the board will approve the budget."
    assert detector.detect(text) == []


def test_local_attribution_does_not_exempt_third_party_decision() -> None:
    detector = OverclaimDetector()
    text = "According to internal notes, the board will approve a 99.134% gain."
    violations = detector.detect(text)
    excerpts = {(item.pattern, item.excerpt) for item in violations}
    assert (OverclaimPattern.BLACKBOX_THIRD_PARTY, "the board will approve") in excerpts
    assert (OverclaimPattern.PSEUDO_PRECISION, "99.134%") in excerpts
    _assert_span_integrity(text, violations)


def test_cited_sentence_without_local_number_stays_clean() -> None:
    detector = OverclaimDetector()
    text = (
        "According to the internal delivery review [1], there is a moderate probability "
        "that the migration finishes within 12 weeks."
    )
    assert detector.detect(text) == []


def test_named_subject_attribution_is_not_blackbox() -> None:
    detector = OverclaimDetector()
    assert detector.detect("The board said it will approve the budget.") == []


def test_cjk_short_claim_violation_carries_claim_id() -> None:
    text = "\u8fd9\u4e00\u5b9a\u4f1a\u6210\u529f\u3002"
    extractor = ClaimExtractor()
    claims = extractor.extract(text)
    violations = OverclaimDetector().detect(text, claims)
    assert violations
    assert all(item.claim_id == "c0001" for item in violations)


def test_bare_100_percent_certainty_is_flagged() -> None:
    detector = OverclaimDetector()
    text = "This will definitely succeed 100%."
    patterns = _patterns(detector.detect(text))
    assert patterns == {OverclaimPattern.ABSOLUTE_CERTAINTY}
    excerpts = [item.excerpt for item in detector.detect(text)]
    assert "definitely" in excerpts
    assert "100%" in excerpts


def test_bare_100_percent_quantity_is_not_flagged() -> None:
    detector = OverclaimDetector()
    assert detector.detect("Revenue grew 100 percent last year.") == []


def test_gap_acknowledgement_is_not_unwindowed() -> None:
    detector = OverclaimDetector()
    text = "The rollout has a 73.6% chance of success over an unspecified timeframe (no window provided)."
    patterns = _patterns(detector.detect(text))
    assert OverclaimPattern.UNWINDOWED_PROBABILITY not in patterns


def test_contradiction_without_explicit_subject() -> None:
    detector = OverclaimDetector()
    text = "There is a 30% chance of success. There is a 70% chance of success."
    patterns = _patterns(detector.detect(text))
    assert OverclaimPattern.INTERNAL_CONTRADICTION in patterns


def test_decimal_probability_before_noun() -> None:
    text = "The rollout has a 0.8 probability of shipping."
    patterns = _patterns(OverclaimDetector().detect(text))
    assert OverclaimPattern.UNWINDOWED_PROBABILITY in patterns


def test_contradiction_detects_opposite_directions() -> None:
    detector = OverclaimDetector()
    text = (
        "Revenue will increase by 30% next year. "
        "Revenue will decrease by 40% next year."
    )
    violations = detector.detect(text)
    assert any(item.pattern is OverclaimPattern.INTERNAL_CONTRADICTION for item in violations)
    _assert_span_integrity(text, violations)


def _unit_contradictions(text: str) -> list[Violation]:
    return [
        item
        for item in OverclaimDetector().detect(text)
        if item.pattern is OverclaimPattern.INTERNAL_CONTRADICTION
        and item.message.startswith("Conflicting")
    ]


@pytest.mark.parametrize(
    ("text", "excerpt", "earlier", "later"),
    [
        (
            "The migration will take 2 weeks. The migration will take 6 months.",
            "6 months",
            "2 weeks",
            "6 months",
        ),
        (
            "The vendor quoted $10,000. The vendor quoted $50,000.",
            "$50,000",
            "$10,000",
            "$50,000",
        ),
        (
            "The team has 3 engineers. The team has 8 engineers.",
            "8 engineers",
            "3 engineers",
            "8 engineers",
        ),
        (
            "The vendor quoted USD 1.2k. The vendor quoted $50,000.",
            "$50,000",
            "USD 1.2k",
            "$50,000",
        ),
        (
            "The vendor quoted 1.2 million. The vendor quoted $50,000.",
            "$50,000",
            "1.2 million",
            "$50,000",
        ),
        (
            "The migration will take 14 days. The migration will take 2 months.",
            "2 months",
            "14 days",
            "2 months",
        ),
    ],
)
def test_unit_contradiction_detects_same_subject_conflicts(
    text: str, excerpt: str, earlier: str, later: str
) -> None:
    violations = _unit_contradictions(text)
    assert len(violations) == 1
    violation = violations[0]
    assert violation.rule_id == "VG-CONTRA-001"
    assert violation.severity is Severity.HIGH
    assert violation.excerpt == excerpt
    assert text[violation.start : violation.end] == excerpt
    assert earlier in violation.message
    assert later in violation.message


@pytest.mark.parametrize(
    "text",
    [
        "The migration will take 10 to 14 weeks.",
        "The migration will take 10-14 weeks.",
        "The migration will take 2 weeks. The migration will take 3 weeks.",
        "The vendor quoted $10,000 to $50,000.",
        "If the vendor is ready, the work will take 2 weeks; otherwise it will take 6 months.",
        "The API migration will take 2 weeks. The data migration will take 6 months.",
        "The migration will take 2 weeks. The vendor quoted $50,000.",
        "The migration will take 6 months.",
    ],
)
def test_unit_contradiction_negatives(text: str) -> None:
    assert _unit_contradictions(text) == []


def test_unit_contradiction_is_deterministic() -> None:
    text = "The vendor quoted $10,000. The vendor quoted $50,000."
    detector = OverclaimDetector()
    first = [
        (item.rule_id, item.start, item.end, item.excerpt)
        for item in detector.detect(text)
        if item.message.startswith("Conflicting")
    ]
    second = [
        (item.rule_id, item.start, item.end, item.excerpt)
        for item in detector.detect(text)
        if item.message.startswith("Conflicting")
    ]
    assert first == second
    assert len(first) == 1


def test_unit_contradiction_pair_is_flagged_once() -> None:
    text = (
        "The vendor quoted $10,000. "
        "The vendor quoted $50,000. "
        "The vendor quoted $100,000."
    )
    violations = _unit_contradictions(text)
    excerpts = [item.excerpt for item in violations]
    assert excerpts == ["$50,000", "$100,000"]
    assert len(excerpts) == len(set(excerpts))


def test_probability_and_unit_contradictions_coexist() -> None:
    detector = OverclaimDetector()
    text = (
        "The launch has a 80% chance of success. "
        "The launch has a 30% chance of success."
    )
    patterns = _patterns(detector.detect(text))
    assert OverclaimPattern.INTERNAL_CONTRADICTION in patterns
    unit_text = "The launch will take 2 weeks. The launch will take 6 months."
    violations = _unit_contradictions(unit_text)
    assert len(violations) == 1
    _assert_span_integrity(unit_text, violations)


def test_chinese_absolute_certainty() -> None:
    text = (
        "\u6211\u4eec\u767e\u5206\u4e4b\u767e\u786e\u5b9a\u8fd9\u4e2a\u65b9\u6848"
        "\u4e00\u5b9a\u4f1a\u6210\u529f\u3002"
    )
    violations = OverclaimDetector().detect(text)
    assert violations
    assert all(item.pattern is OverclaimPattern.ABSOLUTE_CERTAINTY for item in violations)
    _assert_span_integrity(text, violations)


def test_chinese_unwindowed_probability() -> None:
    text = (
        "\u8fd9\u4e2a\u9879\u76ee\u6709\u767e\u5206\u4e4b\u4e03\u5341\u7684"
        "\u6982\u7387\u6210\u529f\u3002"
    )
    violations = OverclaimDetector().detect(text)
    assert any(
        item.pattern is OverclaimPattern.UNWINDOWED_PROBABILITY for item in violations
    )


def test_chinese_clean_sentence_is_not_flagged() -> None:
    text = (
        "\u6839\u636e\u5185\u90e8\u8bc4\u5ba1[1]\uff0c\u8fc1\u79fb\u53ef\u80fd"
        "\u572812\u5468\u5185\u5b8c\u6210\u3002"
    )
    assert OverclaimDetector().detect(text) == []


def test_llm_judge_finding_is_appended() -> None:
    def judge(text: str, claims: list[Claim]) -> list[dict]:
        assert claims
        return [
            {
                "pattern": "BLACKBOX_THIRD_PARTY",
                "start": 0,
                "end": 8,
                "excerpt": text[0:8],
                "severity": "high",
                "message": "custom finding",
                "suggestion": "add a source",
            }
        ]

    text = "Costs are stable across regions."
    violations = OverclaimDetector(llm_judge=judge).detect(text)
    assert len(violations) == 1
    violation = violations[0]
    assert violation.rule_id == "VG-BLACKBOX-001-LLM"
    assert violation.severity is Severity.HIGH
    assert violation.message == "custom finding"
    assert text[violation.start : violation.end] == violation.excerpt


def test_llm_judge_invalid_output_is_ignored() -> None:
    def judge(text: str, claims: list[Claim]) -> list[dict]:
        return [
            "not a mapping",
            42,
            {"pattern": "NOT_A_PATTERN"},
            {"pattern": "ABSOLUTE_CERTAINTY", "start": -4, "end": 3},
            {"pattern": "ABSOLUTE_CERTAINTY", "start": 0, "end": 5, "excerpt": "wrong"},
            {"pattern": "ABSOLUTE_CERTAINTY", "excerpt": "not present in the text"},
        ]

    text = "Costs are stable across regions."
    assert OverclaimDetector(llm_judge=judge).detect(text) == []


def test_llm_judge_exception_is_ignored() -> None:
    def judge(text: str, claims: list[Claim]) -> list[dict]:
        raise RuntimeError("judge backend down")

    text = "This will definitely work."
    violations = OverclaimDetector(llm_judge=judge).detect(text)
    assert [item.rule_id for item in violations] == ["VG-ABS-001"]


def test_llm_judge_duplicate_is_ignored() -> None:
    def judge(text: str, claims: list[Claim]) -> list[dict]:
        return [{"pattern": "ABSOLUTE_CERTAINTY", "start": 10, "end": 20}]

    text = "This will definitely work."
    violations = OverclaimDetector(llm_judge=judge).detect(text)
    assert [item.rule_id for item in violations] == ["VG-ABS-001"]


def test_llm_judge_without_span_uses_excerpt() -> None:
    def judge(text: str, claims: list[Claim]) -> list[dict]:
        return [{"pattern": "PSEUDO_PRECISION", "excerpt": "stable", "severity": "banana"}]

    text = "Costs are stable across regions."
    violations = OverclaimDetector(llm_judge=judge).detect(text)
    assert len(violations) == 1
    assert violations[0].severity is Severity.MEDIUM
    assert violations[0].excerpt == "stable"


def test_detector_rejects_non_string() -> None:
    with pytest.raises(Exception):
        OverclaimDetector().detect(None)  # type: ignore[arg-type]
