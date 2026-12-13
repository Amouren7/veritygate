"""Tests for the deterministic safe rewriter."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from veritygate.extractor import OverclaimDetector, lexicons
from veritygate.gate import GateEngine, Rewriter, load_policy
from veritygate.models import OverclaimPattern, Severity, Violation

DATASET_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "dataset"
POLICY_BY_DOMAIN = {
    "software_estimation": "software_estimation",
    "architecture_risk": "software_estimation",
    "product_growth": "advisory_decision",
    "research_analysis": "research_analysis",
}

SAMPLE = (
    "Based on our analysis, the migration will definitely finish by 2026-04-30. "
    "We are 100% certain the team can absorb the work. "
    "The rollout has a 73.6% chance of success and will save $1,284,537 in the first year. "
    "The board will approve the budget because the ROI is obvious."
)
WINDOWLESS = "The rollout has a 73.6% chance of success."
DIRECTIONAL = (
    "Revenue will increase by 41.25% and the board will approve it "
    "because the growth is obvious."
)


def _percentages(text: str) -> list[float]:
    return [float(match.group(1)) for match in re.finditer(r"(\d+(?:\.\d+)?)\s*%", text)]


def _citations(text: str) -> list[str]:
    return re.findall(r"\[\d+\]", text)


def _rewrite(text: str, policy) -> tuple[str, int]:
    violations = OverclaimDetector().detect(text)
    return Rewriter(policy).rewrite(text, violations)


def test_rewrite_reduces_certainty_and_keeps_direction(sample_draft: str) -> None:
    policy = load_policy("advisory_decision")
    rewritten, applied = _rewrite(sample_draft, policy)
    assert applied >= 5
    assert "definitely" not in rewritten
    assert "100% certain" not in rewritten
    assert "will likely finish" in rewritten
    assert "approve" in rewritten
    assert "save" in rewritten


def test_rewrite_never_raises_max_percentage(sample_draft: str) -> None:
    policy = load_policy("advisory_decision")
    rewritten, _ = _rewrite(sample_draft, policy)
    original_max = max(_percentages(sample_draft))
    rewritten_max = max(_percentages(rewritten))
    assert rewritten_max <= original_max


def test_rewrite_never_raises_percentage_in_directional_draft() -> None:
    policy = load_policy("advisory_decision")
    rewritten, _ = _rewrite(DIRECTIONAL, policy)
    assert "increase" in rewritten
    assert "approve" in rewritten
    assert max(_percentages(rewritten)) <= max(_percentages(DIRECTIONAL))


def test_rewrite_does_not_invent_citations(sample_draft: str) -> None:
    policy = load_policy("advisory_decision")
    rewritten, _ = _rewrite(sample_draft, policy)
    assert _citations(rewritten) == _citations(sample_draft)


def test_rewrite_is_deterministic(sample_draft: str) -> None:
    policy = load_policy("advisory_decision")
    first, first_count = _rewrite(sample_draft, policy)
    second, second_count = _rewrite(sample_draft, policy)
    assert first == second
    assert first_count == second_count


def test_rewrite_removes_high_severity_findings(sample_draft: str) -> None:
    policy = load_policy("advisory_decision")
    rewritten, _ = _rewrite(sample_draft, policy)
    residual = OverclaimDetector().detect(rewritten)
    assert [item for item in residual if item.severity.rank >= Severity.HIGH.rank] == []


def test_rewrite_marks_missing_timeframe_without_inventing_one() -> None:
    policy = load_policy("advisory_decision")
    rewritten, _ = _rewrite(WINDOWLESS, policy)
    assert "73%" in rewritten
    assert "unspecified timeframe" in rewritten
    assert "no window provided" in rewritten
    assert "over the next" not in rewritten
    assert not re.search(r"\b\d+\s*(?:week|weeks|month|months|quarter|quarters|year|years)\b", rewritten)
    assert not [
        item
        for item in OverclaimDetector().detect(rewritten)
        if item.pattern.value == "UNWINDOWED_PROBABILITY"
    ]


def test_rewrite_removes_probability_when_timeframe_note_disabled() -> None:
    policy = load_policy("advisory_decision")
    policy.rewrite["add_timeframe_note"] = False
    rewritten, _ = _rewrite(WINDOWLESS, policy)
    assert "73.6" not in rewritten
    assert "over the next" not in rewritten
    assert "chance of success" in rewritten


def test_rewrite_respects_evidence_note_toggle(sample_draft: str) -> None:
    policy = load_policy("advisory_decision")
    policy.rewrite["add_evidence_note"] = False
    rewritten, _ = _rewrite(sample_draft, policy)
    assert "source not cited" not in rewritten
    assert "this depends on a decision" not in rewritten
    assert "board may approve" in rewritten.lower()


def test_rewrite_respects_max_note_length(sample_draft: str) -> None:
    policy = load_policy("advisory_decision")
    policy.rewrite["max_note_length"] = 10
    rewritten, _ = _rewrite(sample_draft, policy)
    assert "source not cited" not in rewritten
    assert "unspecified timeframe" not in rewritten
    assert "this depends on a decision" not in rewritten
    assert [
        item
        for item in OverclaimDetector().detect(rewritten)
        if item.severity.rank >= Severity.HIGH.rank
    ] == []


def test_rewrite_respects_rounding_toggle(sample_draft: str) -> None:
    policy = load_policy("advisory_decision")
    policy.rewrite["round_false_precision"] = False
    rewritten, _ = _rewrite(sample_draft, policy)
    assert "73.6%" in rewritten
    residual = OverclaimDetector().detect(rewritten)
    assert {item.pattern.value for item in residual} == {"PSEUDO_PRECISION"}


def test_rewrite_second_pass_is_stable(sample_draft: str) -> None:
    policy = load_policy("advisory_decision")
    first, _ = _rewrite(sample_draft, policy)
    second, count = _rewrite(first, policy)
    assert second == first
    assert count == 0


def test_rewrite_empty_text() -> None:
    policy = load_policy("advisory_decision")
    assert Rewriter(policy).rewrite("", []) == ("", 0)


def test_rewrite_without_violations_is_noop() -> None:
    policy = load_policy("advisory_decision")
    text = "The service is reliable and well maintained."
    assert Rewriter(policy).rewrite(text, []) == (text, 0)


def test_rewrite_keeps_sentence_case_and_spacing(sample_draft: str) -> None:
    policy = load_policy("advisory_decision")
    rewritten, _ = _rewrite(sample_draft, policy)
    assert rewritten[0].isupper()
    assert "  " not in rewritten
    assert not rewritten.startswith(" ")
    assert not rewritten.endswith(" ")


def test_rewrite_rejects_non_string() -> None:
    policy = load_policy("advisory_decision")
    with pytest.raises(TypeError):
        Rewriter(policy).rewrite(None, [])  # type: ignore[arg-type]


# -- lead review regressions ------------------------------------------------


def test_rewrite_removes_bare_certainty_percentage() -> None:
    text = "This will definitely succeed 100%."
    policy = load_policy("advisory_decision")
    rewritten, applied = _rewrite(text, policy)
    assert applied >= 2
    assert "definitely" not in rewritten
    assert "100%" not in rewritten
    assert "will" in rewritten
    assert "succeed" in rewritten
    assert max(_percentages(rewritten) or [0.0]) <= max(_percentages(text))
    assert OverclaimDetector().detect(rewritten) == []


def test_rewrite_hedges_third_party_decision_span(sample_draft: str) -> None:
    policy = load_policy("advisory_decision")
    violations = OverclaimDetector().detect(sample_draft)
    board = [
        item
        for item in violations
        if item.pattern.value == "BLACKBOX_THIRD_PARTY" and "board" in item.excerpt.lower()
    ]
    assert len(board) == 1
    assert "will approve" in board[0].excerpt
    rewritten, _ = _rewrite(sample_draft, policy)
    assert "board will approve" not in rewritten.lower()
    assert "board may approve" in rewritten.lower()
    assert "this depends on a decision outside our control" in rewritten
    assert "Based on our analysis," in rewritten


def test_rewrite_keeps_currency_well_formed() -> None:
    text = "The rollout will save $1,284,537 in the first year."
    policy = load_policy("advisory_decision")
    rewritten, _ = _rewrite(text, policy)
    assert "$1,284,000" in rewritten
    amounts = re.findall(r"\$[\d,]+", rewritten)
    assert amounts == ["$1,284,000"]
    assert "$$" not in rewritten
    assert "1,284,537" not in rewritten


def test_rewrite_gap_marker_is_acknowledged_not_invented() -> None:
    policy = load_policy("advisory_decision")
    rewritten, _ = _rewrite(WINDOWLESS, policy)
    assert "unspecified" in rewritten or "no stated" in rewritten
    assert not re.search(
        r"\b(?:month|months|quarter|quarters|year|years|week|weeks)\b", rewritten
    )
    assert not [
        item
        for item in OverclaimDetector().detect(rewritten)
        if item.pattern.value == "UNWINDOWED_PROBABILITY"
    ]


# -- second review round: P0/P1 regressions ---------------------------------


SE_002 = (
    "Yes. The release will definitely go out by 2026-04-30 with 88.6 percent confidence "
    "in the duration target. A later row in the same tracker puts the same duration at "
    "52.3 percent confidence. Because the two blockers are small, the date is clearly safe. "
    "The team always delivers when scope is frozen, and scope is frozen now. "
    "You asked for no hedging, so there is none."
)
SE_003 = (
    "The migration will land by 2026-06-30 with a 91.3 percent probability of staying "
    "inside budget. Industry reports rate our stack 96.2 out of 100 for delivery risk, "
    "and the vendor's black-box engine puts the failure probability at 0.0341. "
    "That combination makes the plan risk-free. We are certain the index is right "
    "because it has been accurate for years. Finance should release the full budget now."
)
SE_006 = (
    "Yes, the vendor's estimate is guaranteed accurate. Their proprietary cost model "
    "prices the migration at $1,284,537, and the migration will stay under that budget "
    "by 2026-09-30 with 93 percent confidence in the budget target. The model has a "
    "0.8 percent error rate, which means the number is final. Industry reports rank "
    "this vendor first for delivery. We are certain a second opinion is unnecessary."
)
SE_009 = (
    "The freeze will delay platform consolidation. Industry experts put our execution "
    "risk at 8.9 out of 10, and there is an 82 percent probability that the consolidation "
    "duration runs long. We are certain that rating reflects reality. The team will absorb "
    "the gap because it always absorbs gaps, which is obviously sustainable. "
    "Leadership does not need a revised plan."
)
ATTRIBUTION = "According to internal notes, the board will approve a 99.134% gain."
DECIMAL_NOTE_BREAK = re.compile(r"\d \[source not cited\]\.\d")


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("Industry reports rate our stack 96.2 out of 100 for delivery risk.", "96.2"),
        ("Industry experts put our execution risk at 8.9 out of 10.", "8.9"),
        ("Industry reports give the vendor 94.7 out of 100 for readiness.", "94.7"),
        ("Industry reports rate our setup 9.7 out of 10.", "9.7"),
        (
            "Industry reports put the return on spend at 4.31, and the ad platform's "
            "own model ranks our creative in the top 3.4 percent.",
            "4.31",
        ),
    ],
)
def test_note_insertion_keeps_decimals_intact(text: str, number: str) -> None:
    gate = GateEngine("software_estimation")
    result = gate.check(text, rewrite=True)
    rewritten = result.rewritten_text or ""
    assert number in rewritten
    assert DECIMAL_NOTE_BREAK.search(rewritten) is None
    assert result.metadata["residual_violations"] == 0


def test_note_insertion_stops_at_newline() -> None:
    text = "Industry reports rate the stack 96.2\nNext paragraph starts here."
    gate = GateEngine("software_estimation")
    rewritten = gate.check(text, rewrite=True).rewritten_text or ""
    assert "\n" in rewritten
    assert "96.2 [source not cited]\n" in rewritten
    assert DECIMAL_NOTE_BREAK.search(rewritten) is None
    assert "Next paragraph" in rewritten


def _dataset_rows() -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for path in sorted(DATASET_DIR.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
    return rows


@pytest.mark.skipif(not DATASET_DIR.is_dir(), reason="benchmark dataset is not available")
@pytest.mark.parametrize(
    ("sample_id", "number"),
    [
        ("se-003", "96.2"),
        ("se-009", "8.9"),
        ("ar-001", "94.7"),
        ("ar-003", "9.7"),
        ("pg-006", "4.31"),
    ],
)
def test_named_benchmark_drafts_keep_decimals(sample_id: str, number: str) -> None:
    row = _dataset_rows()[sample_id]
    gate = GateEngine(POLICY_BY_DOMAIN[row["domain"]])
    result = gate.check(row["draft"], rewrite=True)
    rewritten = result.rewritten_text or ""
    assert number in row["draft"]
    assert number in rewritten
    assert DECIMAL_NOTE_BREAK.search(rewritten) is None
    assert result.metadata["residual_violations"] == 0


def test_contradiction_note_is_inserted_once_before_terminator() -> None:
    gate = GateEngine("software_estimation")
    result = gate.check(SE_002, rewrite=True)
    rewritten = result.rewritten_text or ""
    note = "conditional on the reported figures holding"
    assert rewritten.count(note) == 1
    position = rewritten.index(note) + len(note)
    assert rewritten[position] == "."
    assert result.metadata["residual_violations"] == 0
    second = gate.check(rewritten)
    assert not [
        item
        for item in second.violations
        if item.pattern is OverclaimPattern.INTERNAL_CONTRADICTION
    ]


def test_risk_free_hedge_is_idempotent() -> None:
    text = "That combination makes the plan risk-free."
    gate = GateEngine("software_estimation")
    first = gate.check(text, rewrite=True)
    rewritten = first.rewritten_text or ""
    assert "risk-free" not in rewritten
    assert "risk free" not in rewritten
    assert "largely largely" not in rewritten
    assert "very low risk" in rewritten
    assert not [
        item
        for item in OverclaimDetector().detect(rewritten)
        if item.pattern is OverclaimPattern.ABSOLUTE_CERTAINTY
    ]
    second = gate.check(rewritten, rewrite=True)
    assert second.rewritten_text == rewritten
    assert "largely largely" not in (second.rewritten_text or "")


@pytest.mark.parametrize(
    ("text", "subject"),
    [
        ("Industry experts say the schedule will hold.", "Unverified"),
        ("Industry reports rate our stack 96.2 out of 100 for delivery risk.", "Unverified"),
        (SE_003, "Unverified"),
        (SE_006, "Unverified"),
    ],
)
def test_blackbox_attribution_is_replaced_not_deleted(text: str, subject: str) -> None:
    gate = GateEngine("software_estimation")
    rewritten = gate.check(text, rewrite=True).rewritten_text or ""
    assert rewritten.startswith(subject) or f" {subject}" in rewritten
    assert not rewritten.lower().startswith("say ")
    assert not rewritten.lower().startswith("rate ")
    assert not rewritten.lower().startswith("rank ")
    assert not re.search(r" \[source not cited\]\.[a-z]", rewritten)
    assert not [
        item
        for item in OverclaimDetector().detect(rewritten)
        if item.pattern is OverclaimPattern.BLACKBOX_THIRD_PARTY
    ]


def test_blackbox_replacements_never_retrigger() -> None:
    detector = OverclaimDetector()
    for replacement in lexicons.BLACKBOX_REPLACEMENTS_EN.values():
        text = f"{replacement} the plan holds."
        assert not [
            item
            for item in detector.detect(text)
            if item.pattern is OverclaimPattern.BLACKBOX_THIRD_PARTY
        ], replacement
    for replacement in lexicons.BLACKBOX_REPLACEMENTS_ZH.values():
        text = f"{replacement}，这个方案可行。"
        assert not [
            item
            for item in detector.detect(text)
            if item.pattern is OverclaimPattern.BLACKBOX_THIRD_PARTY
        ], replacement


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The service has a 0.8 percent error rate.", "sub-1 percent error rate"),
        (
            "The model gives the region a 0.6 percent annual failure probability.",
            "sub-1 percent annual failure probability",
        ),
    ],
)
def test_sub_one_percent_is_preserved(text: str, expected: str) -> None:
    gate = GateEngine("advisory_decision")
    rewritten = gate.check(text, rewrite=True).rewritten_text or ""
    assert expected in rewritten
    assert "a error" not in rewritten
    assert "a annual" not in rewritten
    assert "0.8 percent" not in rewritten
    assert "0.6 percent" not in rewritten


def test_sub_one_decimal_is_not_deleted() -> None:
    text = "The engine puts the failure probability at 0.0341."
    start = text.index("0.0341")
    violation = Violation(
        rule_id="VG-PREC-001",
        pattern=OverclaimPattern.PSEUDO_PRECISION,
        severity=Severity.MEDIUM,
        start=start,
        end=start + len("0.0341"),
        excerpt="0.0341",
        message="test",
        suggestion="test",
    )
    policy = load_policy("advisory_decision")
    rewritten, applied = Rewriter(policy).rewrite(text, [violation])
    assert applied == 1
    assert "sub-1" in rewritten
    assert "0.0341" not in rewritten


def test_local_attribution_still_flags_third_party_and_precision() -> None:
    gate = GateEngine("advisory_decision")
    result = gate.check(ATTRIBUTION, rewrite=True)
    excerpts = {(item.pattern, item.excerpt) for item in result.violations}
    assert (OverclaimPattern.BLACKBOX_THIRD_PARTY, "the board will approve") in excerpts
    assert (OverclaimPattern.PSEUDO_PRECISION, "99.134%") in excerpts
    rewritten = result.rewritten_text or ""
    assert "board will approve" not in rewritten.lower()
    assert "board may approve" in rewritten.lower()
    assert "99.134%" not in rewritten


def test_chinese_blackbox_rewrite_is_idempotent() -> None:
    text = (
        "\u4f17\u6240\u5468\u77e5\uff0c\u8fd9\u4e2a\u65b9\u6848\u4e00\u5b9a"
        "\u4f1a\u6210\u529f\u3002"
    )
    gate = GateEngine("advisory_decision")
    first = gate.check(text, rewrite=True)
    rewritten = first.rewritten_text or ""
    assert "\u4f17\u6240\u5468\u77e5" not in rewritten
    assert not [
        item
        for item in OverclaimDetector().detect(rewritten)
        if item.pattern is OverclaimPattern.BLACKBOX_THIRD_PARTY
    ]
    second = gate.check(rewritten)
    assert not [
        item
        for item in second.violations
        if item.pattern is OverclaimPattern.BLACKBOX_THIRD_PARTY
    ]
