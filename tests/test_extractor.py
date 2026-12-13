"""Tests for sentence splitting and atomic claim extraction."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from veritygate.extractor import ClaimExtractor, ExtractionEngine
from veritygate.models import ClaimType

FIXED_CLOCK = lambda: datetime(2026, 1, 15, 9, 0, tzinfo=timezone.utc)  # noqa: E731


@pytest.fixture()
def extractor() -> ClaimExtractor:
    return ClaimExtractor(clock=FIXED_CLOCK)


def _assert_spans(text: str, spans: list[tuple[int, int, str]]) -> None:
    previous_end = 0
    for start, end, sentence in spans:
        assert 0 <= start < end <= len(text)
        assert start >= previous_end
        assert text[start:end] == sentence
        assert sentence == sentence.strip()
        previous_end = end


def test_split_sentences_spans_round_trip(extractor: ClaimExtractor, sample_draft: str) -> None:
    spans = extractor.split_sentences(sample_draft)
    assert len(spans) == 4
    _assert_spans(sample_draft, spans)


def test_split_sentences_keeps_decimals(extractor: ClaimExtractor) -> None:
    text = "The accuracy is 3.5% now. The next run starts soon."
    spans = extractor.split_sentences(text)
    assert [sentence for _, _, sentence in spans] == [
        "The accuracy is 3.5% now.",
        "The next run starts soon.",
    ]


def test_split_sentences_keeps_iso_dates(extractor: ClaimExtractor) -> None:
    text = "The deadline is 2026-04-30. The team knows."
    spans = extractor.split_sentences(text)
    assert len(spans) == 2
    assert spans[0][2] == "The deadline is 2026-04-30."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Use standard tools, e.g. pytest, for checks. Then report.", 2),
        ("Pick the faster option, i.e. the cached path. Measure again.", 2),
        ("Option A vs. option B is unclear. Pick one.", 2),
        ("Wait... next sentence should follow. Done.", 3),
        ("The U.S. team reports. The total is fine.", 2),
    ],
)
def test_split_sentences_handles_abbreviations(
    extractor: ClaimExtractor, text: str, expected: int
) -> None:
    spans = extractor.split_sentences(text)
    assert len(spans) == expected
    _assert_spans(text, spans)


def test_split_sentences_newlines_and_cjk(extractor: ClaimExtractor) -> None:
    text = "First line here\nSecond line is longer than twelve characters."
    spans = extractor.split_sentences(text)
    assert len(spans) == 2
    _assert_spans(text, spans)

    chinese = "\u6211\u4eec\u4f1a\u5728\u4e0b\u5468\u53d1\u5e03\u3002\u98ce\u9669\u5f88\u9ad8\uff01\u8bf7\u786e\u8ba4\uff1f"
    chinese_spans = extractor.split_sentences(chinese)
    assert len(chinese_spans) == 3
    _assert_spans(chinese, chinese_spans)


def test_split_sentences_semicolons(extractor: ClaimExtractor) -> None:
    text = "We ship next week; the budget is fixed."
    spans = extractor.split_sentences(text)
    assert len(spans) == 2


def test_split_sentences_skips_blank_text(extractor: ClaimExtractor) -> None:
    assert extractor.split_sentences("") == []
    assert extractor.split_sentences("   \n\t  ") == []


def test_claim_offsets_and_deterministic_ids(extractor: ClaimExtractor, sample_draft: str) -> None:
    first = extractor.extract(sample_draft)
    second = extractor.extract(sample_draft)
    assert [claim.claim_id for claim in first] == ["c0001", "c0002", "c0003", "c0004"]
    assert [claim.claim_id for claim in second] == [claim.claim_id for claim in first]
    assert [claim.text for claim in second] == [claim.text for claim in first]
    for claim in first:
        assert sample_draft[claim.start : claim.end] == claim.text
        assert claim.source_sentence == claim.text


def test_short_sentences_do_not_become_claims(extractor: ClaimExtractor) -> None:
    claims = extractor.extract("Done. This sentence is long enough to be a claim.")
    assert len(claims) == 1
    assert claims[0].text.startswith("This sentence")


def test_cjk_sentence_uses_weighted_minimum_length(extractor: ClaimExtractor) -> None:
    text = "\u8fd9\u4e00\u5b9a\u4f1a\u6210\u529f\u3002"
    claims = extractor.extract(text)
    assert len(claims) == 1
    assert claims[0].claim_id == "c0001"
    assert text[claims[0].start : claims[0].end] == claims[0].text
    assert len(text) < 12


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("The migration will finish by 2026-04-30.", ClaimType.FALSIFIABLE_FORECAST),
        ("Latency is 240 ms on the current build.", ClaimType.QUANTITATIVE_ESTIMATE),
        ("Latency dropped because the cache was warmed.", ClaimType.CAUSAL_CLAIM),
        ("The service is reliable and well maintained.", ClaimType.FACTUAL_ASSERTION),
    ],
)
def test_claim_classification(
    extractor: ClaimExtractor, sentence: str, expected: ClaimType
) -> None:
    claims = extractor.extract(sentence)
    assert len(claims) == 1
    assert claims[0].claim_type is expected


def test_forecast_fields(extractor: ClaimExtractor) -> None:
    text = (
        "The migration will finish by 2026-04-30 with 70% confidence, "
        "according to the delivery review [1] and https://example.org/plan."
    )
    claim = extractor.extract(text)[0]
    assert claim.claim_type is ClaimType.FALSIFIABLE_FORECAST
    assert claim.confidence == pytest.approx(0.7)
    assert claim.horizon == "2026-04-30"
    assert claim.target == "migration"
    assert "[1]" in claim.evidence_refs
    assert "https://example.org/plan" in claim.evidence_refs
    assert any(ref.lower().startswith("according to") for ref in claim.evidence_refs)


def test_confidence_from_decimal_probability(extractor: ClaimExtractor) -> None:
    claim = extractor.extract("There is a 0.65 probability the team ships on time.")[0]
    assert claim.confidence == pytest.approx(0.65)


def test_metric_keyword_is_detected(extractor: ClaimExtractor) -> None:
    claim = extractor.extract("The budget will grow by 12% next year.")[0]
    assert claim.metric == "budget"


@pytest.mark.parametrize(
    ("text", "horizon"),
    [
        ("The launch will happen by 2026-04-30.", "2026-04-30"),
        ("The launch will happen by Q3 2026.", "2026-07-01"),
        ("The launch will happen by March 2027.", "2027-03-01"),
        ("The launch will happen within 8 weeks.", "2026-03-12"),
        ("The launch will happen in the next 2 quarters.", "2026-07-15"),
        ("The launch will happen by the end of 2026.", "2026-12-31"),
    ],
)
def test_horizon_normalisation(
    extractor: ClaimExtractor, text: str, horizon: str
) -> None:
    claim = extractor.extract(text)[0]
    assert claim.horizon == horizon


def test_horizon_keeps_uncomputable_phrase(extractor: ClaimExtractor) -> None:
    claim = extractor.extract("The vendor sandbox will be available by March.")[0]
    assert claim.horizon == "March"


def test_chinese_claim_extraction_is_safe(extractor: ClaimExtractor) -> None:
    text = "\u6211\u4eec\u5c06\u5728\u4e0b\u5468\u53d1\u5e03\u65b0\u7248\u672c\uff0c\u56e2\u961f\u5df2\u7ecf\u786e\u8ba4\u3002"
    claims = extractor.extract(text)
    assert len(claims) == 1
    assert text[claims[0].start : claims[0].end] == claims[0].text


def test_extraction_engine_composes_layers(sample_draft: str) -> None:
    engine = ExtractionEngine(clock=FIXED_CLOCK)
    result = engine.analyze(sample_draft)
    assert len(result.sentences) == 4
    assert len(result.claims) == 4
    assert result.violations
    for claim in result.claims:
        assert sample_draft[claim.start : claim.end] == claim.text
    for violation in result.violations:
        assert sample_draft[violation.start : violation.end] == violation.excerpt


def test_extraction_engine_rejects_non_string() -> None:
    engine = ExtractionEngine()
    with pytest.raises(TypeError):
        engine.analyze(None)  # type: ignore[arg-type]
