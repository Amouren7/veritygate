"""Atomic claim extraction for VerityGate drafts.

The extractor turns one agent draft into one claim per sentence and parses the
forecast fields (confidence, horizon, target, metric, evidence references)
that the gate needs for confidence adjustment. Every offset is a code-point
offset into the original draft, so ``text[start:end]`` always reproduces the
claim text exactly.

The module is dependency free and deterministic: no network access, no locale
dependent parsing and no reliance on the wall clock unless a relative horizon
such as ``within 8 weeks`` is normalised. Tests inject a fixed clock for that
case.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from veritygate.extractor import lexicons
from veritygate.models import Claim, ClaimType, Violation, utc_now

Clock = Callable[[], datetime]

_TERMINATORS = frozenset(".!?;\u3002\uff01\uff1f\uff1b")
_ABBREVIATIONS = frozenset(
    {
        "al",
        "approx",
        "cf",
        "dept",
        "dr",
        "e.g",
        "est",
        "etc",
        "fig",
        "i.e",
        "inc",
        "jr",
        "ltd",
        "mr",
        "mrs",
        "ms",
        "no",
        "prof",
        "resp",
        "sr",
        "u.s",
        "vs",
    }
)
_MIN_CLAIM_LENGTH = 12
_CJK_RANGES = (
    (0x3040, 0x30FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xAC00, 0xD7AF),
    (0xF900, 0xFAFF),
)


def _is_cjk_char(char: str) -> bool:
    code = ord(char)
    return any(lower <= code <= upper for lower, upper in _CJK_RANGES)


def _weighted_length(value: str) -> int:
    """Length with CJK characters weighted double.

    A Chinese sentence carries roughly twice the information per character as
    an English one, so the twelve-character minimum is applied to this weighted
    length. That keeps ``这一定会成功。`` a claim while still dropping English
    fragments such as ``Done.``.
    """
    return sum(2 if _is_cjk_char(char) else 1 for char in value)

_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

_RELATIVE_UNITS = {
    "day": "days",
    "days": "days",
    "week": "weeks",
    "weeks": "weeks",
    "month": "months",
    "months": "months",
    "quarter": "quarters",
    "quarters": "quarters",
    "year": "years",
    "years": "years",
}


def _phrase_regex(phrases: tuple[str, ...], *, flags: int = re.IGNORECASE) -> re.Pattern[str]:
    """Compile a phrase tuple into one longest-first alternation.

    ASCII lookarounds are used instead of ``\\b`` so that a phrase never
    matches inside a longer word while CJK characters in the surrounding
    sentence do not interfere with the boundary check.
    """
    ordered = sorted({phrase for phrase in phrases if phrase}, key=lambda item: (-len(item), item))
    alternation = "|".join(re.escape(phrase) for phrase in ordered)
    return re.compile(
        rf"(?<![A-Za-z0-9])(?:{alternation})(?![A-Za-z0-9])",
        flags,
    )


def _add_months(base: date, months: int) -> date:
    """Return ``base`` shifted by a whole number of calendar months."""
    total = base.month - 1 + months
    year = base.year + total // 12
    month = total % 12 + 1
    day = min(base.day, _days_in_month(year, month))
    return date(year, month, day)


def _days_in_month(year: int, month: int) -> int:
    if month == 12:
        return 31
    return (date(year, month + 1, 1) - timedelta(days=1)).day


def _quarter_start(quarter: int, year: int) -> date:
    return date(year, (quarter - 1) * 3 + 1, 1)


_FUTURE_RE = _phrase_regex(lexicons.FUTURE_MARKERS)
_OUTCOME_RE = _phrase_regex(lexicons.OUTCOME_VERBS)
_UNIT_RE = re.compile(
    r"(?:\d[\d,]*(?:\.\d+)?)\s*(?:%|percent\b|per cent\b|"
    + "|".join(re.escape(unit) + r"\b" for unit in lexicons.MEASUREMENT_UNITS)
    + ")",
    re.IGNORECASE,
)
_NUMBER_WORD_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
    r"(?:weeks?|days?|months?|quarters?|years?|engineers?|users?|customers?|regions?)\b",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(r"\$\s?\d")
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


@dataclass
class ExtractionResult:
    """The complete output of one extraction pass over a draft.

    ``sentences`` keeps the trimmed sentence spans so callers can render a
    highlighted draft without splitting the text a second time.
    """

    claims: list[Claim] = field(default_factory=list)
    violations: list[Violation] = field(default_factory=list)
    sentences: list[tuple[int, int, str]] = field(default_factory=list)


class ClaimExtractor:
    """Split drafts into sentences and classify every sentence as a claim.

    One claim is emitted per sentence of at least twelve characters. Claim ids
    are positional (``c0001``, ``c0002``, ...) so repeated runs over the same
    draft always produce the same ids and the same confidence map.
    """

    def __init__(self, *, clock: Clock | None = None) -> None:
        self._clock = clock or utc_now

    # -- sentence splitting -------------------------------------------------

    def split_sentences(self, text: str) -> list[tuple[int, int, str]]:
        """Return ``(start, end, sentence)`` spans for every sentence.

        Splitting honours ``.``, ``!``, ``?``, ``;``, the Chinese equivalents
        and newlines, while leaving decimals, ISO dates, ellipses and common
        abbreviations (``e.g.``, ``i.e.``, ``vs.``) untouched.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        results: list[tuple[int, int, str]] = []
        length = len(text)
        index = 0
        start = 0
        while index < length:
            char = text[index]
            if char in "\r\n":
                self._append_sentence(results, text, start, index)
                index += 1
                start = index
                continue
            if char in _TERMINATORS:
                if char == "." and self._is_protected_dot(text, index):
                    index += 1
                    continue
                end = index + 1
                while end < length and text[end] in _TERMINATORS:
                    end += 1
                self._append_sentence(results, text, start, end)
                index = end
                start = end
                continue
            index += 1
        self._append_sentence(results, text, start, length)
        return results

    @staticmethod
    def _append_sentence(
        results: list[tuple[int, int, str]],
        text: str,
        start: int,
        end: int,
    ) -> None:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            results.append((start, end, text[start:end]))

    @staticmethod
    def _is_protected_dot(text: str, index: int) -> bool:
        """True when the dot at ``index`` must not end a sentence."""
        previous = text[index - 1] if index > 0 else ""
        following = text[index + 1] if index + 1 < len(text) else ""
        # Decimal separator: 3.5, 0.7.
        if previous.isdigit() and following.isdigit():
            return True
        # Ellipsis: keep scanning until the final dot.
        if following == ".":
            return True
        # Initialism or abbreviation written without a space: e.g, i.e, U.S.
        if previous.isalpha() and following.isalpha():
            return True
        # Known abbreviation token.
        cursor = index - 1
        while cursor >= 0 and (text[cursor].isalpha() or text[cursor] == "."):
            cursor -= 1
        token = text[cursor + 1 : index].lower().rstrip(".")
        return token in _ABBREVIATIONS

    # -- claims -------------------------------------------------------------

    def extract(self, text: str) -> list[Claim]:
        """Extract deterministic claims from a draft, in text order."""
        claims: list[Claim] = []
        for start, end, sentence in self.split_sentences(text):
            if _weighted_length(sentence) < _MIN_CLAIM_LENGTH:
                continue
            claim_type = self._classify(sentence)
            fields = self._parse_fields(sentence)
            claims.append(
                Claim(
                    claim_id=f"c{len(claims) + 1:04d}",
                    claim_type=claim_type,
                    text=sentence,
                    start=start,
                    end=end,
                    confidence=fields["confidence"],
                    target=fields["target"],
                    metric=fields["metric"],
                    horizon=fields["horizon"],
                    evidence_refs=fields["evidence_refs"],
                    qualifiers=fields["qualifiers"],
                    source_sentence=sentence,
                )
            )
        return claims

    def _classify(self, sentence: str) -> ClaimType:
        """Assign the claim type using the documented priority order."""
        future = bool(_FUTURE_RE.search(sentence))
        has_measure = self._has_measurable_outcome(sentence)
        if future and has_measure:
            return ClaimType.FALSIFIABLE_FORECAST
        if self._has_quantity(sentence):
            return ClaimType.QUANTITATIVE_ESTIMATE
        if _CAUSAL_CONNECTIVE_RE.search(sentence) or _CAUSAL_CONNECTIVE_ZH_RE.search(sentence):
            return ClaimType.CAUSAL_CLAIM
        return ClaimType.FACTUAL_ASSERTION

    def _has_measurable_outcome(self, sentence: str) -> bool:
        if _CURRENCY_RE.search(sentence):
            return True
        if self._extract_horizon(sentence):
            return True
        if self._find_metric(sentence):
            return True
        if _OUTCOME_RE.search(sentence):
            return True
        if _UNIT_RE.search(sentence):
            return True
        return False

    def _has_quantity(self, sentence: str) -> bool:
        if _CURRENCY_RE.search(sentence):
            return True
        if _UNIT_RE.search(sentence):
            return True
        if _DATE_RE.search(sentence):
            return True
        if _NUMBER_WORD_RE.search(sentence):
            return True
        return False

    # -- field parsing ------------------------------------------------------

    def _parse_fields(self, sentence: str) -> dict[str, Any]:
        return {
            "confidence": self._extract_confidence(sentence),
            "target": self._extract_target(sentence),
            "metric": self._find_metric(sentence),
            "horizon": self._extract_horizon(sentence),
            "evidence_refs": self._extract_evidence_refs(sentence),
            "qualifiers": self._extract_qualifiers(sentence),
        }

    @staticmethod
    def _extract_confidence(sentence: str) -> float | None:
        """Read an explicit probability stated next to a confidence word."""
        lowered = sentence.lower()
        for match in re.finditer(r"(\d{1,3}(?:\.\d+)?)\s*(?:%|percent\b|per cent\b)", lowered):
            window = lowered[max(0, match.start() - 18) : match.end() + 24]
            if not _CONFIDENCE_WORD_RE.search(window):
                continue
            value = float(match.group(1)) / 100.0
            if 0.0 <= value <= 1.0:
                return round(value, 4)
        for match in re.finditer(r"(?<![\d.])(0?\.\d{1,4})(?![\d.])", lowered):
            window = lowered[max(0, match.start() - 18) : match.end() + 24]
            if not _CONFIDENCE_WORD_RE.search(window):
                continue
            value = float(match.group(1))
            if 0.0 <= value <= 1.0:
                return round(value, 4)
        return None

    @staticmethod
    def _find_metric(sentence: str) -> str | None:
        """Return the earliest metric keyword mentioned by the sentence."""
        lowered = sentence.lower()
        best: tuple[int, str] | None = None
        for keyword in lexicons.METRIC_KEYWORDS:
            pattern = rf"(?<![A-Za-z0-9]){re.escape(keyword)}(?![A-Za-z0-9])"
            match = re.search(pattern, lowered)
            if match is not None and (best is None or match.start() < best[0]):
                best = (match.start(), keyword)
        return best[1] if best else None

    @staticmethod
    def _extract_target(sentence: str) -> str | None:
        """Return the short subject noun phrase that opens the sentence."""
        match = re.match(
            r"^(?:the|our|this|their|its|a|an)\s+"
            r"([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z][A-Za-z0-9_-]*){0,3})",
            sentence,
            re.IGNORECASE,
        )
        if match is None:
            return None
        kept: list[str] = []
        for word in match.group(1).split():
            if word.lower() in lexicons.TARGET_STOPWORDS:
                break
            kept.append(word)
            if len(kept) == 3:
                break
        return " ".join(kept) if kept else None

    def _extract_horizon(self, sentence: str) -> str | None:
        """Normalise a computable horizon to YYYY-MM-DD, else keep the phrase."""
        lowered = sentence.lower()
        match = re.search(r"\bby\s+(\d{4}-\d{2}-\d{2})\b", lowered)
        if match:
            return match.group(1)
        match = _DATE_RE.search(lowered)
        if match:
            return match.group(0)
        match = re.search(r"\bby\s+q([1-4])\s+(\d{4})\b", lowered)
        if match:
            return _quarter_start(int(match.group(1)), int(match.group(2))).isoformat()
        match = re.search(r"\bq([1-4])\s+(\d{4})\b", lowered)
        if match:
            return _quarter_start(int(match.group(1)), int(match.group(2))).isoformat()
        match = re.search(r"\bby\s+the\s+end\s+of\s+(\d{4})\b", lowered)
        if match:
            return date(int(match.group(1)), 12, 31).isoformat()
        match = re.search(
            r"\bby\s+(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{4})\b",
            lowered,
        )
        if match:
            return date(int(match.group(2)), _MONTHS[match.group(1)], 1).isoformat()
        match = re.search(r"\bwithin\s+(\d+)\s+(day|week|month|quarter|year)s?\b", lowered)
        if match:
            return self._shift(match.group(1), match.group(2))
        match = re.search(
            r"\b(?:in\s+the\s+|over\s+the\s+)?next\s+(\d+)\s+(day|week|month|quarter|year)s?\b",
            lowered,
        )
        if match:
            return self._shift(match.group(1), match.group(2))
        match = re.search(
            r"\b(?:within|in|over)\s+the\s+(?:next\s+)?(quarter|month|year|week)\b",
            lowered,
        )
        if match:
            return self._shift("1", match.group(1))
        match = re.search(
            r"\bby\s+(january|february|march|april|may|june|july|august|september|october|november|december)\b",
            lowered,
        )
        if match:
            return match.group(1).capitalize()
        return None

    def _shift(self, amount: str, unit: str) -> str | None:
        try:
            count = int(amount)
        except (TypeError, ValueError):
            return None
        if count <= 0:
            return None
        base = self._clock().date()
        normalised = _RELATIVE_UNITS.get(unit.lower())
        if normalised == "days":
            return (base + timedelta(days=count)).isoformat()
        if normalised == "weeks":
            return (base + timedelta(days=count * 7)).isoformat()
        if normalised == "months":
            return _add_months(base, count).isoformat()
        if normalised == "quarters":
            return _add_months(base, count * 3).isoformat()
        if normalised == "years":
            return _add_months(base, count * 12).isoformat()
        return None

    @staticmethod
    def _extract_evidence_refs(sentence: str) -> list[str]:
        """Collect citations, URLs and explicit attributions in text order."""
        found: list[tuple[int, str]] = []
        for match in re.finditer(r"\[\d+\]", sentence):
            found.append((match.start(), match.group(0)))
        for match in re.finditer(r"https?://[^\s,;)}\]]+", sentence):
            url = match.group(0).rstrip(".,;")
            found.append((match.start(), url))
        for match in re.finditer(r"according\s+to\s+([^,.;\n]+)", sentence, re.IGNORECASE):
            found.append((match.start(), match.group(0).strip()))
        found.sort(key=lambda item: item[0])
        refs: list[str] = []
        for _, ref in found:
            if ref not in refs:
                refs.append(ref)
        return refs

    @staticmethod
    def _extract_qualifiers(sentence: str) -> list[str]:
        """Collect hedge words that weaken an otherwise numeric statement."""
        found: list[tuple[int, str]] = []
        for word in lexicons.QUALIFIER_WORDS:
            pattern = rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])"
            for match in re.finditer(pattern, sentence, re.IGNORECASE):
                found.append((match.start(), word))
        found.sort(key=lambda item: item[0])
        qualifiers: list[str] = []
        for _, word in found:
            if word not in qualifiers:
                qualifiers.append(word)
        return qualifiers


_CAUSAL_CONNECTIVE_RE = _phrase_regex(lexicons.CAUSAL_CONNECTIVES_EN)
_CAUSAL_CONNECTIVE_ZH_RE = re.compile(
    "|".join(re.escape(item) for item in lexicons.CAUSAL_CONNECTIVES_ZH)
)
_CONFIDENCE_WORD_RE = re.compile(
    r"probab|chance|likelihood|confiden|certain|\bsure\b|odds|possible",
    re.IGNORECASE,
)


class ExtractionEngine:
    """Compose sentence splitting, claim extraction and overclaim detection.

    This is the object the gate, SDK and web playground call. The detector is
    imported lazily so ``veritygate.extractor.claims`` stays importable on its
    own and the two modules never form an import cycle.
    """

    def __init__(
        self,
        *,
        clock: Clock | None = None,
        llm_judge: Callable[[str, list[Claim]], list[dict]] | None = None,
    ) -> None:
        from veritygate.extractor.detectors import OverclaimDetector

        self._clock = clock
        self._extractor = ClaimExtractor(clock=clock)
        self._detector = OverclaimDetector(clock=clock, llm_judge=llm_judge)

    @property
    def extractor(self) -> ClaimExtractor:
        """The underlying claim extractor."""
        return self._extractor

    @property
    def detector(self) -> Any:
        """The underlying overclaim detector."""
        return self._detector

    def analyze(self, text: str) -> ExtractionResult:
        """Extract claims, detect violations and return all sentence spans."""
        sentences = self._extractor.split_sentences(text)
        claims = self._extractor.extract(text)
        violations = self._detector.detect(text, claims)
        return ExtractionResult(claims=claims, violations=violations, sentences=sentences)
