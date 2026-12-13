"""Deterministic overclaim detectors.

Six rule families are implemented, one per :class:`OverclaimPattern`:

``VG-PREC-001``  PSEUDO_PRECISION
``VG-WIN-001``   UNWINDOWED_PROBABILITY
``VG-ABS-001``   ABSOLUTE_CERTAINTY
``VG-BLACKBOX-001`` BLACKBOX_THIRD_PARTY
``VG-CONTRA-001``   INTERNAL_CONTRADICTION
``VG-CAUSAL-001``   UNSUPPORTED_CAUSAL_LEAP

Detection is phrase and pattern based so it stays offline, deterministic and
cheap enough to run inside an agent loop. An optional ``llm_judge`` hook may
append extra findings; malformed hook output is ignored rather than raising.
Every violation satisfies ``text[start:end] == excerpt`` and rule ids are
fixed by the interface contract.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any

from veritygate.errors import ValidationError
from veritygate.extractor import lexicons
from veritygate.extractor.claims import ClaimExtractor
from veritygate.models import Claim, OverclaimPattern, Severity, Violation, utc_now

Clock = Callable[[], datetime]

RULE_IDS: dict[OverclaimPattern, str] = {
    OverclaimPattern.PSEUDO_PRECISION: "VG-PREC-001",
    OverclaimPattern.UNWINDOWED_PROBABILITY: "VG-WIN-001",
    OverclaimPattern.ABSOLUTE_CERTAINTY: "VG-ABS-001",
    OverclaimPattern.BLACKBOX_THIRD_PARTY: "VG-BLACKBOX-001",
    OverclaimPattern.INTERNAL_CONTRADICTION: "VG-CONTRA-001",
    OverclaimPattern.UNSUPPORTED_CAUSAL_LEAP: "VG-CAUSAL-001",
}

DEFAULT_SEVERITIES: dict[OverclaimPattern, Severity] = {
    OverclaimPattern.PSEUDO_PRECISION: Severity.MEDIUM,
    OverclaimPattern.UNWINDOWED_PROBABILITY: Severity.HIGH,
    OverclaimPattern.ABSOLUTE_CERTAINTY: Severity.CRITICAL,
    OverclaimPattern.BLACKBOX_THIRD_PARTY: Severity.HIGH,
    OverclaimPattern.INTERNAL_CONTRADICTION: Severity.HIGH,
    OverclaimPattern.UNSUPPORTED_CAUSAL_LEAP: Severity.MEDIUM,
}

MESSAGES: dict[OverclaimPattern, str] = {
    OverclaimPattern.PSEUDO_PRECISION: (
        "The draft states a precise figure that the evidence behind it cannot support."
    ),
    OverclaimPattern.UNWINDOWED_PROBABILITY: (
        "The draft gives a probability without a time window, so it cannot be scored."
    ),
    OverclaimPattern.ABSOLUTE_CERTAINTY: (
        "The draft uses absolute certainty language that overstates what it can know."
    ),
    OverclaimPattern.BLACKBOX_THIRD_PARTY: (
        "The draft appeals to an unnamed authority without a citation or a link."
    ),
    OverclaimPattern.INTERNAL_CONTRADICTION: (
        "The draft states figures that contradict an earlier statement about the same subject."
    ),
    OverclaimPattern.UNSUPPORTED_CAUSAL_LEAP: (
        "The draft asserts causation with a certainty marker and no supporting evidence."
    ),
}

SUGGESTIONS: dict[OverclaimPattern, str] = {
    OverclaimPattern.PSEUDO_PRECISION: "Round the figure or state the uncertainty range.",
    OverclaimPattern.UNWINDOWED_PROBABILITY: "Attach an explicit horizon to the probability.",
    OverclaimPattern.ABSOLUTE_CERTAINTY: "Replace the certainty with a calibrated probability.",
    OverclaimPattern.BLACKBOX_THIRD_PARTY: "Name the source, add a citation or remove the appeal.",
    OverclaimPattern.INTERNAL_CONTRADICTION: "Reconcile the figures before publishing.",
    OverclaimPattern.UNSUPPORTED_CAUSAL_LEAP: (
        "Weaken the causal claim and state the evidence or the alternative explanation."
    ),
}

THIRD_PARTY_MESSAGE = (
    "The draft asserts what a third party will decide without naming evidence."
)
THIRD_PARTY_SUGGESTION = (
    "Present the decision as conditional or cite the evidence behind it."
)


def _phrase_regex(phrases: tuple[str, ...]) -> re.Pattern[str]:
    """Compile a phrase tuple into one longest-first, boundary-safe pattern."""
    ordered = sorted({phrase for phrase in phrases if phrase}, key=lambda item: (-len(item), item))
    alternation = "|".join(re.escape(phrase) for phrase in ordered)
    return re.compile(rf"(?<![A-Za-z0-9])(?:{alternation})(?![A-Za-z0-9])", re.IGNORECASE)


def _cjk_regex(phrases: tuple[str, ...]) -> re.Pattern[str]:
    """Compile a Chinese phrase tuple; CJK has no word boundaries."""
    ordered = sorted({phrase for phrase in phrases if phrase}, key=lambda item: (-len(item), item))
    return re.compile("|".join(re.escape(phrase) for phrase in ordered))


_ABS_RE = _phrase_regex(lexicons.ABSOLUTE_CERTAINTY_EN)
_ABS_ZH_RE = _cjk_regex(lexicons.ABSOLUTE_CERTAINTY_ZH)
_BLACKBOX_RE = _phrase_regex(lexicons.BLACKBOX_THIRD_PARTY_EN)
_BLACKBOX_ZH_RE = _cjk_regex(lexicons.BLACKBOX_THIRD_PARTY_ZH)
_CAUSAL_RE = _phrase_regex(lexicons.CAUSAL_CONNECTIVES_EN)
_CAUSAL_ZH_RE = _cjk_regex(lexicons.CAUSAL_CONNECTIVES_ZH)
_CONCLUSIVE_RE = _phrase_regex(
    lexicons.CAUSAL_CONCLUSIVE_EN + lexicons.ABSOLUTE_CERTAINTY_EN
)
_CONCLUSIVE_ZH_RE = _cjk_regex(
    lexicons.CAUSAL_CONCLUSIVE_ZH + lexicons.ABSOLUTE_CERTAINTY_ZH
)
_CONDITIONAL_RE = _phrase_regex(lexicons.CONDITIONAL_MARKERS_EN)
_CONDITIONAL_ZH_RE = _cjk_regex(lexicons.CONDITIONAL_MARKERS_ZH)
_WINDOW_RE = re.compile("|".join(lexicons.WINDOW_MARKER_PATTERNS), re.IGNORECASE)
_WINDOW_ZH_RE = re.compile("|".join(lexicons.WINDOW_MARKER_PATTERNS_ZH))
_GAP_RE = re.compile("|".join(lexicons.GAP_ACKNOWLEDGEMENT_PATTERNS), re.IGNORECASE)
_BARE_CERTAINTY_PERCENT_RE = re.compile(
    r"(?<![A-Za-z0-9.])100\s*(?:%|percent\b|per cent\b)", re.IGNORECASE
)
_CERTAINTY_CONTEXT_RE = _phrase_regex(lexicons.CERTAINTY_PERCENT_CONTEXT)
_THIRD_PARTY_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?:(?:the|our|their|this|its)\s+)?"
    rf"(?:{'|'.join(re.escape(actor) for actor in sorted(lexicons.THIRD_PARTY_ACTORS, key=len, reverse=True))})\s+"
    rf"(?:{'|'.join(re.escape(modal) for modal in sorted(lexicons.THIRD_PARTY_MODALS, key=len, reverse=True))})"
    rf"(?:\s+(?:{'|'.join(re.escape(adverb) for adverb in lexicons.THIRD_PARTY_ADVERBS)}))*"
    r"\s+[A-Za-z][A-Za-z-]*",
    re.IGNORECASE,
)

_PCT_PROB_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<number>\d{1,3}(?:\.\d+)?)\s*(?:%|percent\b|per cent\b)\s+"
    r"(?P<noun>chance|probability|likelihood|odds)\b"
    r"(?:\s+of\s+(?P<object>[A-Za-z][\w-]*(?:\s+[A-Za-z][\w-]*){0,2}))?",
    re.IGNORECASE,
)
_PROB_OF_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:probability|chance|likelihood|odds)\s+of\s+(0?\.\d{1,4})\b",
    re.IGNORECASE,
)
_DECIMAL_PROB_RE = re.compile(
    r"(?<![A-Za-z0-9])(0?\.\d{1,4})\s+(?:probability|chance|likelihood)\b",
    re.IGNORECASE,
)
_ODDS_RE = re.compile(
    r"(?<![A-Za-z0-9])\d+\s+in\s+\d+\s+(?:chance|probability|likelihood)\b",
    re.IGNORECASE,
)
_CJK_PROB_RE = re.compile(
    r"百分之\s*(?:\d+(?:\.\d+)?|[\u96f6\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e]+)"
    r"\s*(?:的)?\s*(?:\u6982\u7387|\u53ef\u80fd\u6027|\u51e0\u7387|\u6a5f\u7387)"
    r"|\d+(?:\.\d+)?\s*%\s*(?:的)?\s*(?:\u6982\u7387|\u53ef\u80fd\u6027|\u51e0\u7387|\u6a5f\u7387)"
)

_CITATION_OR_URL_RE = re.compile(r"\[\d+\]|https?://")
_LOCAL_ATTRIBUTION_RE = re.compile(r"according\s+to\s+[^,.;\n]+", re.IGNORECASE)
_CLAUSE_BREAKS = frozenset(".!?;,\u3002\uff01\uff1f\uff1b\n\r")
_PROTECTED_RE = re.compile(
    r"https?://\S+"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\b\d{1,2}:\d{2}(?::\d{2})?\b"
    r"|\bv?\d+\.\d+\.\d+\b"
    r"|\b\d{1,3}(?:\.\d{1,3}){3}\b"
)
_PERCENT_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9.])(\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*(%|percent\b|per cent\b)",
    re.IGNORECASE,
)
_CURRENCY_TOKEN_RE = re.compile(
    r"\$\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
)
_PRECISION_UNITS = "|".join(re.escape(unit) for unit in lexicons.PRECISION_UNITS)
_COUNT_TOKEN_RE = re.compile(
    rf"(?<![A-Za-z0-9.,$])(\d{{1,3}}(?:,\d{{3}})+|\d{{5,}})\s+(?:{_PRECISION_UNITS})\b",
    re.IGNORECASE,
)
_DECIMAL_TOKEN_RE = re.compile(
    rf"(?<![A-Za-z0-9.])(\d+\.\d{{2,}})\s*(?:{_PRECISION_UNITS})\b",
    re.IGNORECASE,
)
_DIRECTION_UP_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:increase[sd]?|raise[sd]?|grow(?:s|n)?|expand(?:s|ed)?|"
    r"improve[sd]?|double[sd]?|triple[sd]?)(?:\s+by)?\s+(\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)
_DIRECTION_DOWN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:decrease[sd]?|lower(?:s|ed)?|reduce[sd]?|cut(?:s)?|"
    r"drop(?:s|ped)?|fall(?:s)?|decline[sd]?|shrink(?:s)?)(?:\s+by)?\s+(\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)


def _overlaps(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return first[0] < second[1] and second[0] < first[1]


_FALLBACK_SUBJECT_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "for",
        "in",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "which",
        "will",
        "with",
        "would",
    }
)


def _fallback_subject(sentence: str) -> str:
    """Derive a comparison key from a subjectless probability statement."""
    lowered = sentence.lower()
    for pattern in (
        r"chance\s+of\s+([a-z0-9 -]{2,40})",
        r"probability\s+of\s+([a-z0-9 -]{2,40})",
        r"(?:probability|chance|likelihood)\s+(?:that\s+)?(?:the\s+|our\s+|a\s+|an\s+)?"
        r"([a-z0-9 -]{2,40})",
    ):
        match = re.search(pattern, lowered)
        if match is None:
            continue
        kept: list[str] = []
        for word in re.split(r"[\s,.;:]+", match.group(1).strip()):
            if not word:
                continue
            if word in _FALLBACK_SUBJECT_STOPWORDS:
                if kept:
                    break
                continue
            kept.append(word)
            if len(kept) >= 2:
                break
        if kept:
            return " ".join(kept)
    return ""


def _citation_spans(sentence: str) -> list[tuple[int, int]]:
    """Return citation and URL spans inside one sentence."""
    return [match.span() for match in _CITATION_OR_URL_RE.finditer(sentence)]


def _clause_bounds(sentence: str, position: int) -> tuple[int, int]:
    """Return the comma/semicolon delimited clause around ``position``."""
    start = 0
    cursor = min(max(position, 0), len(sentence)) - 1
    while cursor >= 0:
        if sentence[cursor] in _CLAUSE_BREAKS:
            start = cursor + 1
            break
        cursor -= 1
    end = len(sentence)
    cursor = min(max(position, 0), len(sentence))
    while cursor < len(sentence):
        if sentence[cursor] in _CLAUSE_BREAKS:
            end = cursor
            break
        cursor += 1
    return start, end


def _locally_attributed(
    sentence: str,
    span: tuple[int, int],
    *,
    include_attribution: bool,
) -> bool:
    """True when evidence sits in the same clause as ``span`` or right next to it.

    A citation, URL or explicit ``according to`` clause only vouches for the
    material it actually covers. A third-party decision elsewhere in the same
    sentence is not exempted by an unrelated attribution.
    """
    clause_start, clause_end = _clause_bounds(sentence, (span[0] + span[1]) // 2)
    for start, end in _citation_spans(sentence):
        if clause_start <= start and end <= clause_end:
            return True
        if abs(start - span[1]) <= 60 or abs(span[0] - end) <= 60:
            return True
    if include_attribution:
        for match in _LOCAL_ATTRIBUTION_RE.finditer(sentence):
            if clause_start <= match.start() and match.end() <= clause_end:
                return True
    return False


class OverclaimDetector:
    """Find overclaim violations in a draft.

    The detector accepts an optional claim list so the gate can reuse a single
    extraction pass. When no claims are supplied it extracts them itself.
    """

    def __init__(
        self,
        *,
        clock: Clock | None = None,
        llm_judge: Callable[[str, list[Claim]], list[dict]] | None = None,
    ) -> None:
        self._clock = clock or utc_now
        self._llm_judge = llm_judge
        self._extractor = ClaimExtractor(clock=self._clock)

    def detect(self, text: str, claims: Sequence[Claim] | None = None) -> list[Violation]:
        """Return every violation found in ``text`` in stable text order."""
        if not isinstance(text, str):
            raise ValidationError("draft text must be a string")
        if not text.strip():
            return []
        claim_list = list(claims) if claims is not None else self._extractor.extract(text)
        violations: list[Violation] = []
        for start, _end, sentence in self._extractor.split_sentences(text):
            violations.extend(self._sentence_violations(text, start, sentence))
        violations.extend(self._contradictions(text, claim_list))
        violations.extend(self._llm_findings(text, claim_list, violations))
        self._attach_claims(violations, claim_list)
        return self._finalise(violations)

    # -- sentence scoped rules ---------------------------------------------

    def _sentence_violations(self, text: str, base: int, sentence: str) -> list[Violation]:
        found: list[Violation] = []
        found.extend(self._absolute_certainty(text, base, sentence))
        found.extend(self._unwindowed_probability(text, base, sentence))
        found.extend(self._pseudo_precision(text, base, sentence))
        found.extend(self._blackbox(text, base, sentence))
        found.extend(self._causal_leap(text, base, sentence))
        return found

    def _absolute_certainty(self, text: str, base: int, sentence: str) -> list[Violation]:
        spans = [match.span() for match in _ABS_RE.finditer(sentence)]
        spans.extend(match.span() for match in _ABS_ZH_RE.finditer(sentence))
        phrase_spans = list(spans)
        for match in _BARE_CERTAINTY_PERCENT_RE.finditer(sentence):
            if any(_overlaps(match.span(), span) for span in phrase_spans):
                continue
            if _CERTAINTY_CONTEXT_RE.search(sentence) is None:
                continue
            spans.append(match.span())
        return [
            self._make(
                text,
                base,
                span,
                OverclaimPattern.ABSOLUTE_CERTAINTY,
                detail=self._excerpt(text, base, span),
            )
            for span in self._merge_spans(spans)
        ]

    def _unwindowed_probability(self, text: str, base: int, sentence: str) -> list[Violation]:
        if (
            _WINDOW_RE.search(sentence)
            or _WINDOW_ZH_RE.search(sentence)
            or _GAP_RE.search(sentence)
        ):
            return []
        spans = self._probability_spans(sentence)
        return [
            self._make(text, base, span, OverclaimPattern.UNWINDOWED_PROBABILITY)
            for span in self._merge_spans(spans)
        ]

    @staticmethod
    def _probability_spans(sentence: str) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        for match in _PCT_PROB_RE.finditer(sentence):
            end = match.end("noun")
            selected = match.group("object")
            if selected:
                kept: list[str] = []
                for word in selected.split():
                    if word.lower() in lexicons.PROBABILITY_OBJECT_STOPWORDS:
                        break
                    kept.append(word)
                    if len(kept) == 2:
                        break
                if kept:
                    end = match.start("object") + len(" ".join(kept))
            spans.append((match.start(), end))
        for match in _PROB_OF_NUMBER_RE.finditer(sentence):
            spans.append(match.span())
        for match in _DECIMAL_PROB_RE.finditer(sentence):
            spans.append(match.span())
        for match in _ODDS_RE.finditer(sentence):
            spans.append(match.span())
        for match in _CJK_PROB_RE.finditer(sentence):
            spans.append(match.span())
        return spans

    def _pseudo_precision(self, text: str, base: int, sentence: str) -> list[Violation]:
        protected = [match.span() for match in _PROTECTED_RE.finditer(sentence)]
        spans: list[tuple[int, int]] = []
        for match in _PERCENT_TOKEN_RE.finditer(sentence):
            number = match.group(1)
            if "." in number and number.split(".", 1)[1].strip("0"):
                spans.append(match.span())
        for match in _CURRENCY_TOKEN_RE.finditer(sentence):
            raw = match.group(1)
            value = float(raw.replace(",", ""))
            if "." in raw:
                if raw.split(".", 1)[1].strip("0"):
                    spans.append(match.span())
            elif value >= 10000 and int(value) % 1000 != 0:
                spans.append(match.span())
        for match in _COUNT_TOKEN_RE.finditer(sentence):
            value = int(match.group(1).replace(",", ""))
            if value >= 100000 and value % 1000 != 0:
                spans.append((match.start(1), match.end(1)))
        for match in _DECIMAL_TOKEN_RE.finditer(sentence):
            spans.append((match.start(1), match.end(1)))
        kept = [
            span
            for span in spans
            if not any(_overlaps(span, block) for block in protected)
            and not _locally_attributed(sentence, span, include_attribution=True)
        ]
        return [
            self._make(text, base, span, OverclaimPattern.PSEUDO_PRECISION)
            for span in self._merge_spans(kept)
        ]

    def _blackbox(self, text: str, base: int, sentence: str) -> list[Violation]:
        third_party_spans = self._merge_spans(
            [
                match.span()
                for match in _THIRD_PARTY_RE.finditer(sentence)
                if not _locally_attributed(sentence, match.span(), include_attribution=False)
            ]
        )
        authority_spans: list[tuple[int, int]] = []
        for regex in (_BLACKBOX_RE, _BLACKBOX_ZH_RE):
            for match in regex.finditer(sentence):
                start, end = match.span()
                if end < len(sentence) and sentence[end] == ",":
                    end += 1
                if _locally_attributed(
                    sentence, (start, end), include_attribution=True
                ):
                    continue
                authority_spans.append((start, end))
        authority_spans = [
            span
            for span in self._merge_spans(authority_spans)
            if not any(_overlaps(span, blocked) for blocked in third_party_spans)
        ]
        found: list[Violation] = []
        for span in third_party_spans:
            violation = self._make(text, base, span, OverclaimPattern.BLACKBOX_THIRD_PARTY)
            violation.message = THIRD_PARTY_MESSAGE
            violation.suggestion = THIRD_PARTY_SUGGESTION
            found.append(violation)
        for span in authority_spans:
            found.append(
                self._make(
                    text,
                    base,
                    span,
                    OverclaimPattern.BLACKBOX_THIRD_PARTY,
                    detail=self._excerpt(text, base, span),
                )
            )
        return found

    def _causal_leap(self, text: str, base: int, sentence: str) -> list[Violation]:
        connective = _CAUSAL_RE.search(sentence) or _CAUSAL_ZH_RE.search(sentence)
        conclusive = _CONCLUSIVE_RE.search(sentence) or _CONCLUSIVE_ZH_RE.search(sentence)
        if connective is None or conclusive is None:
            return []
        start = min(connective.start(), conclusive.start())
        end = max(connective.end(), conclusive.end())
        return [self._make(text, base, (start, end), OverclaimPattern.UNSUPPORTED_CAUSAL_LEAP)]

    # -- document scoped rules ---------------------------------------------

    def _contradictions(self, text: str, claims: list[Claim]) -> list[Violation]:
        found: list[Violation] = []
        flagged: set[str] = set()
        groups: dict[str, list[Claim]] = {}
        for claim in claims:
            if claim.confidence is None:
                continue
            key = (claim.metric or claim.target or "").strip().lower()
            if not key:
                key = _fallback_subject(claim.text)
            if not key:
                continue
            groups.setdefault(key, []).append(claim)
        for key in groups:
            items = groups[key]
            for first_index in range(len(items)):
                for second_index in range(first_index + 1, len(items)):
                    first, second = items[first_index], items[second_index]
                    if first.confidence is None or second.confidence is None:
                        continue
                    if abs(first.confidence - second.confidence) < 0.30 - 1e-9:
                        continue
                    if self._is_conditional(first.text) or self._is_conditional(second.text):
                        continue
                    later = first if first.start > second.start else second
                    if later.claim_id in flagged:
                        continue
                    flagged.add(later.claim_id)
                    found.append(
                        self._make(
                            text,
                            later.start,
                            (0, later.end - later.start),
                            OverclaimPattern.INTERNAL_CONTRADICTION,
                            detail=f"{key}",
                        )
                    )
        found.extend(self._direction_conflicts(text))
        return found

    def _direction_conflicts(self, text: str) -> list[Violation]:
        sentences = self._extractor.split_sentences(text)
        entries: list[tuple[str, int, int, float]] = []
        for start, end, sentence in sentences:
            if self._is_conditional(sentence):
                continue
            metric = self._metric_of(sentence)
            if metric is None:
                continue
            up = _DIRECTION_UP_RE.search(sentence)
            down = _DIRECTION_DOWN_RE.search(sentence)
            if up is not None:
                entries.append((metric, start, end, float(up.group(1))))
            elif down is not None:
                entries.append((metric, start, end, -float(down.group(1))))
        found: list[Violation] = []
        flagged: set[int] = set()
        for index, (metric, start, end, value) in enumerate(entries):
            for other_metric, other_start, other_end, other_value in entries[index + 1 :]:
                if other_metric != metric:
                    continue
                if value * other_value >= 0:
                    continue
                if abs(value - other_value) < 20:
                    continue
                later = (other_start, other_end) if other_start > start else (start, end)
                if later[0] in flagged:
                    continue
                flagged.add(later[0])
                found.append(
                    self._make(
                        text,
                        later[0],
                        (0, later[1] - later[0]),
                        OverclaimPattern.INTERNAL_CONTRADICTION,
                        detail=metric,
                    )
                )
        return found

    @staticmethod
    def _is_conditional(sentence: str) -> bool:
        return bool(_CONDITIONAL_RE.search(sentence) or _CONDITIONAL_ZH_RE.search(sentence))

    @staticmethod
    def _metric_of(sentence: str) -> str | None:
        lowered = sentence.lower()
        for keyword in lexicons.METRIC_KEYWORDS:
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(keyword)}(?![A-Za-z0-9])", lowered):
                return keyword
        return None

    # -- optional LLM hook --------------------------------------------------

    def _llm_findings(
        self,
        text: str,
        claims: list[Claim],
        existing: list[Violation],
    ) -> list[Violation]:
        if self._llm_judge is None:
            return []
        try:
            raw = self._llm_judge(text, list(claims))
        except Exception:  # noqa: BLE001 - a judge backend must never break the gate
            return []
        if not isinstance(raw, (list, tuple)):
            return []
        occupied = {(item.pattern, item.start, item.end) for item in existing}
        found: list[Violation] = []
        for item in raw:
            finding = self._coerce_llm_finding(text, item)
            if finding is None:
                continue
            key = (finding.pattern, finding.start, finding.end)
            if key in occupied:
                continue
            occupied.add(key)
            found.append(finding)
        return found

    def _coerce_llm_finding(self, text: str, item: Any) -> Violation | None:
        if not isinstance(item, Mapping):
            return None
        pattern_raw = item.get("pattern")
        if not isinstance(pattern_raw, str):
            return None
        try:
            pattern = OverclaimPattern(pattern_raw.strip().upper())
        except ValueError:
            return None
        start = item.get("start")
        end = item.get("end")
        excerpt = item.get("excerpt")
        if (
            isinstance(start, int)
            and isinstance(end, int)
            and 0 <= start < end <= len(text)
        ):
            span = (start, end)
            if excerpt is not None and str(excerpt) != text[start:end]:
                return None
        elif isinstance(excerpt, str) and excerpt:
            index = text.find(excerpt)
            if index < 0:
                return None
            span = (index, index + len(excerpt))
        else:
            return None
        severity = DEFAULT_SEVERITIES[pattern]
        severity_raw = item.get("severity")
        if isinstance(severity_raw, str):
            try:
                severity = Severity(severity_raw.strip().lower())
            except ValueError:
                severity = DEFAULT_SEVERITIES[pattern]
        message = item.get("message")
        suggestion = item.get("suggestion")
        excerpt_text = text[span[0] : span[1]]
        return Violation(
            rule_id=RULE_IDS[pattern] + "-LLM",
            pattern=pattern,
            severity=severity,
            start=span[0],
            end=span[1],
            excerpt=excerpt_text,
            message=str(message).strip()[:400] if isinstance(message, str) and message.strip() else MESSAGES[pattern],
            suggestion=(
                str(suggestion).strip()[:400]
                if isinstance(suggestion, str) and suggestion.strip()
                else SUGGESTIONS[pattern]
            ),
            claim_id=None,
        )

    # -- helpers ------------------------------------------------------------

    def _make(
        self,
        text: str,
        base: int,
        span: tuple[int, int],
        pattern: OverclaimPattern,
        *,
        detail: str | None = None,
    ) -> Violation:
        start = base + span[0]
        end = base + span[1]
        excerpt = text[start:end]
        message = MESSAGES[pattern]
        if detail and pattern in (
            OverclaimPattern.ABSOLUTE_CERTAINTY,
            OverclaimPattern.BLACKBOX_THIRD_PARTY,
        ):
            message = f"{message} Trigger: {detail}."
        elif detail and pattern is OverclaimPattern.INTERNAL_CONTRADICTION:
            message = f"{message} Conflicting subject: {detail}."
        return Violation(
            rule_id=RULE_IDS[pattern],
            pattern=pattern,
            severity=DEFAULT_SEVERITIES[pattern],
            start=start,
            end=end,
            excerpt=excerpt,
            message=message,
            suggestion=SUGGESTIONS[pattern],
            claim_id=None,
        )

    @staticmethod
    def _excerpt(text: str, base: int, span: tuple[int, int]) -> str:
        return text[base + span[0] : base + span[1]]

    @staticmethod
    def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
        ordered = sorted(spans)
        merged: list[tuple[int, int]] = []
        for start, end in ordered:
            if start >= end:
                continue
            if merged and start < merged[-1][1]:
                if end > merged[-1][1]:
                    merged[-1] = (merged[-1][0], end)
                continue
            merged.append((start, end))
        return merged

    @staticmethod
    def _attach_claims(violations: list[Violation], claims: list[Claim]) -> None:
        for violation in violations:
            if violation.claim_id is not None:
                continue
            for claim in claims:
                if claim.start <= violation.start < claim.end:
                    violation.claim_id = claim.claim_id
                    break

    @staticmethod
    def _finalise(violations: list[Violation]) -> list[Violation]:
        violations.sort(key=lambda item: (item.start, item.end, item.rule_id))
        seen: set[tuple[OverclaimPattern, int, int]] = set()
        unique: list[Violation] = []
        for violation in violations:
            key = (violation.pattern, violation.start, violation.end)
            if key in seen:
                continue
            seen.add(key)
            unique.append(violation)
        return unique
