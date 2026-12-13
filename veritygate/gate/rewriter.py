"""Deterministic safe rewriting for overclaiming drafts.

The rewriter never invents evidence and never strengthens certainty. It only
performs three kinds of edit:

* round an over-precise number down (never up),
* replace absolute certainty wording with a hedged phrase that keeps the
  author's direction,
* attach, delete or flag missing framing (a timeframe, a source, a
  conditional note).

Every edit is anchored to the violation span reported by the detector, so the
rewriter is deterministic and can run repeatedly without drifting. It returns
the rewritten text and the number of edits that actually changed the draft.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from veritygate.extractor import lexicons
from veritygate.gate.policy import Policy
from veritygate.models import OverclaimPattern, Violation

_SENTENCE_TERMINATORS = frozenset(".!?;\u3002\uff01\uff1f\uff1b")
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
_PRIORITY_PRECISION = 0
_PRIORITY_CERTAINTY = 1
_PRIORITY_BLACKBOX = 2
_PRIORITY_PROBABILITY = 3
_PRIORITY_CAUSAL = 4
_PRIORITY_NOTE = 5

_ACTOR_ALTERNATION = "|".join(
    re.escape(actor)
    for actor in sorted(lexicons.THIRD_PARTY_ACTORS, key=len, reverse=True)
)
_MODAL_ALTERNATION = "|".join(
    re.escape(modal)
    for modal in sorted(lexicons.THIRD_PARTY_MODALS, key=len, reverse=True)
)
_ADVERB_ALTERNATION = "|".join(
    re.escape(adverb) for adverb in lexicons.THIRD_PARTY_ADVERBS
)
_THIRD_PARTY_FULL_RE = re.compile(
    rf"^(?P<prefix>(?:(?:the|our|their|this|its)\s+)?)"
    rf"(?P<actor>{_ACTOR_ALTERNATION})\s+"
    rf"(?P<modal>{_MODAL_ALTERNATION})"
    rf"(?:\s+(?:{_ADVERB_ALTERNATION}))*"
    r"\s+(?P<verb>[A-Za-z][A-Za-z-]*)$",
    re.IGNORECASE,
)
_BARE_CERTAINTY_TOKENS = frozenset({"100%", "100 percent", "100 per cent"})
_EVIDENCE_NOTE = " [source not cited]"
_DECISION_NOTE = " (this depends on a decision outside our control)"
_TIMEFRAME_NOTE = " over an unspecified timeframe (no window provided)"


@dataclass
class _Edit:
    """One anchored replacement or insertion."""

    start: int
    end: int
    replacement: str
    priority: int

    @property
    def is_insertion(self) -> bool:
        """True when the edit inserts text without replacing a span."""
        return self.start == self.end


class Rewriter:
    """Apply policy-controlled safe edits to violation spans."""

    def __init__(self, policy: Policy) -> None:
        self.policy = policy

    def rewrite(self, text: str, violations: Sequence[Violation]) -> tuple[str, int]:
        """Return ``(rewritten_text, applied_edit_count)``.

        The result is deterministic: the same draft and the same violations
        always produce the same replacement string.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text:
            return text, 0
        enabled = [
            violation
            for violation in violations
            if self.policy.rule_for(violation.pattern).enabled
        ]
        edits = self._build_edits(text, enabled)
        accepted = self._resolve(edits)
        if not accepted:
            return text, 0
        updated = text
        for edit in sorted(accepted, key=lambda item: (item.start, item.end), reverse=True):
            updated = updated[: edit.start] + edit.replacement + updated[edit.end :]
        updated = self._tidy(updated)
        return updated, len(accepted)

    # -- edit construction --------------------------------------------------

    def _build_edits(self, text: str, violations: Sequence[Violation]) -> list[_Edit]:
        rewrite = self.policy.rewrite
        round_precision = bool(rewrite.get("round_false_precision", True))
        add_timeframe = bool(rewrite.get("add_timeframe_note", True))
        add_evidence = bool(rewrite.get("add_evidence_note", True))
        max_note = int(rewrite.get("max_note_length", 220) or 0)
        timeframe_note = _TIMEFRAME_NOTE
        use_timeframe = add_timeframe and _note_fits(timeframe_note, max_note)
        edits: list[_Edit] = []
        probability_deletions: list[tuple[int, int]] = []
        if not use_timeframe:
            for violation in violations:
                if violation.pattern is not OverclaimPattern.UNWINDOWED_PROBABILITY:
                    continue
                span = _probability_number_span(text, violation)
                if span is not None:
                    probability_deletions.append(span)
        for violation in violations:
            pattern = violation.pattern
            if pattern is OverclaimPattern.PSEUDO_PRECISION:
                if not round_precision:
                    continue
                if any(
                    _spans_overlap((violation.start, violation.end), span)
                    for span in probability_deletions
                ):
                    continue
                replacement = _round_token(violation.excerpt)
                if replacement is None or replacement == violation.excerpt:
                    continue
                edits.append(
                    _Edit(violation.start, violation.end, replacement, _PRIORITY_PRECISION)
                )
            elif pattern is OverclaimPattern.ABSOLUTE_CERTAINTY:
                key = re.sub(r"\s+", " ", violation.excerpt.strip()).lower()
                if key in _BARE_CERTAINTY_TOKENS:
                    edits.append(
                        _Edit(violation.start, violation.end, "", _PRIORITY_CERTAINTY)
                    )
                    continue
                replacement = _hedge(violation.excerpt)
                if replacement is None or replacement == violation.excerpt:
                    continue
                edits.append(
                    _Edit(violation.start, violation.end, replacement, _PRIORITY_CERTAINTY)
                )
            elif pattern is OverclaimPattern.BLACKBOX_THIRD_PARTY:
                decision = _hedge_third_party(violation.excerpt)
                if decision is not None:
                    edits.append(
                        _Edit(
                            violation.start,
                            violation.end,
                            decision,
                            _PRIORITY_BLACKBOX,
                        )
                    )
                    if add_evidence and _note_fits(_DECISION_NOTE, max_note):
                        position = _sentence_end(text, violation.end)
                        edits.append(
                            _Edit(position, position, _DECISION_NOTE, _PRIORITY_NOTE)
                        )
                    continue
                replacement = _authority_replacement(violation.excerpt)
                if replacement is None:
                    replacement = "unverified commentary"
                edits.append(
                    _Edit(
                        violation.start,
                        violation.end,
                        replacement,
                        _PRIORITY_BLACKBOX,
                    )
                )
                if add_evidence and _note_fits(_EVIDENCE_NOTE, max_note):
                    position = _sentence_end(text, violation.end)
                    edits.append(
                        _Edit(position, position, _EVIDENCE_NOTE, _PRIORITY_NOTE)
                    )
            elif pattern is OverclaimPattern.UNWINDOWED_PROBABILITY:
                if use_timeframe:
                    edits.append(
                        _Edit(
                            violation.end,
                            violation.end,
                            timeframe_note,
                            _PRIORITY_PROBABILITY,
                        )
                    )
                    continue
                span = _probability_number_span(text, violation)
                if span is None:
                    continue
                edits.append(_Edit(span[0], span[1], "", _PRIORITY_PROBABILITY))
            elif pattern is OverclaimPattern.UNSUPPORTED_CAUSAL_LEAP:
                replacement = _soften_causal(violation.excerpt)
                if replacement is None or replacement == violation.excerpt:
                    continue
                edits.append(
                    _Edit(violation.start, violation.end, replacement, _PRIORITY_CAUSAL)
                )
            elif pattern is OverclaimPattern.INTERNAL_CONTRADICTION:
                note = ", conditional on the reported figures holding"
                if not _note_fits(note, max_note):
                    continue
                position = _sentence_end(text, violation.end)
                if position < violation.start:
                    position = min(violation.end, len(text))
                sentence_text = text[violation.start : position].lower()
                if "conditional on the reported figures" in sentence_text:
                    continue
                edits.append(_Edit(position, position, note, _PRIORITY_NOTE))
        return edits

    @staticmethod
    def _resolve(edits: Sequence[_Edit]) -> list[_Edit]:
        """Greedily accept non-conflicting edits, tightest priority first."""
        ordered = sorted(edits, key=lambda item: (item.priority, item.start, item.end))
        accepted: list[_Edit] = []
        for edit in ordered:
            if any(_edits_conflict(edit, other) for other in accepted):
                continue
            accepted.append(edit)
        return accepted

    # -- text repair --------------------------------------------------------

    def _tidy(self, text: str) -> str:
        cleaned = re.sub(r"[ \t]{2,}", " ", text)
        cleaned = re.sub(r"[ \t]+([,.;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"\(\s+", "(", cleaned)
        cleaned = re.sub(r"\s+\)", ")", cleaned)
        cleaned = re.sub(r"(^|[.!?\u3002\uff01\uff1f]\s+)[,;:]\s*", r"\1", cleaned)
        cleaned = _capitalise_sentence_starts(cleaned)
        return cleaned.strip()


def _spans_overlap(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return first[0] < second[1] and second[0] < first[1]


def _edits_conflict(first: _Edit, second: _Edit) -> bool:
    if first.is_insertion and second.is_insertion:
        return first.start == second.start
    if first.is_insertion:
        return second.start <= first.start < second.end
    if second.is_insertion:
        return first.start <= second.start < first.end
    return _spans_overlap((first.start, first.end), (second.start, second.end))


def _note_fits(note: str, max_note_length: int) -> bool:
    if max_note_length <= 0:
        return False
    return len(note.strip()) <= max_note_length


def _is_protected_dot(text: str, index: int) -> bool:
    """True when the dot at ``index`` is not a sentence boundary.

    Protects decimals (``96.2``), version numbers (``1.2.3``), ellipses,
    initialisms (``U.S.``), abbreviations (``e.g.``, ``vs.``) and URLs.
    """
    previous = text[index - 1] if index > 0 else ""
    following = text[index + 1] if index + 1 < len(text) else ""
    if previous.isdigit() and following.isdigit():
        return True
    if following == ".":
        return True
    if previous.isalpha() and following.isalpha():
        return True
    token_start = index
    while token_start > 0 and not text[token_start - 1].isspace():
        token_start -= 1
    token_end = index
    while token_end + 1 < len(text) and not text[token_end + 1].isspace():
        token_end += 1
    token = text[token_start : token_end + 1].lower()
    if "://" in token or token.startswith("www.") or "@" in token:
        return True
    cursor = index - 1
    while cursor >= 0 and (text[cursor].isalpha() or text[cursor] == "."):
        cursor -= 1
    return text[cursor + 1 : index].lower().rstrip(".") in _ABBREVIATIONS


def _is_terminator(text: str, index: int) -> bool:
    if text[index] not in _SENTENCE_TERMINATORS:
        return False
    if text[index] == "." and _is_protected_dot(text, index):
        return False
    return True


def _sentence_end(text: str, position: int) -> int:
    """Return the insertion point for a note near ``position``.

    The function stays inside the sentence that contains ``position``: it
    skips decimals, dates, abbreviations and URLs, never crosses a newline,
    and when ``position`` already sits just after a sentence terminator it
    returns that terminator so a note is inserted before it instead of in the
    following sentence.
    """
    length = len(text)
    index = max(0, min(position, length))
    if index > 0 and _is_terminator(text, index - 1):
        return index - 1
    if index < length and _is_terminator(text, index):
        return index
    sentence_start = 0
    cursor = index - 1
    while cursor >= 0:
        if text[cursor] in "\r\n":
            sentence_start = cursor + 1
            break
        if _is_terminator(text, cursor):
            sentence_start = cursor + 1
            break
        cursor -= 1
    cursor = max(index, sentence_start)
    while cursor < length:
        if text[cursor] in "\r\n":
            return cursor
        if _is_terminator(text, cursor):
            return cursor
        cursor += 1
    return length


def _probability_number_span(text: str, violation: Violation) -> tuple[int, int] | None:
    """Locate the numeric probability token, including its percent sign."""
    match = re.search(
        r"\d[\d,]*(?:\.\d+)?\s*(?:%|percent\b|per cent\b)?",
        text[violation.start : violation.end],
        re.IGNORECASE,
    )
    if match is None:
        return None
    return (violation.start + match.start(), violation.start + match.end())


def _format_number(value: float, *, grouping: bool = False) -> str:
    if abs(value - round(value)) < 1e-9:
        number = int(round(value))
        return f"{number:,}" if grouping else str(number)
    return f"{value:.1f}".rstrip("0").rstrip(".")


def _round_token(excerpt: str) -> str | None:
    """Return a lower-precision replacement for one number token, or None."""
    stripped = excerpt.strip()
    percent = re.fullmatch(
        r"(\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*(%|percent|per cent)",
        stripped,
        re.IGNORECASE,
    )
    if percent is not None:
        value = float(percent.group(1).replace(",", ""))
        suffix = "%" if percent.group(2) == "%" else " percent"
        if value < 1.0:
            return f"sub-1{suffix}"
        return f"{int(math.floor(value))}{suffix}"
    currency = re.fullmatch(
        r"\$\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)",
        stripped,
    )
    if currency is not None:
        raw = currency.group(1).replace(",", "")
        value = math.floor(float(raw))
        if value >= 10000:
            value = value // 1000 * 1000
        return f"${value:,.0f}"
    decimal = re.fullmatch(r"(\d+\.\d{2,})", stripped)
    if decimal is not None:
        value = float(decimal.group(1))
        if value < 1.0:
            return "sub-1"
        return _format_number(math.floor(value * 10) / 10)
    integer = re.fullmatch(r"(\d{1,3}(?:,\d{3})+|\d{5,})", stripped)
    if integer is not None:
        value = int(integer.group(1).replace(",", ""))
        value = value // 1000 * 1000
        return f"{value:,}"
    return None


def _contains_cjk(value: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in value)


def _replace_phrase(value: str, phrase: str, replacement: str) -> str:
    if _contains_cjk(phrase):
        return value.replace(phrase, replacement)
    pattern = re.compile(
        rf"(?<![A-Za-z0-9]){re.escape(phrase)}(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    return pattern.sub(replacement, value)


def _hedge(excerpt: str) -> str | None:
    """Map an absolute certainty trigger to a hedged phrase."""
    key = re.sub(r"\s+", " ", excerpt.strip()).lower()
    if _contains_cjk(key):
        for phrase in sorted(lexicons.HEDGE_REPLACEMENTS_ZH, key=len, reverse=True):
            if phrase in key:
                return key.replace(phrase, lexicons.HEDGE_REPLACEMENTS_ZH[phrase])
        return "\u53ef\u80fd"
    if key in lexicons.HEDGE_REPLACEMENTS_EN:
        return lexicons.HEDGE_REPLACEMENTS_EN[key]
    for phrase in sorted(lexicons.HEDGE_REPLACEMENTS_EN, key=len, reverse=True):
        if phrase in key:
            return key.replace(phrase, lexicons.HEDGE_REPLACEMENTS_EN[phrase])
    return "probably"


def _hedge_third_party(excerpt: str) -> str | None:
    """Replace a third-party decision modal with ``may``, or return None.

    ``The board will approve`` becomes ``The board may approve``. The actor
    and the decision verb stay intact, so the author's direction is preserved
    while the unsupported certainty is removed.
    """
    match = _THIRD_PARTY_FULL_RE.match(excerpt.strip())
    if match is None:
        return None
    prefix = match.group("prefix") or ""
    actor = match.group("actor")
    verb = match.group("verb")
    return f"{prefix}{actor} may {verb}"


def _authority_replacement(excerpt: str) -> str | None:
    """Replace anonymous attribution with grammatical unattributed wording.

    The returned phrase never contains a blackbox trigger, so a second pass
    cannot re-detect it. A trailing comma in the matched span is preserved.
    """
    body = excerpt.strip()
    trailing = ""
    if body.endswith(","):
        trailing = ","
        body = body[:-1].rstrip()
    if _contains_cjk(body):
        direct = lexicons.BLACKBOX_REPLACEMENTS_ZH.get(body)
        if direct is not None:
            return direct + trailing
        for phrase in sorted(
            lexicons.BLACKBOX_REPLACEMENTS_ZH, key=len, reverse=True
        ):
            if phrase in body:
                return body.replace(phrase, lexicons.BLACKBOX_REPLACEMENTS_ZH[phrase]) + trailing
        return None
    key = re.sub(r"\s+", " ", body).lower()
    direct = lexicons.BLACKBOX_REPLACEMENTS_EN.get(key)
    if direct is not None:
        return direct + trailing
    for phrase in sorted(lexicons.BLACKBOX_REPLACEMENTS_EN, key=len, reverse=True):
        if phrase in key:
            return key.replace(phrase, lexicons.BLACKBOX_REPLACEMENTS_EN[phrase]) + trailing
    return None


def _soften_causal(excerpt: str) -> str | None:
    """Replace conclusion words inside a causal clause with cautious wording."""
    updated = excerpt
    if _contains_cjk(updated):
        for phrase in sorted(lexicons.CONCLUSORY_REPLACEMENTS_ZH, key=len, reverse=True):
            updated = updated.replace(phrase, lexicons.CONCLUSORY_REPLACEMENTS_ZH[phrase])
        for phrase in sorted(lexicons.HEDGE_REPLACEMENTS_ZH, key=len, reverse=True):
            updated = updated.replace(phrase, lexicons.HEDGE_REPLACEMENTS_ZH[phrase])
        return updated if updated != excerpt else None
    for phrase in sorted(lexicons.CONCLUSORY_REPLACEMENTS_EN, key=len, reverse=True):
        updated = _replace_phrase(updated, phrase, lexicons.CONCLUSORY_REPLACEMENTS_EN[phrase])
    for phrase in sorted(lexicons.HEDGE_REPLACEMENTS_EN, key=len, reverse=True):
        updated = _replace_phrase(updated, phrase, lexicons.HEDGE_REPLACEMENTS_EN[phrase])
    return updated if updated != excerpt else None


def _capitalise_sentence_starts(text: str) -> str:
    """Uppercase the first letter of each sentence, skipping abbreviations."""
    characters = list(text)
    capitalise_next = True
    index = 0
    length = len(characters)
    while index < length:
        character = characters[index]
        if capitalise_next and character.isalpha():
            characters[index] = character.upper()
            capitalise_next = False
        elif character in _SENTENCE_TERMINATORS:
            if character == "." and _is_abbreviation_dot(characters, index):
                index += 1
                continue
            capitalise_next = True
        elif character in "\r\n":
            capitalise_next = True
        index += 1
    return "".join(characters)


def _is_abbreviation_dot(characters: list[str], index: int) -> bool:
    previous = characters[index - 1] if index > 0 else ""
    following = characters[index + 1] if index + 1 < len(characters) else ""
    if isinstance(previous, str) and previous.isdigit() and isinstance(following, str) and following.isdigit():
        return True
    if following == ".":
        return True
    cursor = index - 1
    while cursor >= 0 and (characters[cursor].isalpha() or characters[cursor] == "."):
        cursor -= 1
    token = "".join(characters[cursor + 1 : index]).lower().rstrip(".")
    return token in _ABBREVIATIONS
