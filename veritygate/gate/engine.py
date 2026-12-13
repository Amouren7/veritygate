"""Policy-driven overclaim gate.

The gate applies a :class:`~veritygate.gate.policy.Policy` to the raw
detections of the extractor, decides whether the draft is blocked, scores its
risk, adjusts forecast confidences and optionally runs the safe rewriter.

The blocked decision always describes the original draft. ``adjust_confidence``
is exported separately because the SDK and the benchmark runner also read the
per-claim adjusted confidence directly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from veritygate.config import DEFAULT_POLICY
from veritygate.errors import ValidationError
from veritygate.extractor import ExtractionEngine
from veritygate.gate.policy import Policy, load_policy
from veritygate.gate.rewriter import Rewriter
from veritygate.models import (
    Claim,
    ClaimType,
    GateResult,
    OverclaimPattern,
    Severity,
    Violation,
)

SEVERITY_WEIGHTS: dict[Severity, int] = {
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 4,
    Severity.CRITICAL: 7,
}
RISK_DIVISOR = 12.0
_CONFIDENCE_CLAIM_TYPES = frozenset(
    {ClaimType.FALSIFIABLE_FORECAST, ClaimType.QUANTITATIVE_ESTIMATE}
)


def adjust_confidence(
    claim: Claim,
    violations: Sequence[Violation],
    policy: Policy,
) -> float | None:
    """Return the policy-adjusted confidence for one claim.

    Violations are attributed to the claim by ``claim_id`` or by span overlap.
    Multipliers are applied first, then per-pattern caps, then the policy-wide
    cap. The result never exceeds the stated confidence and is truncated (not
    rounded up) to four decimals. ``None`` is returned when the claim has no
    numeric confidence.
    """
    if claim.confidence is None:
        return None
    patterns: list[OverclaimPattern] = []
    for violation in violations:
        if not _attributed_to(claim, violation):
            continue
        if not policy.rule_for(violation.pattern).enabled:
            continue
        if violation.pattern not in patterns:
            patterns.append(violation.pattern)
    adjusted = float(claim.confidence)
    for pattern in patterns:
        multiplier = policy.confidence_adjustments.get(pattern, {}).get("multiplier")
        if multiplier is not None:
            adjusted *= float(multiplier)
    for pattern in patterns:
        cap = policy.confidence_adjustments.get(pattern, {}).get("cap")
        if cap is not None:
            adjusted = min(adjusted, float(cap))
    adjusted = min(adjusted, float(policy.confidence_cap))
    adjusted = min(adjusted, float(claim.confidence))
    adjusted = max(0.0, adjusted)
    return math.floor(adjusted * 10000.0 + 1e-9) / 10000.0


def _attributed_to(claim: Claim, violation: Violation) -> bool:
    if violation.claim_id is not None and violation.claim_id == claim.claim_id:
        return True
    return violation.start < claim.end and violation.end > claim.start


class GateEngine:
    """Run drafts through a policy and optionally rewrite them safely."""

    def __init__(
        self,
        policy: Policy | str = DEFAULT_POLICY,
        *,
        extractor: ExtractionEngine | None = None,
    ) -> None:
        self.policy: Policy = policy if isinstance(policy, Policy) else load_policy(policy)
        self.extractor: ExtractionEngine = extractor or ExtractionEngine()
        self.rewriter = Rewriter(self.policy)

    def check(
        self,
        text: str,
        *,
        rewrite: bool = False,
        feedback_brief: str | None = None,
    ) -> GateResult:
        """Analyse a draft and return a complete :class:`GateResult`.

        ``blocked`` refers to the original draft and is computed before any
        rewriting. When ``rewrite`` is true the safe substitute is available
        on ``rewritten_text``; residual high-severity findings after the last
        pass are counted in ``metadata["residual_violations"]``.
        """
        if not isinstance(text, str):
            raise ValidationError("draft text must be a string")
        extraction = self.extractor.analyze(text)
        claims = list(extraction.claims)
        violations = self._apply_policy(extraction.violations)
        result = GateResult(
            draft=text,
            policy_id=self.policy.policy_id,
            claims=claims,
            violations=violations,
            blocked=self._is_blocked(violations),
            risk_score=self._risk_score(violations),
            feedback_brief=feedback_brief,
        )
        result.adjusted_confidences = self._adjusted_confidences(claims, violations)
        metadata: dict[str, object] = {
            "mode": self.policy.mode,
            "block_at": self.policy.block_at.value,
            "violation_count": len(violations),
            "pattern_counts": _pattern_counts(violations),
            "rewrite_requested": rewrite,
            "residual_violations": 0,
        }
        if rewrite:
            rewritten, passes, edits, residual = self._rewrite(text, violations)
            residual_high = [
                item for item in residual if item.severity.rank >= Severity.HIGH.rank
            ]
            result.rewritten_text = rewritten
            result.rewrite_applied = rewritten != text
            result.iterations = passes
            metadata["rewrite_edits"] = edits
            metadata["residual_violations"] = len(residual_high)
            metadata["residual_pattern_counts"] = _pattern_counts(residual_high)
        result.metadata = metadata
        return result

    # -- policy application -------------------------------------------------

    def _apply_policy(self, violations: Sequence[Violation]) -> list[Violation]:
        applied: list[Violation] = []
        for violation in violations:
            rule = self.policy.rule_for(violation.pattern)
            if not rule.enabled:
                continue
            if rule.severity is not None:
                violation.severity = rule.severity
            applied.append(violation)
        return applied

    def _is_blocked(self, violations: Sequence[Violation]) -> bool:
        if self.policy.mode != "enforce":
            return False
        for violation in violations:
            rule = self.policy.rule_for(violation.pattern)
            if rule.action == "block":
                return True
            if (
                rule.action == "rewrite"
                and violation.severity.rank >= self.policy.block_at.rank
            ):
                return True
        return False

    @staticmethod
    def _risk_score(violations: Sequence[Violation]) -> float:
        total = sum(SEVERITY_WEIGHTS[item.severity] for item in violations)
        return round(min(1.0, total / RISK_DIVISOR), 4)

    def _adjusted_confidences(
        self,
        claims: Sequence[Claim],
        violations: Sequence[Violation],
    ) -> dict[str, float]:
        adjusted: dict[str, float] = {}
        for claim in claims:
            if claim.claim_type not in _CONFIDENCE_CLAIM_TYPES:
                continue
            value = adjust_confidence(claim, violations, self.policy)
            if value is not None:
                adjusted[claim.claim_id] = value
        return adjusted

    # -- rewrite pipeline ---------------------------------------------------

    def _rewrite(
        self,
        text: str,
        initial_violations: Sequence[Violation],
    ) -> tuple[str, int, int, list[Violation]]:
        current = text
        violations = list(initial_violations)
        passes = 0
        edits = 0
        for _ in range(max(0, self.policy.max_rewrite_iterations)):
            rewritten, applied = self.rewriter.rewrite(current, violations)
            if applied == 0 or rewritten == current:
                break
            current = rewritten
            passes += 1
            edits += applied
            extraction = self.extractor.analyze(current)
            violations = self._apply_policy(extraction.violations)
        return current, passes, edits, violations


def _pattern_counts(violations: Sequence[Violation]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for pattern in OverclaimPattern:
        count = sum(1 for item in violations if item.pattern is pattern)
        if count:
            counts[pattern.value] = count
    return counts
