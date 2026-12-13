"""Calibration statistics for resolved predictions.

Every function takes a sequence of ``(confidence, credit)`` pairs, where
``confidence`` is the probability the agent stated and ``credit`` is the outcome
credit from :func:`veritygate.models.outcome_credit` (1.0 confirmed, 0.5 partial,
0.0 failed). Void predictions must be removed before this layer, exactly as the
interface contract requires.

The formulas are deliberately literal and are part of the public contract:

* ``Brier = mean((p - y) ** 2)``
* ``LogLoss = mean(-(y * ln(p) + (1 - y) * ln(1 - p)))`` with ``p`` clipped to
  ``[eps, 1 - eps]``
* bins are equal width over ``[0, 1]``; a value of ``1.0`` belongs to the last
  bin; a bin's accuracy is the mean credit of its members and its gap is
  ``mean_confidence - accuracy``
* ``ECE = sum_b (n_b / N) * abs(acc_b - conf_b)`` over non-empty bins, weighted
  by the full ``N``
* ``overconfidence_bias = mean(confidence) - mean(credit)``

Statistics are rounded to ten decimal places so that reports do not carry binary
representation noise such as ``0.30000000000000004``; no observable precision is
lost at that scale.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from veritygate.models import CalibrationReport, ReliabilityBin

__all__ = [
    "brier_score",
    "calibration_report",
    "expected_calibration_error",
    "log_loss",
    "overconfidence_bias",
    "reliability_bins",
]

_ROUND_DIGITS = 10
_MAX_BINS = 1000
_DEFAULT_EPS = 1e-6


def _round(value: float) -> float:
    """Round a statistic to ten decimals to remove float representation noise."""
    return round(float(value), _ROUND_DIGITS)


def _normalise_pairs(
    pairs: Sequence[tuple[float, float]] | None,
    *,
    caller: str,
) -> list[tuple[float, float]]:
    """Validate a pair sequence and return a list of float tuples.

    Raises ``ValueError`` for a malformed pair, a non-numeric value, or a
    confidence/credit outside ``[0, 1]``.
    """
    if pairs is None:
        raise ValueError(f"{caller} requires a sequence of (confidence, credit) pairs")
    items: list[tuple[float, float]] = []
    for index, pair in enumerate(pairs):
        try:
            confidence, credit = pair
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{caller}: pair {index} must be a (confidence, credit) sequence"
            ) from exc
        try:
            probability = float(confidence)
            outcome = float(credit)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{caller}: pair {index} must contain numbers") from exc
        if math.isnan(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(
                f"{caller}: pair {index} confidence {confidence!r} is outside [0, 1]"
            )
        if math.isnan(outcome) or not 0.0 <= outcome <= 1.0:
            raise ValueError(f"{caller}: pair {index} credit {credit!r} is outside [0, 1]")
        items.append((probability, outcome))
    return items


def _normalise_bins(n_bins: int) -> int:
    """Validate the bin count."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int):
        raise ValueError("n_bins must be a positive integer")
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    if n_bins > _MAX_BINS:
        raise ValueError(f"n_bins must be at most {_MAX_BINS}")
    return n_bins


def _normalise_eps(eps: float) -> float:
    """Validate the probability clip used by log loss."""
    try:
        value = float(eps)
    except (TypeError, ValueError) as exc:
        raise ValueError("eps must be a number in the open interval (0, 0.5)") from exc
    if math.isnan(value) or not 0.0 < value < 0.5:
        raise ValueError("eps must be in the open interval (0, 0.5)")
    return value


def _bin_index(probability: float, n_bins: int) -> int:
    """Return the equal-width bin index, clamping ``1.0`` into the last bin."""
    return min(int(probability * n_bins), n_bins - 1)


def _bin_stats(
    items: list[tuple[float, float]],
    n_bins: int,
) -> list[tuple[int, float | None, float | None]]:
    """Return ``(count, mean_confidence, accuracy)`` for each equal-width bin."""
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for probability, outcome in items:
        buckets[_bin_index(probability, n_bins)].append((probability, outcome))
    stats: list[tuple[int, float | None, float | None]] = []
    for bucket in buckets:
        members = len(bucket)
        if not members:
            stats.append((0, None, None))
            continue
        mean_confidence = math.fsum(probability for probability, _ in bucket) / members
        accuracy = math.fsum(outcome for _, outcome in bucket) / members
        stats.append((members, mean_confidence, accuracy))
    return stats


def _mean_confidence(items: list[tuple[float, float]]) -> float:
    """Mean stated confidence over non-empty pairs."""
    return math.fsum(probability for probability, _ in items) / len(items)


def _mean_credit(items: list[tuple[float, float]]) -> float:
    """Mean outcome credit over non-empty pairs."""
    return math.fsum(outcome for _, outcome in items) / len(items)


def _brier(items: list[tuple[float, float]]) -> float:
    """Brier score over already validated non-empty pairs."""
    total = math.fsum((probability - outcome) ** 2 for probability, outcome in items)
    return _round(total / len(items))


def _log_loss(items: list[tuple[float, float]], eps: float) -> float:
    """Log loss over already validated non-empty pairs."""
    terms: list[float] = []
    for probability, outcome in items:
        clipped = min(max(probability, eps), 1.0 - eps)
        terms.append(-(outcome * math.log(clipped) + (1.0 - outcome) * math.log(1.0 - clipped)))
    return _round(math.fsum(terms) / len(items))


def _ece(items: list[tuple[float, float]], n_bins: int) -> float:
    """Expected calibration error over already validated non-empty pairs."""
    stats = _bin_stats(items, n_bins)
    total = len(items)
    terms = [
        (members / total) * abs(accuracy - mean_confidence)
        for members, mean_confidence, accuracy in stats
        if members and mean_confidence is not None and accuracy is not None
    ]
    return _round(math.fsum(terms))


def _bias(items: list[tuple[float, float]]) -> float:
    """Mean confidence minus mean credit over already validated non-empty pairs."""
    return _round(_mean_confidence(items) - _mean_credit(items))


def brier_score(pairs: Sequence[tuple[float, float]] | None) -> float:
    """Return the mean squared error between stated confidence and credit.

    Raises ``ValueError`` when ``pairs`` is empty or malformed.
    """
    items = _normalise_pairs(pairs, caller="brier_score")
    if not items:
        raise ValueError("brier_score requires at least one (confidence, credit) pair")
    return _brier(items)


def log_loss(pairs: Sequence[tuple[float, float]] | None, *, eps: float = _DEFAULT_EPS) -> float:
    """Return the mean binary log loss with probabilities clipped to ``[eps, 1-eps]``.

    Raises ``ValueError`` when ``pairs`` is empty or malformed, or when ``eps``
    is outside ``(0, 0.5)``.
    """
    epsilon = _normalise_eps(eps)
    items = _normalise_pairs(pairs, caller="log_loss")
    if not items:
        raise ValueError("log_loss requires at least one (confidence, credit) pair")
    return _log_loss(items, epsilon)


def reliability_bins(
    pairs: Sequence[tuple[float, float]] | None,
    n_bins: int = 10,
) -> list[ReliabilityBin]:
    """Return ``n_bins`` equal-width reliability bins.

    Empty bins keep ``count=0`` and ``None`` statistics. An empty pair sequence
    is valid here and returns ``n_bins`` empty bins.
    """
    count = _normalise_bins(n_bins)
    items = _normalise_pairs(pairs, caller="reliability_bins")
    stats = _bin_stats(items, count)
    bins: list[ReliabilityBin] = []
    for index, (members, mean_confidence, accuracy) in enumerate(stats):
        gap = None
        if mean_confidence is not None and accuracy is not None:
            gap = _round(mean_confidence - accuracy)
        bins.append(
            ReliabilityBin(
                index=index,
                lower=index / count,
                upper=(index + 1) / count,
                count=members,
                mean_confidence=None if mean_confidence is None else _round(mean_confidence),
                accuracy=None if accuracy is None else _round(accuracy),
                gap=gap,
            )
        )
    return bins


def expected_calibration_error(
    pairs: Sequence[tuple[float, float]] | None,
    n_bins: int = 10,
) -> float:
    """Return the ECE weighted by the full sample count ``N``.

    Raises ``ValueError`` when ``pairs`` is empty or malformed.
    """
    count = _normalise_bins(n_bins)
    items = _normalise_pairs(pairs, caller="expected_calibration_error")
    if not items:
        raise ValueError("expected_calibration_error requires at least one pair")
    return _ece(items, count)


def overconfidence_bias(pairs: Sequence[tuple[float, float]] | None) -> float:
    """Return ``mean(confidence) - mean(credit)``; positive means overconfident.

    Raises ``ValueError`` when ``pairs`` is empty or malformed.
    """
    items = _normalise_pairs(pairs, caller="overconfidence_bias")
    if not items:
        raise ValueError("overconfidence_bias requires at least one pair")
    return _bias(items)


def calibration_report(
    pairs: Sequence[tuple[float, float]] | None,
    *,
    n_bins: int = 10,
    meta: dict[str, Any] | None = None,
) -> CalibrationReport:
    """Build a :class:`~veritygate.models.CalibrationReport`.

    An empty pair sequence returns ``n=0`` with ``None`` metrics and ``n_bins``
    empty reliability bins, which is how the dashboard renders a fresh ledger.
    """
    count = _normalise_bins(n_bins)
    items = _normalise_pairs(pairs, caller="calibration_report")
    metadata: dict[str, Any] = {}
    if meta is not None:
        try:
            metadata = dict(meta)
        except (TypeError, ValueError) as exc:
            raise ValueError("meta must be a mapping") from exc
    bins = reliability_bins(items, n_bins=count)
    if not items:
        return CalibrationReport(n=0, bins=bins, n_bins=count, meta=metadata)
    return CalibrationReport(
        n=len(items),
        brier_score=_brier(items),
        log_loss=_log_loss(items, _DEFAULT_EPS),
        ece=_ece(items, count),
        overconfidence_bias=_bias(items),
        mean_confidence=_round(_mean_confidence(items)),
        accuracy=_round(_mean_credit(items)),
        bins=bins,
        n_bins=count,
        meta=metadata,
    )
