"""Turn calibration statistics into a short feedback brief for an agent prompt.

The injector reads the ledger through :class:`~veritygate.calibration.engine.CalibrationEngine`
and renders one deterministic English paragraph for five cases:

1. no resolved predictions on record,
2. a sample below the configured threshold,
3. an overconfidence gap,
4. an underconfidence gap,
5. a calibrated record inside the tolerance band.

The text is stable for stable data (no timestamps, no randomness, no emoji), so
it can be compared in tests and cached by callers. Percentages are whole numbers
and Brier/ECE carry two decimals.

The brief can be scoped to one agent and, optionally, to one forecast domain, so
a dashboard showing a domain filter never mixes the numbers of two domains.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from veritygate.calibration.engine import CalibrationEngine
from veritygate.models import CalibrationReport, to_iso, utc_now

__all__ = ["CalibrationFeedbackInjector"]


def _positive_int(value: Any, field: str) -> int:
    """Validate a positive integer parameter."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be a positive integer")
    if value < 1:
        raise ValueError(f"{field} must be at least 1")
    return value


def _threshold(value: Any, field: str) -> float:
    """Validate a calibration threshold inside ``[-1, 1]``."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a number in [-1, 1]") from exc
    if math.isnan(number) or not -1.0 <= number <= 1.0:
        raise ValueError(f"{field} must be a number in [-1, 1]")
    return number


def _format_metric(value: float | None) -> str:
    """Format Brier/ECE with two decimals, or ``n/a`` when absent."""
    return "n/a" if value is None else f"{value:.2f}"


class CalibrationFeedbackInjector:
    """Render the calibration brief that a prompt prepends to a draft request.

    Parameters
    ----------
    ledger_or_engine:
        A ledger exposing ``list_predictions`` or an already built
        :class:`~veritygate.calibration.engine.CalibrationEngine`.
    min_samples:
        Resolved predictions required before a gap is reported.
    window_days:
        Default lookback window in days.
    overconfidence_threshold:
        A gap above this value is reported as overconfidence.
    underconfidence_threshold:
        A gap below this value is reported as underconfidence.
    clock:
        Callable returning the reference ``datetime`` for the lookback window.
        When omitted and an engine is supplied, the engine's own clock is used
        so that the brief and the report agree on "now".
    """

    HEADING = "## Calibration feedback"

    def __init__(
        self,
        ledger_or_engine: Any,
        *,
        min_samples: int = 5,
        window_days: int = 30,
        overconfidence_threshold: float = 0.08,
        underconfidence_threshold: float = -0.08,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._min_samples = _positive_int(min_samples, "min_samples")
        self._window_days = _positive_int(window_days, "window_days")
        self._overconfidence_threshold = _threshold(
            overconfidence_threshold, "overconfidence_threshold"
        )
        self._underconfidence_threshold = _threshold(
            underconfidence_threshold, "underconfidence_threshold"
        )
        if self._underconfidence_threshold > self._overconfidence_threshold:
            raise ValueError(
                "underconfidence_threshold must be less than or equal to "
                "overconfidence_threshold"
            )
        self._clock: Callable[[], datetime] = clock if clock is not None else utc_now
        if hasattr(ledger_or_engine, "report") and hasattr(ledger_or_engine, "pairs"):
            self._engine = ledger_or_engine
        elif hasattr(ledger_or_engine, "list_predictions"):
            self._engine = CalibrationEngine(ledger_or_engine, clock=self._clock)
        else:
            raise TypeError(
                "CalibrationFeedbackInjector requires a ledger or a CalibrationEngine; "
                f"got {type(ledger_or_engine).__name__}"
            )
        if clock is None and hasattr(self._engine, "now"):
            # Align the lookback window with the engine's reference moment so the
            # brief and the report never disagree about "now".
            self._clock = self._engine.now

    @property
    def engine(self) -> Any:
        """The calibration engine backing this injector."""
        return self._engine

    def _now(self) -> datetime:
        """Reference moment from the injected clock, normalised to UTC."""
        value = self._clock()
        if not isinstance(value, datetime):
            raise ValueError("the feedback clock must return a datetime instance")
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def brief(
        self,
        agent_id: str | None = None,
        *,
        window_days: int | None = None,
        domain: str | None = None,
    ) -> str:
        """Return the deterministic calibration brief for one agent (or all agents).

        ``domain`` narrows the sample to a single forecast domain; when omitted
        the brief covers every domain, exactly as before. The wording and the
        case logic do not depend on the scope, only the numbers do.
        """
        days = (
            self._window_days
            if window_days is None
            else _positive_int(window_days, "window_days")
        )
        since = to_iso(self._now() - timedelta(days=days))
        report = self._engine.report(
            agent_id=agent_id,
            domain=domain,
            since=since,
            n_bins=10,
        )
        return self._render(report, agent_id=agent_id, days=days)

    def prompt_section(
        self,
        agent_id: str | None = None,
        *,
        domain: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Return the brief wrapped in a ``## Calibration feedback`` prompt section.

        ``domain`` is forwarded to :meth:`brief` so a domain-scoped draft request
        receives domain-scoped feedback; every other keyword is forwarded too.
        """
        body = self.brief(agent_id, domain=domain, **kwargs)
        return (
            f"{self.HEADING}\n\n"
            f"{body}\n\n"
            "Use this feedback to set confidence on the next draft. It is internal "
            "calibration context, not audience-facing evidence.\n"
        )

    # ------------------------------------------------------------------
    # rendering
    # ------------------------------------------------------------------
    def _render(self, report: CalibrationReport, *, agent_id: str | None, days: int) -> str:
        """Render one brief from a report."""
        scope = f"agent '{agent_id}'" if agent_id else "all agents"
        n = report.n
        if n == 0:
            return (
                f"No resolved predictions are on record for {scope} in the last {days} days. "
                "Register a forecast with an explicit horizon and verify it once the horizon "
                "passes; the calibration gap then appears in this brief."
            )
        if n < self._min_samples:
            noun = "prediction" if n == 1 else "predictions"
            verb = "is" if n == 1 else "are"
            return (
                f"Only {n} resolved {noun} {verb} on record for {scope} in the last {days} days, "
                f"below the {self._min_samples}-sample threshold. Treat this brief as noise: "
                "keep stating ranges, add horizons, and verify more forecasts before drawing "
                "a calibration conclusion."
            )

        bias = report.overconfidence_bias if report.overconfidence_bias is not None else 0.0
        points = int(round(abs(bias) * 100))
        brier = _format_metric(report.brier_score)
        ece = _format_metric(report.ece)

        if bias > self._overconfidence_threshold:
            return (
                f"Calibration for {scope}: an overconfidence gap of {points} percentage points "
                f"across {n} resolved predictions (Brier {brier}, ECE {ece}). Stated confidence "
                f"sits about {points} points above observed accuracy. Lower stated confidence on "
                "comparable forecasts by roughly that many points, or attach the time window and "
                "evidence that would justify the higher number."
            )
        if bias < self._underconfidence_threshold:
            return (
                f"Calibration for {scope}: an underconfidence gap of {points} percentage points "
                f"across {n} resolved predictions (Brier {brier}, ECE {ece}). Stated confidence "
                f"sits about {points} points below observed accuracy. Raise stated confidence "
                "modestly on comparable forecasts; the recorded outcomes support a tighter range."
            )
        return (
            f"Calibration is within the tolerance band for {scope}: the gap between stated "
            f"confidence and observed accuracy is {points} percentage points across {n} resolved "
            f"predictions (Brier {brier}, ECE {ece}). Keep the current confidence language and "
            "keep recording verifications."
        )
