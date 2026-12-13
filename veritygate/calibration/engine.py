"""Ledger-backed calibration reporting.

:class:`CalibrationEngine` turns the append-only event log into the statistics a
dashboard, the CLI and the MCP server display. It reads records through the
ledger's public API, keeps void and pending predictions out of the sample, and
never mutates the ledger.

Time semantics: by default pairs are placed on the resolution axis
(``latest_verification.verified_at``), because calibration describes how a
forecast resolved. Pass ``time_field="created_at"`` to window on registration
time instead. ``trend`` returns windows ending at ``now`` and ordered from
oldest to newest.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, time, timedelta, timezone
from typing import Any

from veritygate.calibration.metrics import calibration_report
from veritygate.models import CalibrationReport, parse_iso, to_iso, utc_now

__all__ = ["CalibrationEngine"]

_TIME_FIELDS = ("verified_at", "created_at")


def _as_moment(value: Any, field: str) -> datetime:
    """Normalise a date, datetime or ISO-8601 string to an aware UTC datetime."""
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, date):
        moment = datetime.combine(value, time.min, tzinfo=timezone.utc)
    else:
        text = str(value).strip()
        if not text:
            raise ValueError(f"{field} must not be empty when provided")
        try:
            moment = parse_iso(text)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{field} must be an ISO-8601 timestamp or a date, got {text!r}"
            ) from exc
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _validate_time_field(value: Any) -> str:
    """Validate the time axis used for filtering and windowing."""
    if not isinstance(value, str) or value not in _TIME_FIELDS:
        allowed = ", ".join(_TIME_FIELDS)
        raise ValueError(f"time_field must be one of {allowed}, got {value!r}")
    return value


def _positive_int(value: Any, field: str) -> int:
    """Validate a positive integer parameter."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be a positive integer")
    if value < 1:
        raise ValueError(f"{field} must be at least 1")
    return value


def _in_window(moment: datetime, start: datetime, end: datetime, include_end: bool) -> bool:
    """Half-open window test; the final window includes its right edge."""
    if moment < start:
        return False
    if include_end:
        return moment <= end
    return moment < end


class CalibrationEngine:
    """Compute calibration statistics from a :class:`veritygate.ledger.Ledger`.

    Parameters
    ----------
    ledger:
        Any object exposing the ledger read API (``list_predictions``); the
        SQLite ledger is the normal implementation.
    clock:
        Callable returning the reference ``datetime``; used for the default
        ``trend`` anchor and for ``computed_at``.
    """

    def __init__(self, ledger: Any, *, clock: Callable[[], datetime] | None = None) -> None:
        if ledger is None or not hasattr(ledger, "list_predictions"):
            raise TypeError(
                "CalibrationEngine requires a ledger exposing list_predictions(); "
                f"got {type(ledger).__name__}"
            )
        self._ledger = ledger
        self._clock: Callable[[], datetime] = clock if clock is not None else utc_now

    @property
    def ledger(self) -> Any:
        """The ledger this engine reads from."""
        return self._ledger

    def _now(self) -> datetime:
        """Reference moment from the injected clock, normalised to UTC."""
        value = self._clock()
        if not isinstance(value, datetime):
            raise ValueError("the calibration clock must return a datetime instance")
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def now(self) -> datetime:
        """Return the engine reference moment as an aware UTC datetime.

        Callers that need to align their own windows with the engine (for
        example the feedback injector) use this instead of duplicating the
        clock configuration.
        """
        return self._now()

    def _resolved_pairs(
        self,
        *,
        agent_id: str | None = None,
        domain: str | None = None,
        time_field: str = "verified_at",
    ) -> list[tuple[datetime, str, float, float]]:
        """Return ``(moment, prediction_id, confidence, credit)`` for resolved, non-void rows."""
        field = _validate_time_field(time_field)
        records = self._ledger.list_predictions(agent_id=agent_id, domain=domain)
        items: list[tuple[datetime, str, float, float]] = []
        for record in records:
            if record.get("status") == "pending":
                continue
            credit = record.get("outcome_credit")
            if credit is None:
                # Void predictions are excluded before the metrics layer.
                continue
            stamp = record.get("created_at") if field == "created_at" else None
            if stamp is None:
                latest = record.get("latest_verification") or {}
                stamp = latest.get("verified_at") or record.get("created_at")
            try:
                moment = parse_iso(str(stamp))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"prediction {record.get('prediction_id')!r} has an invalid "
                    f"{field} timestamp: {stamp!r}"
                ) from exc
            items.append(
                (
                    moment,
                    str(record.get("prediction_id", "")),
                    float(record["confidence"]),
                    float(credit),
                )
            )
        items.sort(key=lambda item: (item[0], item[1]))
        return items

    def pairs(
        self,
        *,
        agent_id: str | None = None,
        domain: str | None = None,
        since: str | datetime | None = None,
        until: str | datetime | None = None,
        time_field: str = "verified_at",
    ) -> list[tuple[float, float]]:
        """Return ``(confidence, credit)`` pairs for resolved, non-void predictions.

        ``since`` and ``until`` are inclusive ISO-8601 bounds on the selected
        time axis. Pending and void predictions are always excluded.
        """
        start, end = self._bounds(since, until)
        entries = self._resolved_pairs(
            agent_id=agent_id, domain=domain, time_field=time_field
        )
        return self._pairs_between(entries, start, end)

    def report(
        self,
        *,
        agent_id: str | None = None,
        domain: str | None = None,
        since: str | datetime | None = None,
        until: str | datetime | None = None,
        n_bins: int = 10,
        time_field: str = "verified_at",
    ) -> CalibrationReport:
        """Build a :class:`~veritygate.models.CalibrationReport` over the selection."""
        start, end = self._bounds(since, until)
        entries = self._resolved_pairs(
            agent_id=agent_id, domain=domain, time_field=time_field
        )
        return self._report_from_entries(
            entries,
            agent_id=agent_id,
            domain=domain,
            start=start,
            end=end,
            n_bins=n_bins,
            time_field=time_field,
            computed_at=to_iso(self._now()),
        )

    def trend(
        self,
        *,
        agent_id: str | None = None,
        domain: str | None = None,
        windows: int = 8,
        window_days: int = 7,
        n_bins: int = 5,
        now: str | datetime | None = None,
        time_field: str = "verified_at",
    ) -> list[dict[str, Any]]:
        """Return chronological windows ending at ``now``.

        Each window is ``{"window_start", "window_end", "n", "brier_score",
        "ece", "mean_confidence", "accuracy"}``. Empty windows keep ``n=0`` and
        ``None`` metrics. Windows are half-open ``[start, end)`` except the last
        one, which includes its right edge.
        """
        window_count = _positive_int(windows, "windows")
        days = _positive_int(window_days, "window_days")
        field = _validate_time_field(time_field)
        reference = _as_moment(now, "now") if now is not None else self._now()
        entries = self._resolved_pairs(agent_id=agent_id, domain=domain, time_field=field)
        return self._trend_from_entries(
            entries,
            reference=reference,
            windows=window_count,
            window_days=days,
            n_bins=n_bins,
        )

    def snapshot(
        self,
        *,
        agent_id: str | None = None,
        domain: str | None = None,
        since: str | datetime | None = None,
        until: str | datetime | None = None,
        n_bins: int = 10,
        windows: int = 8,
        window_days: int = 7,
        trend_n_bins: int = 5,
        now: str | datetime | None = None,
        time_field: str = "verified_at",
    ) -> dict[str, Any]:
        """Return the report and the trend from one pass over resolved records.

        The result is ``{"report": CalibrationReport, "trend": list[dict]}`` for
        exactly the filters of :meth:`report` and :meth:`trend`, so a dashboard
        or CLI can answer one page request with a single ledger read instead of
        four full event scans. ``n_bins`` controls the report's reliability
        bins, ``trend_n_bins`` the ECE inside each trend window, and ``now``
        anchors the trend (it defaults to the injected clock). The report's
        ``computed_at`` always reflects the clock, matching a separate
        :meth:`report` call.
        """
        start, end = self._bounds(since, until)
        window_count = _positive_int(windows, "windows")
        days = _positive_int(window_days, "window_days")
        field = _validate_time_field(time_field)
        current = self._now()
        reference = _as_moment(now, "now") if now is not None else current
        entries = self._resolved_pairs(agent_id=agent_id, domain=domain, time_field=field)
        report = self._report_from_entries(
            entries,
            agent_id=agent_id,
            domain=domain,
            start=start,
            end=end,
            n_bins=n_bins,
            time_field=field,
            computed_at=to_iso(current),
        )
        trend = self._trend_from_entries(
            entries,
            reference=reference,
            windows=window_count,
            window_days=days,
            n_bins=trend_n_bins,
        )
        return {"report": report, "trend": trend}

    # ------------------------------------------------------------------
    # shared computation over one resolved-record read
    # ------------------------------------------------------------------
    def _bounds(
        self,
        since: str | datetime | None,
        until: str | datetime | None,
    ) -> tuple[datetime | None, datetime | None]:
        """Parse and validate the inclusive reporting window."""
        start = _as_moment(since, "since") if since is not None else None
        end = _as_moment(until, "until") if until is not None else None
        if start is not None and end is not None and start > end:
            raise ValueError("since must not be after until")
        return start, end

    @staticmethod
    def _pairs_between(
        entries: list[tuple[datetime, str, float, float]],
        start: datetime | None,
        end: datetime | None,
    ) -> list[tuple[float, float]]:
        """Select ``(confidence, credit)`` pairs inside the inclusive window."""
        return [
            (confidence, credit)
            for moment, _prediction_id, confidence, credit in entries
            if (start is None or moment >= start) and (end is None or moment <= end)
        ]

    def _report_from_entries(
        self,
        entries: list[tuple[datetime, str, float, float]],
        *,
        agent_id: str | None,
        domain: str | None,
        start: datetime | None,
        end: datetime | None,
        n_bins: int,
        time_field: str,
        computed_at: str,
    ) -> CalibrationReport:
        """Build a calibration report from already loaded resolved records."""
        pairs = self._pairs_between(entries, start, end)
        meta = {
            "agent_id": agent_id,
            "domain": domain,
            "since": to_iso(start) if start is not None else None,
            "until": to_iso(end) if end is not None else None,
            "time_field": time_field,
        }
        report = calibration_report(pairs, n_bins=n_bins, meta=meta)
        report.computed_at = computed_at
        return report

    @staticmethod
    def _trend_from_entries(
        entries: list[tuple[datetime, str, float, float]],
        *,
        reference: datetime,
        windows: int,
        window_days: int,
        n_bins: int,
    ) -> list[dict[str, Any]]:
        """Build chronological trend windows from already loaded records."""
        step = timedelta(days=window_days)
        results: list[dict[str, Any]] = []
        for index in range(windows):
            end = reference - step * (windows - 1 - index)
            start = end - step
            include_end = index == windows - 1
            pairs = [
                (confidence, credit)
                for moment, _prediction_id, confidence, credit in entries
                if _in_window(moment, start, end, include_end)
            ]
            report = calibration_report(pairs, n_bins=n_bins)
            results.append(
                {
                    "window_start": to_iso(start),
                    "window_end": to_iso(end),
                    "n": report.n,
                    "brier_score": report.brier_score,
                    "ece": report.ece,
                    "mean_confidence": report.mean_confidence,
                    "accuracy": report.accuracy,
                }
            )
        return results
