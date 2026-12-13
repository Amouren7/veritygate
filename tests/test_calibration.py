"""Tests for calibration statistics and the ledger-backed calibration engine.

The statistics are pinned to hand-computed values for the reference pair set
``[(0.9, 1), (0.8, 0), (0.7, 1), (0.6, 0)]``: Brier 0.275, ECE 0.45,
overconfidence bias 0.25 and log loss about 0.74694.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import pytest

from veritygate.calibration import (
    CalibrationEngine,
    brier_score,
    calibration_report,
    expected_calibration_error,
    log_loss,
    overconfidence_bias,
    reliability_bins,
)
from veritygate.ledger import Ledger

PINNED = [(0.9, 1.0), (0.8, 0.0), (0.7, 1.0), (0.6, 0.0)]
FIXED_NOW = datetime(2026, 3, 1, 12, 0, 0, tzinfo=timezone.utc)


# ----------------------------------------------------------------------
# hand-computed statistics
# ----------------------------------------------------------------------
def test_brier_score_matches_hand_computation() -> None:
    manual = sum((probability - outcome) ** 2 for probability, outcome in PINNED) / len(PINNED)
    assert brier_score(PINNED) == pytest.approx(manual, abs=1e-12)
    assert brier_score(PINNED) == 0.275


def test_log_loss_matches_hand_computation() -> None:
    manual = sum(
        -(outcome * math.log(probability) + (1 - outcome) * math.log(1 - probability))
        for probability, outcome in PINNED
    ) / len(PINNED)
    assert log_loss(PINNED) == pytest.approx(manual, abs=1e-9)
    assert log_loss(PINNED) == pytest.approx(0.746941, abs=1e-6)


def test_ece_matches_hand_computation() -> None:
    bins = reliability_bins(PINNED, n_bins=10)
    manual = sum(
        bin.count / len(PINNED) * abs(bin.accuracy - bin.mean_confidence)
        for bin in bins
        if bin.count
    )
    assert manual == pytest.approx(0.45, abs=1e-12)
    assert expected_calibration_error(PINNED) == pytest.approx(manual, abs=1e-12)
    assert expected_calibration_error(PINNED) == 0.45


def test_overconfidence_bias_matches_hand_computation() -> None:
    manual = sum(probability for probability, _ in PINNED) / len(PINNED) - sum(
        outcome for _, outcome in PINNED
    ) / len(PINNED)
    assert manual == pytest.approx(0.25, abs=1e-12)
    assert overconfidence_bias(PINNED) == pytest.approx(manual, abs=1e-12)
    assert overconfidence_bias(PINNED) == 0.25


def test_calibration_report_pins_every_statistic() -> None:
    report = calibration_report(PINNED)
    assert report.n == 4
    assert report.brier_score == 0.275
    assert report.log_loss == pytest.approx(0.746941, abs=1e-6)
    assert report.ece == 0.45
    assert report.overconfidence_bias == 0.25
    assert report.mean_confidence == 0.75
    assert report.accuracy == 0.5
    assert report.n_bins == 10
    assert len(report.bins) == 10
    assert report.has_data is True


def test_report_meta_and_bin_count_are_forwarded() -> None:
    report = calibration_report(PINNED, n_bins=4, meta={"agent_id": "alpha"})
    assert report.n == 4
    assert report.n_bins == 4
    assert len(report.bins) == 4
    assert report.meta == {"agent_id": "alpha"}
    assert report.brier_score == 0.275
    # Bins of width 0.25: 0.6/0.7 -> bin 2 (conf 0.65, accuracy 0.5) and
    # 0.8/0.9 -> bin 3 (conf 0.85, accuracy 0.5), so ECE = 0.5*0.15 + 0.5*0.35.
    assert report.ece == 0.25


# ----------------------------------------------------------------------
# bin placement
# ----------------------------------------------------------------------
def test_confidence_of_one_lands_in_the_last_bin() -> None:
    bins = reliability_bins([(1.0, 1.0)], n_bins=10)
    assert len(bins) == 10
    assert bins[9].count == 1
    assert bins[9].lower == 0.9
    assert bins[9].upper == 1.0
    assert bins[9].mean_confidence == 1.0
    assert bins[9].accuracy == 1.0
    assert bins[9].gap == 0.0
    assert all(bin.count == 0 for bin in bins[:9])


def test_confidence_of_zero_lands_in_the_first_bin() -> None:
    bins = reliability_bins([(0.0, 0.0)], n_bins=10)
    assert bins[0].count == 1
    assert bins[0].lower == 0.0
    assert bins[0].upper == 0.1
    assert bins[0].mean_confidence == 0.0
    assert bins[0].accuracy == 0.0
    assert bins[0].gap == 0.0


def test_boundary_value_belongs_to_the_upper_bin() -> None:
    bins = reliability_bins([(0.5, 1.0)], n_bins=4)
    assert [bin.count for bin in bins] == [0, 0, 1, 0]
    assert bins[2].lower == 0.5
    assert bins[2].upper == 0.75
    assert bins[2].mean_confidence == 0.5
    assert bins[2].accuracy == 1.0
    assert bins[2].gap == -0.5


def test_empty_bins_keep_none_statistics() -> None:
    bins = reliability_bins([(0.75, 0.0)], n_bins=4)
    assert bins[3].count == 1
    empty = [bin for bin in bins if bin.count == 0]
    assert len(empty) == 3
    for bin in empty:
        assert bin.mean_confidence is None
        assert bin.accuracy is None
        assert bin.gap is None
    as_dict = bins[0].to_dict()
    assert as_dict["count"] == 0
    assert as_dict["mean_confidence"] is None
    assert as_dict["accuracy"] is None
    assert as_dict["gap"] is None


def test_reliability_bin_rounding_of_bounds() -> None:
    bins = reliability_bins([], n_bins=3)
    assert [(bin.lower, bin.upper) for bin in bins] == [
        (0.0, 1 / 3),
        (1 / 3, 2 / 3),
        (2 / 3, 1.0),
    ]
    assert [bin.to_dict()["upper"] for bin in bins] == [0.3333, 0.6667, 1.0]


# ----------------------------------------------------------------------
# empty input and validation
# ----------------------------------------------------------------------
def test_empty_input_raises_for_scores() -> None:
    for function in (
        brier_score,
        log_loss,
        expected_calibration_error,
        overconfidence_bias,
    ):
        with pytest.raises(ValueError):
            function([])


def test_empty_input_report_is_an_explicit_empty_state() -> None:
    bins = reliability_bins([], n_bins=5)
    assert len(bins) == 5
    assert all(bin.count == 0 for bin in bins)
    assert all(bin.mean_confidence is None for bin in bins)
    assert all(bin.accuracy is None for bin in bins)
    assert all(bin.gap is None for bin in bins)
    assert len(reliability_bins([])) == 10

    report = calibration_report([])
    assert report.n == 0
    assert report.brier_score is None
    assert report.log_loss is None
    assert report.ece is None
    assert report.overconfidence_bias is None
    assert report.mean_confidence is None
    assert report.accuracy is None
    assert len(report.bins) == 10
    assert report.has_data is False


def test_ece_is_weighted_by_the_full_sample_count() -> None:
    pairs = [(0.15, 0.0), (0.55, 1.0), (0.55, 0.0), (0.85, 1.0)]
    bins = {bin.index: bin for bin in reliability_bins(pairs, n_bins=10) if bin.count}
    assert sorted(bins) == [1, 5, 8]
    assert bins[5].count == 2
    manual = sum(
        bin.count / len(pairs) * abs(bin.accuracy - bin.mean_confidence)
        for bin in bins.values()
    )
    assert manual == pytest.approx(0.1, abs=1e-12)
    assert expected_calibration_error(pairs) == pytest.approx(manual, abs=1e-9)
    assert expected_calibration_error(pairs) == 0.1
    # An unweighted mean over non-empty bins would be 0.1166..., not 0.1.
    unweighted = sum(
        abs(bin.accuracy - bin.mean_confidence) for bin in bins.values()
    ) / len(bins)
    assert unweighted != pytest.approx(0.1)


def test_partial_credit_is_half() -> None:
    pairs = [(0.8, 0.5), (0.8, 0.5)]
    assert brier_score(pairs) == pytest.approx(0.09)
    assert overconfidence_bias(pairs) == pytest.approx(0.3)
    assert calibration_report(pairs).accuracy == 0.5


def test_log_loss_clips_probabilities() -> None:
    expected = -math.log(1.0 - 1e-6)
    assert log_loss([(1.0, 1.0)]) == pytest.approx(expected, abs=1e-12)
    assert log_loss([(0.0, 0.0)]) == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError):
        log_loss([(0.5, 1.0)], eps=0.0)
    with pytest.raises(ValueError):
        log_loss([(0.5, 1.0)], eps=0.5)


@pytest.mark.parametrize(
    "pairs",
    [
        [(1.5, 1.0)],
        [(-0.1, 0.0)],
        [(0.5, 1.5)],
        [(0.5, -0.2)],
        [(float("nan"), 1.0)],
        [(0.5,)],
        [("abc", 1.0)],
        [None],
        None,
    ],
)
def test_invalid_pairs_are_rejected(pairs) -> None:
    for function in (
        brier_score,
        log_loss,
        expected_calibration_error,
        overconfidence_bias,
        reliability_bins,
        calibration_report,
    ):
        with pytest.raises(ValueError):
            function(pairs)


@pytest.mark.parametrize("n_bins", [0, -1, 1.5, "10", True])
def test_invalid_bin_counts_are_rejected(n_bins) -> None:
    with pytest.raises(ValueError):
        reliability_bins([(0.5, 1.0)], n_bins=n_bins)
    with pytest.raises(ValueError):
        expected_calibration_error([(0.5, 1.0)], n_bins=n_bins)
    with pytest.raises(ValueError):
        calibration_report([(0.5, 1.0)], n_bins=n_bins)


def test_invalid_meta_is_rejected() -> None:
    with pytest.raises(ValueError):
        calibration_report(PINNED, meta=["not", "a", "mapping"])


# ----------------------------------------------------------------------
# ledger-backed engine
# ----------------------------------------------------------------------
def _ledger(tmp_path: Path, name: str = "calibration.db") -> Ledger:
    return Ledger(tmp_path / name, clock=lambda: FIXED_NOW)


def _add(
    store: Ledger,
    statement: str,
    confidence: float,
    outcome: str | None = None,
    *,
    agent_id: str = "default",
    domain: str = "general",
    created_at: str = "2026-01-10T00:00:00Z",
    verified_at: str = "2026-02-10T00:00:00Z",
    horizon: str = "2026-02-01",
):
    prediction = store.register_prediction(
        statement=statement,
        confidence=confidence,
        agent_id=agent_id,
        domain=domain,
        created_at=created_at,
        horizon=horizon,
    )
    if outcome is not None:
        store.verify_prediction(
            prediction.prediction_id, outcome, verified_at=verified_at
        )
    return prediction


def test_engine_excludes_pending_and_void(tmp_path: Path) -> None:
    store = _ledger(tmp_path)
    try:
        _add(store, "Confirmed forecast.", 0.9, "confirmed", verified_at="2026-02-10T00:00:00Z")
        _add(store, "Failed forecast.", 0.8, "failed", verified_at="2026-02-11T00:00:00Z")
        _add(store, "Partial forecast.", 0.7, "partial", verified_at="2026-02-12T00:00:00Z")
        _add(store, "Void forecast.", 0.6, "void", verified_at="2026-02-13T00:00:00Z")
        _add(store, "Pending forecast.", 0.5, None)

        engine = CalibrationEngine(store, clock=lambda: FIXED_NOW)
        assert engine.pairs() == [(0.9, 1.0), (0.8, 0.0), (0.7, 0.5)]

        report = engine.report()
        assert report.n == 3
        assert report.mean_confidence == pytest.approx((0.9 + 0.8 + 0.7) / 3)
        assert report.accuracy == pytest.approx(0.5)

        counts_before = store.counts()
        engine.report()
        engine.trend()
        assert store.counts() == counts_before
    finally:
        store.close()


def test_engine_filters_by_agent_and_domain(tmp_path: Path) -> None:
    store = _ledger(tmp_path)
    try:
        _add(
            store,
            "Alpha research forecast.",
            0.9,
            "confirmed",
            agent_id="alpha",
            domain="research_analysis",
            verified_at="2026-02-10T00:00:00Z",
        )
        _add(
            store,
            "Beta software forecast.",
            0.4,
            "failed",
            agent_id="beta",
            domain="software_estimation",
            verified_at="2026-02-11T00:00:00Z",
        )
        engine = CalibrationEngine(store, clock=lambda: FIXED_NOW)
        assert engine.pairs(agent_id="alpha") == [(0.9, 1.0)]
        assert engine.pairs(agent_id="beta") == [(0.4, 0.0)]
        assert engine.pairs(domain="software_estimation") == [(0.4, 0.0)]
        assert engine.pairs(domain="research_analysis") == [(0.9, 1.0)]
        assert engine.report(agent_id="beta").n == 1
        empty = engine.report(agent_id="gamma")
        assert empty.n == 0
        assert empty.brier_score is None
        assert empty.meta["agent_id"] == "gamma"
    finally:
        store.close()


def test_engine_since_until_bounds_are_inclusive(tmp_path: Path) -> None:
    store = _ledger(tmp_path)
    try:
        _add(store, "First window forecast.", 0.9, "confirmed", verified_at="2026-02-10T00:00:00Z")
        _add(store, "Second window forecast.", 0.8, "failed", verified_at="2026-02-11T00:00:00Z")
        _add(store, "Third window forecast.", 0.7, "partial", verified_at="2026-02-12T00:00:00Z")
        engine = CalibrationEngine(store, clock=lambda: FIXED_NOW)
        selected = engine.pairs(since="2026-02-11T00:00:00Z", until="2026-02-12T00:00:00Z")
        assert selected == [(0.8, 0.0), (0.7, 0.5)]
        assert engine.pairs(since="2026-02-11T00:00:00Z") == [(0.8, 0.0), (0.7, 0.5)]
        assert engine.pairs(until="2026-02-10T00:00:00Z") == [(0.9, 1.0)]
        with pytest.raises(ValueError):
            engine.pairs(since="2026-03-01T00:00:00Z", until="2026-02-01T00:00:00Z")
        with pytest.raises(ValueError):
            engine.pairs(since="not-a-date")
    finally:
        store.close()


def test_engine_time_field_switch(tmp_path: Path) -> None:
    store = _ledger(tmp_path)
    try:
        _add(
            store,
            "Created in January.",
            0.9,
            "confirmed",
            created_at="2026-01-10T00:00:00Z",
            verified_at="2026-02-20T00:00:00Z",
        )
        engine = CalibrationEngine(store, clock=lambda: FIXED_NOW)
        assert engine.pairs(since="2026-02-01T00:00:00Z") == [(0.9, 1.0)]
        assert engine.pairs(since="2026-02-01T00:00:00Z", time_field="created_at") == []
        with pytest.raises(ValueError):
            engine.pairs(time_field="updated_at")
        with pytest.raises(ValueError):
            engine.report(time_field="updated_at")
    finally:
        store.close()


def test_engine_report_meta_and_computed_at(tmp_path: Path) -> None:
    store = _ledger(tmp_path)
    try:
        _add(store, "Scoped forecast.", 0.9, "confirmed", agent_id="alpha")
        engine = CalibrationEngine(store, clock=lambda: FIXED_NOW)
        report = engine.report(agent_id="alpha", since="2026-02-01T00:00:00Z")
        assert report.meta == {
            "agent_id": "alpha",
            "domain": None,
            "since": "2026-02-01T00:00:00Z",
            "until": None,
            "time_field": "verified_at",
        }
        assert report.computed_at == "2026-03-01T12:00:00Z"
    finally:
        store.close()


def test_engine_trend_windows_are_chronological_and_exact(tmp_path: Path) -> None:
    store = _ledger(tmp_path)
    try:
        _add(store, "First window forecast.", 0.9, "confirmed", verified_at="2026-02-10T00:00:00Z")
        _add(store, "Second window forecast.", 0.5, "failed", verified_at="2026-02-20T00:00:00Z")
        _add(store, "Third window forecast.", 0.7, "partial", verified_at="2026-02-25T00:00:00Z")
        engine = CalibrationEngine(store, clock=lambda: FIXED_NOW)
        trend = engine.trend(windows=3, window_days=7)
        assert len(trend) == 3
        assert [item["window_start"] for item in trend] == [
            "2026-02-08T12:00:00Z",
            "2026-02-15T12:00:00Z",
            "2026-02-22T12:00:00Z",
        ]
        assert [item["window_end"] for item in trend] == [
            "2026-02-15T12:00:00Z",
            "2026-02-22T12:00:00Z",
            "2026-03-01T12:00:00Z",
        ]
        assert [item["n"] for item in trend] == [1, 1, 1]
        assert set(trend[0]) == {
            "window_start",
            "window_end",
            "n",
            "brier_score",
            "ece",
            "mean_confidence",
            "accuracy",
        }
        assert trend[0]["brier_score"] == pytest.approx(0.01)
        assert trend[0]["ece"] == pytest.approx(0.1)
        assert trend[0]["mean_confidence"] == 0.9
        assert trend[0]["accuracy"] == 1.0
        assert trend[1]["brier_score"] == pytest.approx(0.25)
        assert trend[1]["ece"] == pytest.approx(0.5)
        assert trend[1]["mean_confidence"] == 0.5
        assert trend[1]["accuracy"] == 0.0
        assert trend[2]["brier_score"] == pytest.approx(0.04)
        assert trend[2]["ece"] == pytest.approx(0.2)
        assert trend[2]["mean_confidence"] == 0.7
        assert trend[2]["accuracy"] == 0.5
    finally:
        store.close()


def test_engine_trend_empty_windows_keep_none_metrics(tmp_path: Path) -> None:
    store = _ledger(tmp_path)
    try:
        _add(store, "Recent forecast.", 0.9, "confirmed", verified_at="2026-02-10T00:00:00Z")
        engine = CalibrationEngine(store, clock=lambda: FIXED_NOW)
        trend = engine.trend(windows=4, window_days=7)
        first = trend[0]
        assert first["n"] == 0
        assert first["brier_score"] is None
        assert first["ece"] is None
        assert first["mean_confidence"] is None
        assert first["accuracy"] is None
        assert first["window_start"] == "2026-02-01T12:00:00Z"
        assert first["window_end"] == "2026-02-08T12:00:00Z"
        assert sum(item["n"] for item in trend) == 1
    finally:
        store.close()


def test_engine_trend_boundary_belongs_to_the_later_window(tmp_path: Path) -> None:
    store = _ledger(tmp_path)
    try:
        _add(store, "Before boundary.", 0.9, "confirmed", verified_at="2026-02-10T00:00:00Z")
        _add(store, "On boundary.", 0.4, "failed", verified_at="2026-02-22T12:00:00Z")
        engine = CalibrationEngine(store, clock=lambda: FIXED_NOW)
        trend = engine.trend(windows=3, window_days=7)
        assert [item["n"] for item in trend] == [1, 0, 1]
    finally:
        store.close()


def test_engine_trend_accepts_datetime_and_string_now(tmp_path: Path) -> None:
    store = _ledger(tmp_path)
    try:
        _add(store, "Forecast.", 0.9, "confirmed", verified_at="2026-02-10T00:00:00Z")
        engine = CalibrationEngine(store, clock=lambda: FIXED_NOW)
        from_string = engine.trend(windows=2, window_days=7, now="2026-03-01T12:00:00Z")
        from_datetime = engine.trend(windows=2, window_days=7, now=FIXED_NOW)
        assert from_string == from_datetime
    finally:
        store.close()


def test_engine_snapshot_matches_report_and_trend(tmp_path: Path) -> None:
    store = _ledger(tmp_path, "snapshot.db")
    try:
        _add(
            store,
            "First window forecast.",
            0.9,
            "confirmed",
            agent_id="alpha",
            domain="software_estimation",
            verified_at="2026-02-10T00:00:00Z",
        )
        _add(
            store,
            "Second window forecast.",
            0.5,
            "failed",
            agent_id="alpha",
            domain="software_estimation",
            verified_at="2026-02-20T00:00:00Z",
        )
        _add(
            store,
            "Third window forecast.",
            0.7,
            "partial",
            agent_id="alpha",
            domain="product_growth",
            verified_at="2026-02-25T00:00:00Z",
        )
        _add(
            store,
            "Other agent forecast.",
            0.8,
            "confirmed",
            agent_id="beta",
            domain="software_estimation",
            verified_at="2026-02-26T00:00:00Z",
        )
        engine = CalibrationEngine(store, clock=lambda: FIXED_NOW)

        snapshot = engine.snapshot(agent_id="alpha")
        assert set(snapshot) == {"report", "trend"}
        assert snapshot["report"].to_dict() == engine.report(agent_id="alpha").to_dict()
        assert snapshot["trend"] == engine.trend(agent_id="alpha")

        filtered = engine.snapshot(
            agent_id="alpha",
            domain="software_estimation",
            since="2026-02-01T00:00:00Z",
            n_bins=4,
            windows=3,
            window_days=7,
            trend_n_bins=3,
        )
        assert filtered["report"].to_dict() == engine.report(
            agent_id="alpha",
            domain="software_estimation",
            since="2026-02-01T00:00:00Z",
            n_bins=4,
        ).to_dict()
        assert filtered["trend"] == engine.trend(
            agent_id="alpha",
            domain="software_estimation",
            windows=3,
            window_days=7,
            n_bins=3,
        )
    finally:
        store.close()


def test_engine_snapshot_reads_resolved_records_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _ledger(tmp_path, "snapshot-once.db")
    try:
        _add(store, "Confirmed forecast.", 0.9, "confirmed")
        engine = CalibrationEngine(store, clock=lambda: FIXED_NOW)
        calls: list[dict] = []
        original = engine._resolved_pairs

        def counting(**kwargs):
            calls.append(kwargs)
            return original(**kwargs)

        monkeypatch.setattr(engine, "_resolved_pairs", counting)
        snapshot = engine.snapshot(agent_id="default", windows=2, window_days=7)
        assert len(calls) == 1
        assert snapshot["report"].n == 1
        assert len(snapshot["trend"]) == 2
    finally:
        store.close()


def test_engine_snapshot_validates_arguments(tmp_path: Path) -> None:
    store = _ledger(tmp_path, "snapshot-invalid.db")
    try:
        engine = CalibrationEngine(store, clock=lambda: FIXED_NOW)
        with pytest.raises(ValueError):
            engine.snapshot(windows=0)
        with pytest.raises(ValueError):
            engine.snapshot(window_days=0)
        with pytest.raises(ValueError):
            engine.snapshot(n_bins=0)
        with pytest.raises(ValueError):
            engine.snapshot(trend_n_bins=0)
        with pytest.raises(ValueError):
            engine.snapshot(time_field="updated_at")
        with pytest.raises(ValueError):
            engine.snapshot(since="2026-03-01T00:00:00Z", until="2026-02-01T00:00:00Z")
        with pytest.raises(ValueError):
            engine.snapshot(since="not-a-date")
    finally:
        store.close()


def test_engine_rejects_invalid_configuration(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        CalibrationEngine(None)
    with pytest.raises(TypeError):
        CalibrationEngine(object())

    store = _ledger(tmp_path, "invalid.db")
    try:
        engine = CalibrationEngine(store, clock=lambda: FIXED_NOW)
        with pytest.raises(ValueError):
            engine.trend(windows=0)
        with pytest.raises(ValueError):
            engine.trend(window_days=0)
        with pytest.raises(ValueError):
            engine.trend(n_bins=0)
        with pytest.raises(ValueError):
            engine.trend(windows=1.5)
        bad_clock = CalibrationEngine(store, clock=lambda: "noon")
        with pytest.raises(ValueError):
            bad_clock.report()
    finally:
        store.close()


def test_engine_pairs_exclude_unresolved_even_with_old_horizon(tmp_path: Path) -> None:
    store = _ledger(tmp_path)
    try:
        _add(store, "Overdue but unresolved.", 0.8, None, horizon="2026-01-01")
        engine = CalibrationEngine(store, clock=lambda: FIXED_NOW)
        assert engine.pairs() == []
        assert engine.report().n == 0
        assert store.counts()["due"] == 1
    finally:
        store.close()
