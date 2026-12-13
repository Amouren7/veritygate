"""Calibration statistics, ledger reporting and prompt feedback.

The package has three layers:

* :mod:`veritygate.calibration.metrics` contains the pure statistics functions
  (Brier, log loss, reliability bins, ECE, overconfidence bias).
* :mod:`veritygate.calibration.engine` reads a ledger and produces reports and
  trend windows.
* :mod:`veritygate.calibration.feedback` renders the deterministic prompt brief.
"""

from veritygate.calibration.engine import CalibrationEngine
from veritygate.calibration.feedback import CalibrationFeedbackInjector
from veritygate.calibration.metrics import (
    brier_score,
    calibration_report,
    expected_calibration_error,
    log_loss,
    overconfidence_bias,
    reliability_bins,
)

__all__ = [
    "CalibrationEngine",
    "CalibrationFeedbackInjector",
    "brier_score",
    "calibration_report",
    "expected_calibration_error",
    "log_loss",
    "overconfidence_bias",
    "reliability_bins",
]
