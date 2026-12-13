"""VerityGate: a falsifiable prediction ledger and overclaim gate for agents.

The package root intentionally imports only the dependency-free data model,
so that importing ``veritygate`` never drags in FastAPI or a database driver.
"""

from veritygate.config import DEFAULT_POLICY
from veritygate.errors import (
    LedgerError,
    LedgerTamperError,
    LLMError,
    PolicyError,
    ValidationError,
    VerityGateError,
)
from veritygate.models import (
    AuditReport,
    CalibrationReport,
    Claim,
    ClaimType,
    GateResult,
    Outcome,
    OverclaimPattern,
    Prediction,
    ReliabilityBin,
    Severity,
    Verification,
    outcome_credit,
)

__version__ = "0.1.1"

__all__ = [
    "AuditReport",
    "CalibrationReport",
    "Claim",
    "ClaimType",
    "DEFAULT_POLICY",
    "GateResult",
    "LedgerError",
    "LedgerTamperError",
    "LLMError",
    "Outcome",
    "OverclaimPattern",
    "PolicyError",
    "Prediction",
    "ReliabilityBin",
    "Severity",
    "ValidationError",
    "Verification",
    "VerityGateError",
    "__version__",
    "outcome_credit",
]
