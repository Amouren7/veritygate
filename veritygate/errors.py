"""Exception hierarchy shared by every VerityGate package."""

from __future__ import annotations


class VerityGateError(Exception):
    """Base class for all errors raised deliberately by VerityGate."""


class PolicyError(VerityGateError):
    """A policy document is missing, malformed or internally inconsistent."""


class LedgerError(VerityGateError):
    """The ledger rejected an operation."""


class LedgerTamperError(LedgerError):
    """The ledger hash chain or append-only invariant was violated."""


class ValidationError(VerityGateError):
    """User supplied input failed validation."""


class LLMError(VerityGateError):
    """An optional language-model judgment backend failed."""
