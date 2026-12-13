"""Append-only prediction ledger.

The package exposes the single :class:`~veritygate.ledger.store.Ledger` entry
point plus :class:`~veritygate.ledger.store.LedgerValidationError`, which is both
a ledger and a validation error so callers can distinguish bad input from a
corrupted chain.

Typical use::

    from veritygate.ledger import Ledger

    ledger = Ledger("ledger.db")
    prediction = ledger.register_prediction(
        statement="The migration ships by 2026-04-30.",
        confidence=0.7,
        horizon="2026-04-30",
    )
    ledger.verify_prediction(prediction.prediction_id, "confirmed")
    assert ledger.audit().ok
    ledger.close()
"""

from veritygate.ledger.store import Ledger, LedgerValidationError

__all__ = ["Ledger", "LedgerValidationError"]
