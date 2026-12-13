"""Append-only prediction ledger.

The package exposes the single :class:`~veritygate.ledger.store.Ledger` entry
point plus :class:`~veritygate.ledger.store.LedgerValidationError`, which is both
a ledger error and a validation error so callers can distinguish bad input from
a corrupted chain. :func:`~veritygate.ledger.anchor.build_anchor` and
:func:`~veritygate.ledger.anchor.verify_anchor` implement the external anchor
files used for offline verification.

Typical use::

    from veritygate.ledger import Ledger, build_anchor, verify_anchor

    ledger = Ledger("ledger.db")
    prediction = ledger.register_prediction(
        statement="The migration ships by 2026-04-30.",
        confidence=0.7,
        horizon="2026-04-30",
    )
    ledger.verify_prediction(prediction.prediction_id, "confirmed")
    assert ledger.audit().ok

    anchor = build_anchor(ledger, "anchors/2026-04-30")
    report = verify_anchor("anchors/2026-04-30/anchor.json",
                           "anchors/2026-04-30/ledger.jsonl")
    assert report["ok"]
    ledger.close()
"""

from veritygate.ledger.anchor import build_anchor, verify_anchor
from veritygate.ledger.store import Ledger, LedgerValidationError

__all__ = [
    "Ledger",
    "LedgerValidationError",
    "build_anchor",
    "verify_anchor",
]
