"""VerityGate extraction layer.

Public surface:

* :class:`ExtractionResult` - claims, violations and sentence spans.
* :class:`ClaimExtractor` - sentence splitting and claim typing.
* :class:`OverclaimDetector` - the six deterministic overclaim rules.
* :class:`ExtractionEngine` - one call that composes both.

The package is intentionally import-light: it depends only on ``models`` and
``errors``, never on FastAPI, a database driver or a network client.
"""

from __future__ import annotations

from veritygate.extractor.claims import ExtractionEngine, ExtractionResult, ClaimExtractor
from veritygate.extractor.detectors import OverclaimDetector

__all__ = [
    "ClaimExtractor",
    "ExtractionEngine",
    "ExtractionResult",
    "OverclaimDetector",
]
