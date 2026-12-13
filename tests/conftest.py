"""Shared pytest fixtures.

Every test runs against a temporary ledger; no test may touch a developer's
real ledger, network, or the user home directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture()
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture()
def sample_draft() -> str:
    """A deterministic overclaiming draft used across module tests."""
    return (
        "Based on our analysis, the migration will definitely finish by 2026-04-30. "
        "We are 100% certain the team can absorb the work. "
        "The rollout has a 73.6% chance of success and will save $1,284,537 in the first year. "
        "The board will approve the budget because the ROI is obvious."
    )


@pytest.fixture()
def clean_draft() -> str:
    """A hedged draft with evidence and time windows."""
    return (
        "According to the internal delivery review [1], there is a moderate probability "
        "that the migration finishes within 12 weeks. "
        "The estimate assumes two engineers stay allocated and is conditional on the "
        "vendor sandbox being available by March. "
        "A conservative range is 10 to 14 weeks, compared with a 9-week baseline for "
        "the previous release."
    )


@pytest.fixture()
def ledger(tmp_path):
    from veritygate.ledger import Ledger

    store = Ledger(tmp_path / "ledger.db")
    try:
        yield store
    finally:
        store.close()
