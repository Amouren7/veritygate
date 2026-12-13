"""Path and environment resolution.

VerityGate never writes to a user's home directory by default: the ledger
lives under the current working directory (or ``VERITYGATE_DB``), and the
web assets are resolved from an explicit search path.
"""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

DEFAULT_POLICY = "advisory_decision"
SUPPORTED_DOMAINS = (
    "software_estimation",
    "architecture_risk",
    "product_growth",
    "advisory_decision",
    "research_analysis",
    "general",
)


def policies_dir() -> Path:
    """Directory that ships the built-in YAML policy packs."""
    return PACKAGE_ROOT / "policies"


def static_dir() -> Path:
    """Locate the web frontend assets.

    Resolution order: ``VERITYGATE_STATIC``, the repository layout, then the
    current working directory. The explicit environment variable keeps a
    pip-installed server deployable.
    """
    override = os.environ.get("VERITYGATE_STATIC")
    if override:
        return Path(override).expanduser().resolve()
    candidates = (
        PACKAGE_ROOT / "web" / "static",
        PROJECT_ROOT / "web" / "static",
        Path.cwd() / "web" / "static",
    )
    for candidate in candidates:
        if (candidate / "index.html").is_file():
            return candidate.resolve()
    return candidates[0]


def default_db_path() -> Path:
    """Default ledger location, overridable with ``VERITYGATE_DB``."""
    override = os.environ.get("VERITYGATE_DB")
    if override:
        return Path(override).expanduser()
    return Path.cwd() / ".veritygate" / "ledger.db"


def resolve_db(path: str | Path | None = None) -> Path:
    """Resolve a ledger path and create its parent directory."""
    target = Path(path).expanduser() if path else default_db_path()
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def results_dir() -> Path:
    """Directory holding benchmark result artefacts."""
    return PROJECT_ROOT / "benchmarks" / "results"
