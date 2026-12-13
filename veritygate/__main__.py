"""Package entry point: ``python -m veritygate`` runs the CLI."""

from __future__ import annotations

import sys

from veritygate.cli import main

if __name__ == "__main__":
    sys.exit(main())
