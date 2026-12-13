"""Web layer for VerityGate.

The package exports the application factory. The FastAPI instance itself lives
in :mod:`veritygate.web.app` so that ``uvicorn veritygate.web.app:app`` resolves
the module rather than a package attribute of the same name.
"""

from veritygate.web.app import create_app

__all__ = ["create_app"]
