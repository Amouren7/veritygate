"""FastAPI application for the VerityGate Calibration Observatory.

The module serves two things:

* a small JSON API over the append-only ledger, the overclaim gate and the
  calibration engine;
* the static single-page frontend in ``veritygate/web/static`` (hash router, no build
  step, no third-party assets).

Design notes that matter for the rest of the project:

* the ledger is opened lazily on the first request that needs it and is closed
  on application shutdown, so importing the module never creates a database;
* every list response is explicitly sorted, because the frontend renders rows
  in response order and the UI must be reproducible;
* validation errors are flattened to a single human readable string under
  ``{"detail": ...}`` so the frontend can print the message verbatim.
"""

from __future__ import annotations

import json
import re
import inspect
import threading
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from veritygate import __version__
from veritygate.calibration import CalibrationEngine, CalibrationFeedbackInjector
from veritygate.config import (
    DEFAULT_POLICY,
    PROJECT_ROOT,
    SUPPORTED_DOMAINS,
    resolve_db,
    results_dir,
    static_dir,
)
from veritygate.errors import VerityGateError
from veritygate.gate import GateEngine, list_builtin_policies, load_policy
from veritygate.ledger import Ledger
from veritygate.models import Outcome, iso_now

MAX_DRAFT_CHARS = 20000
MAX_STATEMENT_CHARS = 2000
DEFAULT_LIMIT = 50
MAX_LIMIT = 500
DEFAULT_N_BINS = 10
MIN_N_BINS = 2
MAX_N_BINS = 25

_AGENT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_HORIZON_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")

_STATUS_VALUES = tuple(item.value for item in Outcome)
_STATUS_FILTERS = ("all", "pending", *_STATUS_VALUES)


# --------------------------------------------------------------------------- #
# Request bodies
# --------------------------------------------------------------------------- #


class CheckRequest(BaseModel):
    """Body of ``POST /api/check``."""

    text: str = ""
    policy: str = DEFAULT_POLICY
    rewrite: bool = False
    agent_id: str | None = None


class PredictionRequest(BaseModel):
    """Body of ``POST /api/predictions``."""

    statement: str = ""
    confidence: float | None = None
    horizon: str = ""
    domain: str = "general"
    agent_id: str = "default"
    metric: str = ""
    target: str = ""
    evidence_refs: list[str] | None = None
    metadata: dict[str, Any] | None = None


class VerifyRequest(BaseModel):
    """Body of ``POST /api/predictions/{id}/verify``."""

    outcome: str = ""
    observed: str = ""
    note: str = ""


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #


def _bad_request(message: str) -> HTTPException:
    """Return a 400 error carrying a plain string detail."""
    return HTTPException(status_code=400, detail=message)


def _require_text(value: Any, field: str, limit: int) -> str:
    """Strip and validate a required free-text field."""
    text = str(value or "").strip()
    if not text:
        raise _bad_request(f"{field} must not be empty")
    if len(text) > limit:
        raise _bad_request(f"{field} must be at most {limit} characters")
    return text


def _optional_text(value: Any, field: str, limit: int) -> str:
    """Strip and validate an optional free-text field."""
    text = str(value or "").strip()
    if len(text) > limit:
        raise _bad_request(f"{field} must be at most {limit} characters")
    return text


def _validate_confidence(value: Any) -> float:
    """Validate a probability in the closed interval [0, 1]."""
    if value is None:
        raise _bad_request("confidence is required")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise _bad_request("confidence must be a number between 0 and 1") from None
    if not 0.0 <= number <= 1.0:
        raise _bad_request("confidence must be between 0 and 1")
    return number


def _validate_horizon(value: Any) -> str:
    """Validate the optional resolution horizon, which must be an ISO date."""
    text = str(value or "").strip()
    if not text:
        return ""
    if not _HORIZON_PATTERN.match(text):
        raise _bad_request("horizon must be an ISO date (YYYY-MM-DD) or empty")
    try:
        date.fromisoformat(text)
    except ValueError:
        raise _bad_request(f"horizon {text!r} is not a valid calendar date") from None
    return text


def _validate_domain(value: Any) -> str:
    """Validate a prediction domain against the supported set."""
    text = str(value or "general").strip() or "general"
    if text not in SUPPORTED_DOMAINS:
        allowed = ", ".join(SUPPORTED_DOMAINS)
        raise _bad_request(f"unknown domain {text!r}; expected one of {allowed}")
    return text


def _validate_agent(value: Any) -> str:
    """Validate an agent identifier used as a grouping key."""
    text = str(value or "default").strip() or "default"
    if not _AGENT_PATTERN.match(text):
        raise _bad_request(
            "agent_id must be 1-64 characters of letters, digits, dot, dash or underscore"
        )
    return text


def _validate_optional_token(value: Any, field: str) -> str | None:
    """Validate an optional identifier query parameter."""
    text = str(value or "").strip()
    if not text or text == "all":
        return None
    if not _TOKEN_PATTERN.match(text):
        raise _bad_request(f"{field} contains unsupported characters")
    return text


def _validate_status(value: Any) -> str | None:
    """Normalise the ``status`` filter; ``all`` and empty mean no filter."""
    text = str(value or "").strip().lower()
    if not text or text == "all":
        return None
    if text not in _STATUS_FILTERS:
        allowed = ", ".join(_STATUS_FILTERS)
        raise _bad_request(f"unknown status {text!r}; expected one of {allowed}")
    return text


def _validate_outcome(value: Any) -> str:
    """Validate and normalise a resolution outcome."""
    text = str(value or "").strip().lower()
    if not text:
        raise _bad_request("outcome is required")
    try:
        return Outcome(text).value
    except ValueError:
        allowed = ", ".join(_STATUS_VALUES)
        raise _bad_request(f"unknown outcome {text!r}; expected one of {allowed}") from None


def _validate_n_bins(value: Any) -> int:
    """Clamp-check the number of reliability bins."""
    try:
        bins = int(value)
    except (TypeError, ValueError):
        raise _bad_request("n_bins must be an integer") from None
    if not MIN_N_BINS <= bins <= MAX_N_BINS:
        raise _bad_request(f"n_bins must be between {MIN_N_BINS} and {MAX_N_BINS}")
    return bins


# --------------------------------------------------------------------------- #
# Application state
# --------------------------------------------------------------------------- #


class _AppState:
    """Lazily constructed, thread-safe access to the ledger and engines."""

    def __init__(self, db_path: str | Path | None, results_path: str | Path | None) -> None:
        self._db_path = None if db_path is None else str(db_path)
        self._results_path = (
            Path(results_path) if results_path is not None else results_dir() / "latest.json"
        )
        self._lock = threading.RLock()
        self._ledger: Ledger | None = None
        self._engines: dict[str, GateEngine] = {}
        self._calibration: CalibrationEngine | None = None
        self._injector: CalibrationFeedbackInjector | None = None
        self._brief_takes_domain: bool | None = None
        self._engine_has_snapshot: bool | None = None

    @property
    def results_path(self) -> Path:
        """Path of the benchmark result document read by the API."""
        return self._results_path

    def ledger(self) -> Ledger:
        """Return the ledger, opening it on first use."""
        with self._lock:
            if self._ledger is None:
                if self._db_path == ":memory:":
                    self._ledger = Ledger(":memory:")
                else:
                    self._ledger = Ledger(resolve_db(self._db_path))
            return self._ledger

    def gate(self, policy_id: str) -> GateEngine:
        """Return a cached gate engine for one policy id."""
        with self._lock:
            engine = self._engines.get(policy_id)
            if engine is None:
                engine = GateEngine(load_policy(policy_id))
                self._engines[policy_id] = engine
            return engine

    def calibration(self) -> CalibrationEngine:
        """Return the calibration engine bound to the current ledger."""
        with self._lock:
            if self._calibration is None:
                self._calibration = CalibrationEngine(self.ledger())
            return self._calibration

    def injector(self) -> CalibrationFeedbackInjector:
        """Return the feedback injector bound to the calibration engine."""
        with self._lock:
            if self._injector is None:
                self._injector = CalibrationFeedbackInjector(self.calibration())
            return self._injector

    def brief_takes_domain(self) -> bool:
        """Report whether the injector accepts a ``domain`` keyword.

        The web layer is built before the calibration package is guaranteed to
        expose domain scoping, so the capability is detected once instead of
        assuming it. The check is cheap and cached for the app lifetime.
        """
        with self._lock:
            if self._brief_takes_domain is None:
                try:
                    parameters = inspect.signature(self.injector().brief).parameters
                except (TypeError, ValueError):  # pragma: no cover - defensive
                    parameters = {}
                self._brief_takes_domain = "domain" in parameters
            return self._brief_takes_domain

    def engine_has_snapshot(self) -> bool:
        """Report whether the calibration engine exposes ``snapshot``.

        A snapshot returns the report and the trend from a single ledger read,
        which halves the number of event scans behind ``/api/calibration``.
        Older engines fall back to two separate calls.
        """
        with self._lock:
            if self._engine_has_snapshot is None:
                self._engine_has_snapshot = callable(getattr(self.calibration(), "snapshot", None))
            return self._engine_has_snapshot

    def close(self) -> None:
        """Close the ledger and drop every derived object."""
        with self._lock:
            if self._ledger is not None:
                self._ledger.close()
            self._ledger = None
            self._engines.clear()
            self._calibration = None
            self._injector = None
            self._brief_takes_domain = None
            self._engine_has_snapshot = None


# --------------------------------------------------------------------------- #
# Response helpers
# --------------------------------------------------------------------------- #


def _display_path(path: Path) -> str:
    """Render a path relative to the project root when possible."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return path.as_posix()


def _record_sort_key(record: dict[str, Any]) -> tuple[str, str]:
    """Deterministic ordering key: newest first, then prediction id."""
    return (
        str(record.get("created_at") or ""),
        str(record.get("prediction_id") or ""),
    )


def _build_facets(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Count records by status, domain and agent for the filter controls."""
    status: dict[str, int] = {"all": len(records)}
    for value in _STATUS_VALUES:
        status[value] = 0
    domain: dict[str, int] = {}
    agent: dict[str, int] = {}
    for record in records:
        key = str(record.get("status") or "pending")
        status[key] = status.get(key, 0) + 1
        entry = str(record.get("domain") or "general")
        domain[entry] = domain.get(entry, 0) + 1
        owner = str(record.get("agent_id") or "default")
        agent[owner] = agent.get(owner, 0) + 1
    return {
        "total": len(records),
        "status": {key: status[key] for key in sorted(status)},
        "domain": {key: domain[key] for key in sorted(domain)},
        "agent_id": {key: agent[key] for key in sorted(agent)},
    }


def _agent_summaries(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarise the agents present in the ledger for the calibration selector."""
    buckets: dict[str, dict[str, int]] = {}
    for record in records:
        agent = str(record.get("agent_id") or "default")
        bucket = buckets.setdefault(
            agent, {"agent_id": agent, "total": 0, "resolved": 0, "pending": 0}
        )
        bucket["total"] += 1
        if str(record.get("status") or "pending") == "pending":
            bucket["pending"] += 1
        else:
            bucket["resolved"] += 1
    return [buckets[key] for key in sorted(buckets)]


def _load_benchmark_payload(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Read the benchmark result document, returning a reason when unusable."""
    if not path.is_file():
        return None, "No benchmark result file has been generated yet."
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        return None, f"Benchmark result file could not be read: {exc}"
    if not raw.strip():
        return None, "Benchmark result file is empty."
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"Benchmark result file is not valid JSON: {exc.msg}."
    if not isinstance(payload, dict):
        return None, "Benchmark result file must contain a JSON object."
    if not isinstance(payload.get("metrics"), dict):
        return None, "Benchmark result file has no metrics section."
    return payload, None


def _safe_brief(state: _AppState, agent_id: str) -> str | None:
    """Return a calibration brief, or ``None`` when it cannot be produced."""
    try:
        return state.injector().brief(agent_id)
    except (VerityGateError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# Application factory
# --------------------------------------------------------------------------- #


def create_app(
    db_path: str | Path | None = None,
    *,
    results_path: str | Path | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    Args:
        db_path: Ledger location. ``None`` uses ``config.default_db_path()``;
            ``":memory:"`` keeps an ephemeral in-memory ledger.
        results_path: Optional override for the benchmark result document, used
            by tests to exercise both the populated and the empty state.

    Returns:
        A configured :class:`fastapi.FastAPI` instance. The ledger is not
        opened until the first request and is closed by the lifespan handler.
    """

    state = _AppState(db_path, results_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            state.close()

    app = FastAPI(
        title="VerityGate Calibration Observatory",
        description=(
            "Overclaim gate, falsifiable prediction ledger and calibration "
            "reporting for AI agents."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.state.veritygate = state

    # ---------------------------------------------------------------- errors

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(_request, exc: RequestValidationError) -> JSONResponse:
        """Flatten pydantic errors into the single-string ``detail`` contract."""
        errors = exc.errors() or []
        first = errors[0] if errors else {}
        location = ".".join(
            str(part) for part in first.get("loc", ()) if str(part) not in {"body", "query"}
        )
        message = str(first.get("msg") or "invalid request")
        detail = f"{location}: {message}" if location else message
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.exception_handler(VerityGateError)
    async def _veritygate_error_handler(_request, exc: VerityGateError) -> JSONResponse:
        """Report deliberate library rejections as 400 responses."""
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    # ---------------------------------------------------------------- health

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        """Report service status, version, policy count and ledger totals."""
        ledger = state.ledger()
        counts = {str(key): int(value) for key, value in ledger.counts().items()}
        try:
            policy_count = len(list_builtin_policies())
        except VerityGateError:
            policy_count = 0
        return {
            "status": "ok" if policy_count else "degraded",
            "version": __version__,
            "generated_at": iso_now(),
            "policy_count": policy_count,
            "ledger": {"path": str(ledger.path), "counts": counts},
        }

    # -------------------------------------------------------------- policies

    @app.get("/api/policies")
    def policies() -> dict[str, Any]:
        """List the built-in policy packs, ordered by policy id."""
        items = [policy.to_dict() for policy in list_builtin_policies()]
        items.sort(key=lambda item: str(item.get("policy_id") or ""))
        return {"policies": items}

    # ----------------------------------------------------------------- check

    @app.post("/api/check")
    def check_draft(payload: CheckRequest) -> dict[str, Any]:
        """Run one draft through the gate and return the full result."""
        text = _require_text(payload.text, "text", MAX_DRAFT_CHARS)
        policy_id = str(payload.policy or DEFAULT_POLICY).strip() or DEFAULT_POLICY
        agent_id = _validate_agent(payload.agent_id) if payload.agent_id else None
        engine = state.gate(policy_id)
        brief = _safe_brief(state, agent_id) if agent_id else None
        result = engine.check(text, rewrite=bool(payload.rewrite), feedback_brief=brief)
        return result.to_dict()

    # ----------------------------------------------------------- predictions

    @app.get("/api/predictions")
    def list_predictions(
        status: str | None = None,
        domain: str | None = None,
        agent_id: str | None = None,
        limit: int = Query(default=DEFAULT_LIMIT, ge=1, le=MAX_LIMIT),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        """List ledger records with filters, pagination and facet counts."""
        ledger = state.ledger()
        status = _validate_status(status)
        domain = _validate_optional_token(domain, "domain")
        agent = _validate_optional_token(agent_id, "agent_id")
        every = ledger.list_predictions()
        facets = _build_facets(every)
        if status is None and domain is None and agent is None:
            filtered = list(every)
        else:
            filtered = ledger.list_predictions(status=status, domain=domain, agent_id=agent)
        filtered.sort(key=_record_sort_key, reverse=True)
        total = len(filtered)
        window = filtered[offset : offset + limit]
        return {"items": window, "total": total, "facets": facets, "limit": limit, "offset": offset}

    @app.post("/api/predictions", status_code=201)
    def create_prediction(payload: PredictionRequest) -> dict[str, Any]:
        """Register a falsifiable prediction in the ledger."""
        statement = _require_text(payload.statement, "statement", MAX_STATEMENT_CHARS)
        confidence = _validate_confidence(payload.confidence)
        horizon = _validate_horizon(payload.horizon)
        domain = _validate_domain(payload.domain)
        agent = _validate_agent(payload.agent_id)
        metric = _optional_text(payload.metric, "metric", 120)
        target = _optional_text(payload.target, "target", 200)
        evidence = [str(item)[:300] for item in (payload.evidence_refs or [])][:20]
        metadata = dict(payload.metadata or {})
        ledger = state.ledger()
        record = ledger.register_prediction(
            statement=statement,
            confidence=confidence,
            agent_id=agent,
            domain=domain,
            horizon=horizon,
            metric=metric,
            target=target,
            evidence_refs=evidence,
            metadata=metadata,
        )
        stored = ledger.get_prediction(record.prediction_id)
        return stored or record.to_dict()

    @app.post("/api/predictions/{prediction_id}/verify")
    def verify_prediction(prediction_id: str, payload: VerifyRequest) -> dict[str, Any]:
        """Append a verification event and return the updated record."""
        ledger = state.ledger()
        if ledger.get_prediction(prediction_id) is None:
            raise HTTPException(status_code=404, detail="prediction not found")
        outcome = _validate_outcome(payload.outcome)
        observed = _optional_text(payload.observed, "observed", 2000)
        note = _optional_text(payload.note, "note", 2000)
        ledger.verify_prediction(prediction_id, outcome, observed=observed, note=note)
        record = ledger.get_prediction(prediction_id)
        if record is None:  # pragma: no cover - defensive, ledger is append-only
            raise HTTPException(status_code=404, detail="prediction not found")
        return record

    # ---------------------------------------------------------- calibration

    @app.get("/api/calibration")
    def calibration(
        agent_id: str | None = None,
        domain: str | None = None,
        n_bins: int = Query(default=DEFAULT_N_BINS),
    ) -> dict[str, Any]:
        """Return the calibration report, trend, brief and agent roster."""
        bins = _validate_n_bins(n_bins)
        agent = _validate_optional_token(agent_id, "agent_id")
        domain_filter = _validate_optional_token(domain, "domain")
        ledger = state.ledger()
        engine = state.calibration()
        if state.engine_has_snapshot():
            snapshot = engine.snapshot(agent_id=agent, domain=domain_filter, n_bins=bins)
            report = snapshot["report"].to_dict()
            trend = list(snapshot["trend"])
        else:  # pragma: no cover - compatibility path for older engines
            report = engine.report(agent_id=agent, domain=domain_filter, n_bins=bins).to_dict()
            trend = engine.trend(agent_id=agent, domain=domain_filter)
        injector = state.injector()
        if domain_filter and state.brief_takes_domain():
            brief = injector.brief(agent, domain=domain_filter)
        else:
            brief = injector.brief(agent)
        return {
            "report": report,
            "trend": list(trend),
            "brief": brief,
            "agents": _agent_summaries(ledger.list_predictions()),
            "scope": {"agent_id": agent, "domain": domain_filter, "n_bins": bins},
        }

    # ------------------------------------------------------------ benchmark

    @app.get("/api/benchmark")
    def benchmark() -> dict[str, Any]:
        """Return the latest offline benchmark comparison, if one exists."""
        path = state.results_path
        payload, reason = _load_benchmark_payload(path)
        source = _display_path(path)
        if payload is None:
            return {
                "available": False,
                "source": source,
                "reason": reason
                or "No benchmark result file has been generated yet.",
                "hint": (
                    "Run `python benchmarks/eval_runner.py --mode offline` to produce "
                    "benchmarks/results/latest.json."
                ),
                "generated_at": None,
                "metrics": {},
                "baselines": {},
                "ablation": {},
                "deltas": {},
                "per_domain": {},
            }
        dataset = payload.get("dataset") if isinstance(payload.get("dataset"), dict) else {}
        return {
            "available": True,
            "source": source,
            "reason": None,
            "hint": None,
            "generated_at": payload.get("generated_at"),
            "mode": payload.get("mode"),
            "version": payload.get("version"),
            "dataset": dataset,
            "config": payload.get("config") or {},
            "metrics": payload.get("metrics") or {},
            "baselines": payload.get("baselines") or {},
            "ablation": payload.get("ablation") or {},
            "deltas": payload.get("deltas") or {},
            "per_domain": payload.get("per_domain") or {},
            "failures": payload.get("failures") or [],
            "runtime_ms": payload.get("runtime_ms"),
            "environment": payload.get("environment") or {},
        }

    # --------------------------------------------------------------- assets

    assets = static_dir()
    index_file = assets / "index.html"

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        """Serve the single-page frontend."""
        if not index_file.is_file():
            raise HTTPException(status_code=500, detail="frontend assets are missing")
        return FileResponse(index_file, media_type="text/html; charset=utf-8")

    @app.get("/index.html", include_in_schema=False)
    def index_alias() -> FileResponse:
        """Serve the frontend for explicit ``/index.html`` requests."""
        return index()

    app.mount(
        "/static",
        StaticFiles(directory=str(assets), check_dir=False),
        name="static",
    )
    return app


app = create_app()


__all__ = ["app", "create_app"]
