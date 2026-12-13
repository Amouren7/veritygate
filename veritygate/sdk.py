"""Public Python SDK for VerityGate.

The SDK is the documented entry point for applications: one facade
(:class:`VerityGate`) that checks drafts, records falsifiable predictions,
resolves them, and reports calibration, plus three integration helpers:

* :class:`GuardedText` -- a ``str`` subclass that keeps the gate result, so
  existing string consumers keep working while callers can still inspect what
  the gate found.
* :func:`guard_text` and :func:`verity_guarded` -- one-shot and decorator
  forms of the same rewrite.
* :func:`wrap_openai_client` -- a duck-typed wrapper around any object that
  exposes ``chat.completions.create``. The ``openai`` package is never
  imported, so the wrapper stays optional and testable offline.

Nothing here reads an API key or performs network I/O. Calibration feedback is
best effort: if the ledger or the calibration layer cannot answer, guarded
text is still returned instead of failing the caller.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Mapping, MutableMapping
from datetime import timedelta
from typing import Any, Callable

from veritygate.calibration import CalibrationEngine, CalibrationFeedbackInjector
from veritygate.config import DEFAULT_POLICY, resolve_db
from veritygate.errors import ValidationError, VerityGateError
from veritygate.gate import GateEngine
from veritygate.ledger import Ledger
from veritygate.models import CalibrationReport, GateResult, to_iso, utc_now

__all__ = [
    "FEEDBACK_MARKER",
    "GuardedText",
    "OverclaimBlocked",
    "VerityGate",
    "guard_text",
    "verity_guarded",
    "wrap_openai_client",
]

#: Heading that marks an injected calibration block; treated as idempotent.
FEEDBACK_MARKER = CalibrationFeedbackInjector.HEADING
#: Resolved predictions required before request-time feedback is offered.
FEEDBACK_MIN_SAMPLES = 5
#: Default look-back window for request-time feedback, in days.
FEEDBACK_DAYS_DEFAULT = 30


def _require_text(text: str) -> str:
    """Validate draft text and return it unchanged."""
    if not isinstance(text, str):
        raise ValidationError("text must be a string")
    if not text.strip():
        raise ValidationError("text must not be empty")
    return text


def _resolve_db_target(db: Any) -> Any:
    """Resolve the ledger location, keeping the shared in-memory form intact."""
    if isinstance(db, str) and db.strip() == ":memory:":
        return ":memory:"
    return resolve_db(db)


class GuardedText(str):
    """A string that also carries the gate result that produced it.

    ``GuardedText`` behaves exactly like ``str`` (comparison, slicing,
    concatenation, formatting and hashing are inherited), so it can be passed
    to any existing string consumer. The ``gate_result`` attribute keeps the
    full :class:`~veritygate.models.GateResult` for callers that want to log
    violations or branch on severity.
    """

    gate_result: GateResult

    def __new__(cls, text: str, gate_result: GateResult) -> "GuardedText":
        if not isinstance(text, str):
            raise TypeError("GuardedText requires a string value")
        instance = super().__new__(cls, text)
        instance.gate_result = gate_result
        return instance

    @property
    def blocked(self) -> bool:
        """Whether the original draft was blocked by its policy."""
        return bool(self.gate_result.blocked)

    @property
    def policy_id(self) -> str:
        """Policy that produced this result."""
        return self.gate_result.policy_id

    @property
    def risk_score(self) -> float:
        """Risk score of the original draft."""
        return self.gate_result.risk_score

    def __repr__(self) -> str:
        return "GuardedText({0}, blocked={1})".format(str.__repr__(self), self.blocked)


class OverclaimBlocked(VerityGateError):
    """Raised when a guarded call is blocked and no safe rewrite exists.

    The exception carries the full gate result and the original draft so a
    caller can log the offending spans without re-checking the text.
    """

    def __init__(
        self,
        message: str,
        *,
        gate_result: GateResult | None = None,
        text: str | None = None,
    ) -> None:
        super().__init__(message)
        self.gate_result = gate_result
        self.text = text


def _guarded_text(result: GateResult, *, fallback: str | None = None) -> GuardedText:
    """Build the guarded value, preferring the gate's safe substitute."""
    substitute = result.rewritten_text
    if substitute is None or substitute == "":
        substitute = result.draft if result.draft is not None else fallback
    if substitute is None:
        substitute = fallback or ""
    return GuardedText(substitute, result)


class VerityGate:
    """Facade over the overclaim gate, the prediction ledger and calibration.

    A single instance wires ``GateEngine``, ``Ledger`` and ``CalibrationEngine``
    together. The ledger is created lazily, so a process that only checks
    drafts never opens a database file; passing ``ledger=`` shares an existing
    store (which then stays owned by the caller).

    Example::

        gate = VerityGate(":memory:", policy="advisory_decision")
        safe = gate.guard("The launch will definitely succeed.")
        gate.predict("Launch date is 2026-04-30.", confidence=0.8,
                     horizon="2026-04-30")
    """

    def __init__(
        self,
        db: Any = None,
        *,
        policy: Any = DEFAULT_POLICY,
        ledger: Ledger | None = None,
    ) -> None:
        self._engine = GateEngine(policy)
        self.policy = policy
        self._owns_ledger = ledger is None
        self._ledger = ledger
        self._db_path = None if ledger is not None else _resolve_db_target(db)
        self._calibration: CalibrationEngine | None = None

    def __enter__(self) -> "VerityGate":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return "VerityGate(policy={0!r}, db={1!r})".format(self.policy, self._db_path)

    @property
    def db_path(self) -> Any:
        """Ledger location used by this facade (``":memory:"`` when shared)."""
        if self._ledger is not None:
            return self._ledger.path
        return self._db_path

    @property
    def ledger(self) -> Ledger:
        """The prediction ledger, opened on first use."""
        if self._ledger is None:
            self._ledger = Ledger(self._db_path)
        return self._ledger

    def _invalidate_calibration(self) -> None:
        self._calibration = None

    def _calibration_engine(self) -> CalibrationEngine:
        if self._calibration is None:
            self._calibration = CalibrationEngine(self.ledger)
        return self._calibration

    def _feedback_brief(self, agent_id: str | None) -> str | None:
        """Calibration brief for guardrails, or ``None`` when there is no data."""
        try:
            report = self._calibration_engine().report(agent_id=agent_id)
        except Exception:  # noqa: BLE001 - feedback must never break guarding
            return None
        if not report.has_data:
            return None
        try:
            return self.brief(agent_id)
        except Exception:  # noqa: BLE001 - feedback must never break guarding
            return None

    def check(
        self,
        text: str,
        *,
        rewrite: bool = False,
        agent_id: str | None = None,
        inject_feedback: bool = False,
    ) -> GateResult:
        """Run ``text`` through the gate.

        ``rewrite`` asks for a safe substitute. ``inject_feedback`` prepends the
        calibration brief to the result when the ledger already holds resolved
        predictions for ``agent_id``.
        """
        _require_text(text)
        brief = self._feedback_brief(agent_id) if inject_feedback else None
        return self._engine.check(text, rewrite=rewrite, feedback_brief=brief)

    def guard(self, text: str, *, agent_id: str | None = None) -> GuardedText:
        """Rewrite ``text`` and return it as :class:`GuardedText`.

        The calibration brief is injected whenever the ledger has data. The
        caller receives the safe substitute when one exists, otherwise the
        original draft, and can inspect ``gate_result`` in both cases.
        """
        _require_text(text)
        result = self.check(text, rewrite=True, agent_id=agent_id, inject_feedback=True)
        return _guarded_text(result, fallback=text)

    def prompt_feedback(self, agent_id: str | None = None, *, days: int = 30) -> str | None:
        """Calibration prompt section for request-time injection.

        Returns ``None`` until the agent has at least the feedback injector's
        minimum number of resolved predictions in the window, so callers never
        inject "no data" or "not enough samples" boilerplate into a prompt.
        The section is the same block ``VerityGate.brief`` renders, wrapped
        with the ``## Calibration feedback`` heading and its usage note.
        """
        window = FEEDBACK_DAYS_DEFAULT if days is None else _validate_days(days, minimum=1)
        injector = CalibrationFeedbackInjector(
            self.ledger,
            min_samples=FEEDBACK_MIN_SAMPLES,
            window_days=window,
        )
        since = to_iso(utc_now() - timedelta(days=window))
        report = self._calibration_engine().report(agent_id=agent_id, since=since)
        if report.n < FEEDBACK_MIN_SAMPLES:
            return None
        return injector.prompt_section(agent_id, window_days=window)

    def predict(
        self,
        statement: str,
        *,
        confidence: float,
        horizon: str = "",
        domain: str = "general",
        agent_id: str = "default",
        metric: str = "",
        target: str = "",
        evidence_refs: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record a falsifiable prediction and return its ledger record."""
        prediction = self.ledger.register_prediction(
            statement=statement,
            confidence=confidence,
            agent_id=agent_id,
            domain=domain,
            horizon=horizon,
            metric=metric,
            target=target,
            evidence_refs=list(evidence_refs) if evidence_refs else None,
            metadata=dict(metadata) if metadata else None,
        )
        self._invalidate_calibration()
        record = self.ledger.get_prediction(prediction.prediction_id)
        return record if record is not None else prediction.to_dict()

    def verify(
        self,
        prediction_id: str,
        outcome: str,
        *,
        observed: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        """Resolve a prediction and return the updated record plus the event.

        The returned mapping is the ledger record (``status``, ``due``,
        ``latest_verification`` ...) extended with ``outcome``, ``verified_at``
        and the raw ``verification`` document, so both record-shaped and
        event-shaped consumers are satisfied.
        """
        verification = self.ledger.verify_prediction(
            prediction_id=prediction_id,
            outcome=outcome,
            observed=observed,
            note=note,
        )
        self._invalidate_calibration()
        record = self.ledger.get_prediction(verification.prediction_id)
        merged: dict[str, Any] = dict(record) if record is not None else {}
        merged["outcome"] = verification.outcome
        merged["verified_at"] = verification.verified_at
        merged["verification"] = verification.to_dict()
        return merged

    def predictions(
        self,
        *,
        status: str | None = None,
        domain: str | None = None,
        agent_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List stored predictions, newest first, with derived status fields."""
        return self.ledger.list_predictions(
            status=status,
            domain=domain,
            agent_id=agent_id,
        )

    def due(self, at: str | None = None) -> list[dict[str, Any]]:
        """List pending predictions whose horizon is on or before ``at``."""
        return self.ledger.list_due(at)

    def report(
        self,
        agent_id: str | None = None,
        *,
        domain: str | None = None,
        days: int | None = None,
    ) -> CalibrationReport:
        """Calibration statistics over resolved predictions."""
        since = None
        if days is not None:
            window = _validate_days(days)
            since = to_iso(utc_now() - timedelta(days=window))
        return self._calibration_engine().report(
            agent_id=agent_id,
            domain=domain,
            since=since,
        )

    def brief(self, agent_id: str | None = None, *, days: int | None = 30) -> str:
        """Human-readable calibration brief for prompt injection."""
        window = 30 if days is None else _validate_days(days, minimum=1)
        injector = CalibrationFeedbackInjector(self.ledger, window_days=window)
        return injector.brief(agent_id, window_days=window)

    def close(self) -> None:
        """Release the owned ledger. Safe to call more than once.

        A ledger supplied by the caller is left open: ownership stays with the
        code that created it.
        """
        ledger = self._ledger
        self._calibration = None
        if ledger is not None and self._owns_ledger:
            self._ledger = None
            ledger.close()


def _validate_days(days: Any, *, minimum: int = 0) -> int:
    """Validate a whole-day window with an optional lower bound."""
    try:
        value = int(days)
    except (TypeError, ValueError) as exc:
        raise ValidationError("days must be a whole number") from exc
    if value < minimum:
        if minimum == 0:
            raise ValidationError("days must be zero or positive")
        raise ValidationError("days must be at least {0}".format(minimum))
    return value


class _GuardSession:
    """Internal adapter that runs guarded checks through one gate.

    ``gate`` may be any object exposing ``check(text, rewrite=...)``; when it
    is omitted the SDK facade is used so calibration feedback is available.
    The facade is created lazily on the first guarded call, so validating an
    empty input never opens a ledger.
    """

    def __init__(
        self,
        *,
        gate: Any = None,
        policy: Any = DEFAULT_POLICY,
        db: Any = None,
        agent_id: str = "default",
        rewrite: bool = True,
    ) -> None:
        self.rewrite = bool(rewrite)
        self.agent_id = agent_id
        self._injected = gate
        self._policy = policy
        self._db = db
        self._facade: VerityGate | None = None

    def facade(self) -> VerityGate:
        """The SDK facade backing this session, created on first use."""
        if self._facade is None:
            self._facade = VerityGate(db=self._db, policy=self._policy)
        return self._facade

    def run(self, text: str) -> GuardedText:
        """Guard one string and return the safe value."""
        _require_text(text)
        if self._injected is not None:
            result = self._injected.check(text, rewrite=self.rewrite)
        elif self.rewrite:
            return self.facade().guard(text, agent_id=self.agent_id)
        else:
            result = self.facade().check(text, rewrite=False, agent_id=self.agent_id)
        return _guarded_text(result, fallback=text)

    def raw_check(self, text: str) -> GateResult:
        """Re-check a candidate substitute without rewriting it again."""
        if self._injected is not None:
            return self._injected.check(text, rewrite=False)
        return self.facade().check(text, rewrite=False, agent_id=self.agent_id)

    def prompt_feedback(self, days: int) -> str | None:
        """Calibration prompt section for this session's agent, or ``None``.

        An injected gate participates when it exposes ``prompt_feedback``; a
        plain test double simply opts out. A failure inside the calibration
        layer never breaks the caller's request.
        """
        source = self._injected if self._injected is not None else self.facade()
        getter = getattr(source, "prompt_feedback", None)
        if not callable(getter):
            return None
        try:
            return getter(self.agent_id, days=days)
        except Exception:  # noqa: BLE001 - injection must never break a request
            return None

    def close(self) -> None:
        if self._facade is not None:
            self._facade.close()
            self._facade = None


def _has_safe_substitute(session: _GuardSession, result: GateResult) -> bool:
    """Whether a blocked draft has a rewrite that is actually safe to ship."""
    if not result.blocked:
        return True
    substitute = result.rewritten_text
    if not substitute or substitute.strip() == (result.draft or "").strip():
        return False
    residual = result.metadata.get("residual_violations")
    if isinstance(residual, int):
        return residual <= 0
    try:
        return not session.raw_check(substitute).blocked
    except Exception:  # noqa: BLE001 - an unverifiable rewrite is not safe
        return False


def _replace_content(value: Any, guarded: GuardedText) -> bool:
    """Attach the guarded text to an object that exposes ``content``."""
    if isinstance(value, MutableMapping):
        value["content"] = guarded
        return True
    try:
        value.content = guarded
        return True
    except Exception:  # noqa: BLE001 - read-only containers keep their text
        return False


def _extract_text(value: Any) -> str | None:
    """Return the text a decorated function produced, if it is guardable."""
    if isinstance(value, str):
        return value
    content = getattr(value, "content", None)
    if isinstance(content, str):
        return content
    return None


def _apply_guard(
    value: Any,
    make_session: Callable[[], _GuardSession],
    *,
    raise_on_block: bool,
) -> Any:
    """Guard one return value with a fresh session."""
    if isinstance(value, GuardedText):
        return value
    if value is None:
        return None
    text = _extract_text(value)
    if text is None:
        raise TypeError(
            "verity_guarded requires a function returning str, None, or an "
            "object with a str content attribute; got {0}".format(type(value).__name__)
        )
    session = make_session()
    try:
        guarded = session.run(text)
        if not isinstance(value, str):
            _replace_content(value, guarded)
        if raise_on_block and not _has_safe_substitute(session, guarded.gate_result):
            result = guarded.gate_result
            raise OverclaimBlocked(
                "draft blocked by policy {0}: {1} violation(s) and no safe "
                "rewrite available".format(result.policy_id, len(result.violations)),
                gate_result=result,
                text=text,
            )
        return guarded
    finally:
        session.close()


def guard_text(
    text: str,
    *,
    gate: Any = None,
    policy: Any = DEFAULT_POLICY,
    db: Any = None,
    agent_id: str = "default",
    rewrite: bool = True,
) -> GuardedText:
    """Guard a single string without creating a long-lived facade.

    ``gate`` may be any object with a ``check`` method (the facade itself, a
    ``GateEngine`` or a test double); otherwise a temporary
    :class:`VerityGate` is created and closed around the call.
    """
    _require_text(text)
    session = _GuardSession(gate=gate, policy=policy, db=db, agent_id=agent_id, rewrite=rewrite)
    try:
        return session.run(text)
    finally:
        session.close()


def verity_guarded(
    func: Callable[..., Any] | None = None,
    *,
    gate: Any = None,
    policy: Any = DEFAULT_POLICY,
    db: Any = None,
    agent_id: str = "default",
    rewrite: bool = True,
    raise_on_block: bool = False,
) -> Any:
    """Guard the value returned by ``func``.

    Works as a bare decorator (``@verity_guarded``) and with parameters
    (``@verity_guarded(raise_on_block=True)``). The wrapped function may return
    a string or an object with a string ``content`` attribute; the decorator
    returns a :class:`GuardedText`, and also writes the guarded value back to
    ``content`` when the returned object allows it. ``raise_on_block=True``
    raises :class:`OverclaimBlocked` when the gate blocks the draft and the
    rewrite is not a safe substitute.
    """

    def decorate(target: Callable[..., Any]) -> Callable[..., Any]:
        if not callable(target):
            raise TypeError("verity_guarded expects a callable")

        def make_session() -> _GuardSession:
            return _GuardSession(
                gate=gate,
                policy=policy,
                db=db,
                agent_id=agent_id,
                rewrite=rewrite,
            )

        if inspect.iscoroutinefunction(target):

            @functools.wraps(target)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                value = await target(*args, **kwargs)
                return _apply_guard(value, make_session, raise_on_block=raise_on_block)

            return async_wrapper

        @functools.wraps(target)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            value = target(*args, **kwargs)
            return _apply_guard(value, make_session, raise_on_block=raise_on_block)

        return wrapper

    if func is not None:
        return decorate(func)
    return decorate


def _choice_messages(response: Any) -> list[tuple[Any, Any]]:
    """Pairs of (choice, message) from an OpenAI-style completion response."""
    if isinstance(response, Mapping):
        choices = response.get("choices") or []
    else:
        choices = getattr(response, "choices", None) or []
    pairs: list[tuple[Any, Any]] = []
    for choice in choices:
        if isinstance(choice, Mapping):
            message = choice.get("message")
        else:
            message = getattr(choice, "message", None)
        if message is not None:
            pairs.append((choice, message))
    return pairs


def _message_content(message: Any) -> Any:
    if isinstance(message, Mapping):
        return message.get("content")
    return getattr(message, "content", None)


def _attach_result(target: Any, result: GateResult) -> None:
    """Attach the gate result as ``.verity`` where the object allows it."""
    if target is None:
        return
    if isinstance(target, MutableMapping):
        target["verity"] = result.to_dict()
        return
    try:
        target.verity = result
    except Exception:  # noqa: BLE001 - frozen models simply carry no attribute
        return


def _inject_feedback(messages: Any, section: str) -> list[Any] | None:
    """Return a copy of ``messages`` with the calibration section merged in.

    ``None`` means "leave the request unchanged": there are no messages, the
    value is not a list, some entry is not a mapping, the leading system
    message has non-text content, or the conversation already carries the
    :data:`FEEDBACK_MARKER` heading. The caller's list and dicts are never
    mutated: every returned mapping is a copy.
    """
    if not isinstance(messages, list) or not messages:
        return None
    if not all(isinstance(item, Mapping) for item in messages):
        return None
    for item in messages:
        if item.get("role") == "system":
            if FEEDBACK_MARKER in str(item.get("content") or ""):
                return None
    injected: list[Any] = [dict(item) for item in messages]
    first = injected[0]
    if first.get("role") == "system":
        content = first.get("content")
        if not isinstance(content, str):
            return None
        first["content"] = "{0}\n\n{1}".format(content, section) if content.strip() else section
        return injected
    return [{"role": "system", "content": section}] + injected


class _GuardedCompletions:
    """Proxy for ``client.chat.completions``."""

    def __init__(self, owner: "GuardedOpenAIClient") -> None:
        self._owner = owner

    def create(self, *args: Any, **kwargs: Any) -> Any:
        return self._owner._create_guarded(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._owner._client.chat.completions, name)


class _GuardedChat:
    """Proxy for ``client.chat`` that hands out guarded completions."""

    def __init__(self, owner: "GuardedOpenAIClient") -> None:
        self._owner = owner

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name == "completions":
            return self._owner._completions
        return getattr(self._owner._client.chat, name)


class GuardedOpenAIClient:
    """Duck-typed wrapper around an OpenAI-style client.

    Every non-streaming ``chat.completions.create`` response is post-processed:
    assistant text is replaced with the guarded value, a ``.verity`` result is
    attached where the response object allows attributes, and the most recent
    :class:`~veritygate.models.GateResult` is exposed as ``last_result``. All
    other attributes and methods are delegated to the wrapped client.

    With ``inject_feedback=True`` the calibration prompt section is merged into
    the outgoing request before the call, and stored on ``last_brief``. The
    caller's message list is never mutated; a copy is sent instead.
    """

    def __init__(
        self,
        client: Any,
        *,
        session_factory: Callable[[], _GuardSession],
        inject_feedback: bool = False,
        feedback_days: int = FEEDBACK_DAYS_DEFAULT,
    ) -> None:
        self._client = client
        self._session_factory = session_factory
        self._session: _GuardSession | None = None
        self._inject_feedback = bool(inject_feedback)
        self._feedback_days = feedback_days
        self._completions = _GuardedCompletions(self)
        self.chat = _GuardedChat(self)
        self.last_result: GateResult | None = None
        self.last_brief: str | None = None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._client, name)

    def __enter__(self) -> "GuardedOpenAIClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return "GuardedOpenAIClient({0!r})".format(self._client)

    def _session_for_call(self) -> _GuardSession:
        if self._session is None:
            self._session = self._session_factory()
        return self._session

    def _feedback_section(self) -> str | None:
        """Request-time calibration section, or ``None`` when not available."""
        return self._session_for_call().prompt_feedback(self._feedback_days)

    def _create_guarded(self, *args: Any, **kwargs: Any) -> Any:
        if self._inject_feedback:
            self.last_brief = None
            section = self._feedback_section()
            if section:
                messages = _inject_feedback(kwargs.get("messages"), section)
                if messages is not None:
                    kwargs = dict(kwargs)
                    kwargs["messages"] = messages
                    self.last_brief = section
        response = self._client.chat.completions.create(*args, **kwargs)
        if kwargs.get("stream"):
            return response
        session = self._session_for_call()
        latest: GateResult | None = None
        for choice, message in _choice_messages(response):
            content = _message_content(message)
            if not isinstance(content, str) or not content.strip():
                continue
            guarded = session.run(content)
            _replace_content(message, guarded)
            _attach_result(message, guarded.gate_result)
            _attach_result(choice, guarded.gate_result)
            latest = guarded.gate_result
        if latest is not None:
            self.last_result = latest
            _attach_result(response, latest)
        return response

    def close(self) -> None:
        """Close the gate session owned by this wrapper."""
        if self._session is not None:
            self._session.close()
            self._session = None


def wrap_openai_client(
    client: Any,
    *,
    gate: Any = None,
    policy: Any = DEFAULT_POLICY,
    db: Any = None,
    agent_id: str = "default",
    rewrite: bool = True,
    inject_feedback: bool = False,
    feedback_days: int = FEEDBACK_DAYS_DEFAULT,
) -> GuardedOpenAIClient:
    """Wrap an OpenAI-style client so completion text passes the gate.

    The wrapper is duck-typed and never imports the ``openai`` package: any
    object exposing a callable ``chat.completions.create`` works. Responses are
    mutated in place, so callers keep their existing parsing code.

    ``inject_feedback=True`` (opt-in, default ``False``) merges the agent's
    calibration prompt section into the request messages - into a leading
    system message when there is one, otherwise as a new leading system
    message. Requests are not modified when the history is too short, when the
    messages cannot be copied safely, or when the section is already present.
    ``last_brief`` holds the section injected into the most recent request.
    """
    if client is None:
        raise TypeError("client is required")
    chat = getattr(client, "chat", None)
    completions = getattr(chat, "completions", None)
    if not callable(getattr(completions, "create", None)):
        raise TypeError("client.chat.completions.create must be callable")
    if inject_feedback:
        feedback_days = _validate_days(feedback_days, minimum=1)

    def factory() -> _GuardSession:
        return _GuardSession(
            gate=gate,
            policy=policy,
            db=db,
            agent_id=agent_id,
            rewrite=rewrite,
        )

    return GuardedOpenAIClient(
        client,
        session_factory=factory,
        inject_feedback=inject_feedback,
        feedback_days=feedback_days,
    )
