"""Tests for the VerityGate SDK facade and its integrations.

The deterministic contract details (rewrite selection, blocked handling, the
OpenAI wrapper) are exercised with a scripted gate double, so they do not
depend on detector internals. A smaller set of real-gate tests proves the SDK
is wired to the shipped engine, ledger and calibration layers.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from veritygate.errors import PolicyError, ValidationError, VerityGateError
from veritygate.ledger import Ledger
from veritygate.models import GateResult
from veritygate.sdk import (
    GuardedText,
    OverclaimBlocked,
    VerityGate,
    guard_text,
    verity_guarded,
    wrap_openai_client,
)


class ScriptedGate:
    """A gate double that replays prepared results and records calls."""

    def __init__(self, *results: GateResult) -> None:
        if not results:
            raise ValueError("ScriptedGate needs at least one result")
        self._results = list(results)
        self.calls: list[dict[str, object]] = []

    def check(self, text: str, *, rewrite: bool = False) -> GateResult:
        self.calls.append({"text": text, "rewrite": rewrite})
        if len(self._results) > 1:
            return self._results.pop(0)
        return self._results[0]


def make_result(
    text: str,
    *,
    blocked: bool = False,
    rewritten: str | None = None,
    residual: int | None = None,
) -> GateResult:
    """Build a gate result with the fields the SDK reads."""
    metadata: dict[str, object] = {}
    if residual is not None:
        metadata["residual_violations"] = residual
    return GateResult(
        draft=text,
        policy_id="test_policy",
        blocked=blocked,
        rewritten_text=rewritten,
        rewrite_applied=rewritten is not None,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# GuardedText
# ---------------------------------------------------------------------------


def test_guarded_text_keeps_string_semantics() -> None:
    result = make_result("draft", rewritten="safe text")
    guarded = GuardedText("safe text", result)

    assert isinstance(guarded, str)
    assert guarded == "safe text"
    assert guarded.upper() == "SAFE TEXT"
    assert "{0}".format(guarded) == "safe text"
    assert guarded.split() == ["safe", "text"]
    assert {"safe text": 1}[guarded] == 1
    assert json.dumps({"text": guarded}) == '{"text": "safe text"}'
    assert guarded.gate_result is result
    assert guarded.blocked is False
    assert guarded.policy_id == "test_policy"
    assert "GuardedText" in repr(guarded)


def test_guarded_text_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        GuardedText(None, make_result("draft"))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# guard_text helper
# ---------------------------------------------------------------------------


def test_guard_text_returns_the_safe_rewrite() -> None:
    gate = ScriptedGate(make_result("risky draft", rewritten="hedged draft"))

    guarded = guard_text("risky draft", gate=gate)

    assert isinstance(guarded, GuardedText)
    assert guarded == "hedged draft"
    assert gate.calls == [{"text": "risky draft", "rewrite": True}]


def test_guard_text_without_rewrite_returns_the_original() -> None:
    gate = ScriptedGate(make_result("risky draft", blocked=True))

    guarded = guard_text("risky draft", gate=gate, rewrite=False)

    assert guarded == "risky draft"
    assert guarded.blocked is True
    assert gate.calls[0]["rewrite"] is False


def test_guard_text_validates_input() -> None:
    with pytest.raises(ValidationError):
        guard_text("")
    with pytest.raises(ValidationError):
        guard_text(123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# verity_guarded decorator
# ---------------------------------------------------------------------------


def test_decorator_parameterised_rewrites_return_value() -> None:
    gate = ScriptedGate(make_result("draft", rewritten="guarded"))

    @verity_guarded(gate=gate)
    def generate(topic: str) -> str:
        """Generate a draft."""
        return "draft about {0}".format(topic)

    value = generate("caching")

    assert isinstance(value, GuardedText)
    assert value == "guarded"
    assert gate.calls[0]["text"] == "draft about caching"
    assert generate.__name__ == "generate"
    assert generate.__doc__ == "Generate a draft."


def test_decorator_bare_form_uses_the_default_gate(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("VERITYGATE_DB", str(tmp_path / "bare.db"))

    @verity_guarded
    def describe() -> str:
        return "The build will definitely pass every check today."

    value = describe()

    assert isinstance(value, GuardedText)
    assert value.gate_result.policy_id
    assert isinstance(str(value), str)


def test_decorator_updates_content_objects() -> None:
    gate = ScriptedGate(make_result("draft", rewritten="safe"))
    captured: dict[str, object] = {}

    @verity_guarded(gate=gate)
    def respond() -> SimpleNamespace:
        message = SimpleNamespace(content="draft", role="assistant")
        captured["message"] = message
        return message

    value = respond()

    assert value == "safe"
    assert captured["message"].content == "safe"


def test_decorator_raise_on_block_without_rewrite() -> None:
    gate = ScriptedGate(make_result("risky draft", blocked=True))

    @verity_guarded(gate=gate, raise_on_block=True)
    def generate() -> str:
        return "risky draft"

    with pytest.raises(OverclaimBlocked) as info:
        generate()

    assert isinstance(info.value, VerityGateError)
    assert info.value.gate_result is not None
    assert info.value.gate_result.blocked is True
    assert info.value.text == "risky draft"


def test_decorator_raise_on_block_with_unsafe_rewrite() -> None:
    gate = ScriptedGate(make_result("risky draft", blocked=True, rewritten="still risky", residual=2))

    @verity_guarded(gate=gate, raise_on_block=True)
    def generate() -> str:
        return "risky draft"

    with pytest.raises(OverclaimBlocked):
        generate()


def test_decorator_accepts_a_clean_rewrite() -> None:
    gate = ScriptedGate(make_result("risky draft", blocked=True, rewritten="safe", residual=0))

    @verity_guarded(gate=gate, raise_on_block=True)
    def generate() -> str:
        return "risky draft"

    assert generate() == "safe"


def test_decorator_accepts_an_unblocked_rewrite() -> None:
    gate = ScriptedGate(
        make_result("risky draft", blocked=True, rewritten="maybe safe"),
        make_result("maybe safe", blocked=False),
    )

    @verity_guarded(gate=gate, raise_on_block=True)
    def generate() -> str:
        return "risky draft"

    assert generate() == "maybe safe"
    assert gate.calls[-1]["rewrite"] is False


def test_decorator_rejects_unsupported_return_values() -> None:
    gate = ScriptedGate(make_result("draft"))

    @verity_guarded(gate=gate)
    def number() -> int:
        return 42

    with pytest.raises(TypeError):
        number()


def test_decorator_supports_async_functions() -> None:
    gate = ScriptedGate(make_result("draft", rewritten="safe"))

    @verity_guarded(gate=gate)
    async def generate() -> str:
        return "draft"

    assert asyncio.run(generate()) == "safe"


def test_decorator_requires_a_callable() -> None:
    with pytest.raises(TypeError):
        verity_guarded(gate=ScriptedGate(make_result("draft")))("not callable")


# ---------------------------------------------------------------------------
# wrap_openai_client
# ---------------------------------------------------------------------------


def make_fake_client(content: str) -> SimpleNamespace:
    """Build an OpenAI-shaped client with a scripted completion."""
    calls: list[dict[str, object]] = []

    def create(**kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        message = SimpleNamespace(content=content, role="assistant")
        choice = SimpleNamespace(message=message, index=0, finish_reason="stop")
        return SimpleNamespace(choices=[choice], id="resp_1", model=kwargs.get("model"))

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        models=SimpleNamespace(list=lambda: ["fake-model"]),
    )
    client.calls = calls  # type: ignore[attr-defined]
    return client


def test_wrap_openai_client_guards_object_responses() -> None:
    gate = ScriptedGate(make_result("draft", rewritten="safe"))
    client = make_fake_client("draft")
    wrapper = wrap_openai_client(client, gate=gate)

    response = wrapper.chat.completions.create(model="fake-model", messages=[{"role": "user", "content": "hi"}])

    assert client.calls == [{"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]}]
    message = response.choices[0].message
    assert isinstance(message.content, GuardedText)
    assert message.content == "safe"
    assert message.verity is message.content.gate_result
    assert response.verity is message.content.gate_result
    assert wrapper.last_result is message.content.gate_result
    assert wrapper.models.list() == ["fake-model"]
    wrapper.close()


def test_wrap_openai_client_guards_dict_responses() -> None:
    gate = ScriptedGate(make_result("draft", rewritten="safe"))
    calls: list[dict[str, object]] = []

    def create(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return {
            "id": "resp_dict",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "draft"}}],
        }

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    wrapper = wrap_openai_client(client, gate=gate)

    response = wrapper.chat.completions.create(model="fake-model")

    message = response["choices"][0]["message"]
    assert isinstance(message["content"], GuardedText)
    assert message["content"] == "safe"
    assert message["verity"]["policy_id"] == "test_policy"
    assert response["verity"]["policy_id"] == "test_policy"
    assert calls and wrapper.last_result is not None


def test_wrap_openai_client_leaves_streaming_alone() -> None:
    gate = ScriptedGate(make_result("draft", rewritten="safe"))
    chunks = iter(["chunk-1", "chunk-2"])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: chunks))
    )
    wrapper = wrap_openai_client(client, gate=gate)

    response = wrapper.chat.completions.create(model="fake-model", stream=True)

    assert response is chunks
    assert gate.calls == []
    assert wrapper.last_result is None


def test_wrap_openai_client_rejects_non_clients() -> None:
    with pytest.raises(TypeError):
        wrap_openai_client(object())


def test_wrap_openai_client_skips_empty_content() -> None:
    gate = ScriptedGate(make_result("draft"))
    message = SimpleNamespace(content=None, role="assistant", tool_calls=[])
    response = SimpleNamespace(choices=[SimpleNamespace(message=message, index=0)])
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response))
    )
    wrapper = wrap_openai_client(client, gate=gate)

    assert wrapper.chat.completions.create(model="m") is response
    assert gate.calls == []
    assert wrapper.last_result is None


# ---------------------------------------------------------------------------
# VerityGate facade against the real engine, ledger and calibration layers
# ---------------------------------------------------------------------------


def test_facade_check_against_the_real_gate(tmp_path) -> None:
    gate = VerityGate(str(tmp_path / "gate.db"), policy="advisory_decision")
    try:
        result = gate.check(
            "We are 100% certain this will definitely ship on time.",
            rewrite=True,
        )
    finally:
        gate.close()

    assert result.policy_id == "advisory_decision"
    assert result.claims
    assert result.violations
    assert result.blocked is True
    assert result.rewritten_text
    assert result.rewritten_text != result.draft


def test_facade_guard_returns_guarded_text(tmp_path, sample_draft) -> None:
    gate = VerityGate(str(tmp_path / "guard.db"))
    try:
        guarded = gate.guard(sample_draft, agent_id="tester")
    finally:
        gate.close()

    assert isinstance(guarded, GuardedText)
    assert guarded.gate_result.claims
    assert guarded.gate_result.violations
    assert isinstance(str(guarded), str)


def test_facade_ledger_loop(tmp_path) -> None:
    gate = VerityGate(str(tmp_path / "loop.db"))
    try:
        first = gate.predict(
            "The migration ships by 2026-04-30.",
            confidence=0.9,
            horizon="2020-01-01",
            domain="software_estimation",
            agent_id="tester",
            metric="duration",
            target="migration",
        )
        assert first["status"] == "pending"
        assert first["due"] is True
        assert first["prediction_id"].startswith("pred")

        second = gate.predict("Latency halves.", confidence=0.4, horizon="2999-01-01", agent_id="tester")
        third = gate.predict("Adoption reaches two squads.", confidence=0.7, agent_id="tester")

        verified = gate.verify(first["prediction_id"], "confirmed", observed="Shipped on time.")
        assert verified["outcome"] == "confirmed"
        assert verified["status"] == "confirmed"
        assert verified["verification"]["outcome"] == "confirmed"
        gate.verify(second["prediction_id"], "failed")
        gate.verify(third["prediction_id"], "void")

        report = gate.report("tester")
        assert report.n == 2
        assert report.brier_score == pytest.approx(0.085)
        assert report.overconfidence_bias == pytest.approx(0.15)
        assert gate.report("tester", days=3650).n == 2

        assert gate.predictions(status="pending", agent_id="tester") == []
        assert len(gate.predictions(agent_id="tester")) == 3
        assert gate.predictions(domain="software_estimation")[0]["prediction_id"] == first["prediction_id"]

        upcoming = gate.predict(
            "Nightly backups are restored.",
            confidence=0.65,
            horizon="2020-01-01",
            agent_id="tester",
        )
        due = gate.due()
        assert [record["prediction_id"] for record in due] == [upcoming["prediction_id"]]
    finally:
        gate.close()


def test_facade_brief_cases(tmp_path) -> None:
    gate = VerityGate(str(tmp_path / "brief.db"))
    try:
        assert "No resolved predictions are on record" in gate.brief("tester")

        record = gate.predict("Two squads adopt the template.", confidence=0.8, agent_id="tester")
        gate.verify(record["prediction_id"], "confirmed")

        below = gate.brief("tester")
        assert "below the 5-sample threshold" in below
    finally:
        gate.close()


def test_facade_injects_calibration_feedback(tmp_path) -> None:
    gate = VerityGate(str(tmp_path / "feedback.db"))
    try:
        record = gate.predict("Two squads adopt the template.", confidence=0.8, agent_id="tester")
        gate.verify(record["prediction_id"], "confirmed")

        result = gate.check(
            "The team will definitely ship on time.",
            inject_feedback=True,
            agent_id="tester",
        )
        assert result.feedback_brief is not None
        assert result.feedback_brief == gate.brief("tester")

        plain = gate.check("The team will definitely ship on time.")
        assert plain.feedback_brief is None
    finally:
        gate.close()


def test_facade_opens_the_ledger_lazily(tmp_path, clean_draft) -> None:
    db = tmp_path / "lazy.db"
    gate = VerityGate(str(db))
    try:
        gate.check(clean_draft)
        assert not db.exists()
        gate.predict("Backups are restored weekly.", confidence=0.5)
        assert db.exists()
    finally:
        gate.close()


def test_facade_rejects_unknown_policy(tmp_path) -> None:
    with pytest.raises(PolicyError):
        VerityGate(str(tmp_path / "bad.db"), policy="no_such_policy")


def test_facade_supports_in_memory_ledger() -> None:
    gate = VerityGate(":memory:")
    try:
        assert gate.db_path == ":memory:"
        record = gate.predict("Memory only prediction.", confidence=0.5)
        assert record["status"] == "pending"
        assert gate.predictions()[0]["prediction_id"] == record["prediction_id"]
    finally:
        gate.close()


def test_facade_close_is_idempotent_and_respects_ownership(tmp_path) -> None:
    shared = Ledger(tmp_path / "shared.db")
    try:
        gate = VerityGate(ledger=shared)
        gate.predict("Shared ledger prediction.", confidence=0.6)
        gate.close()
        gate.close()
        assert isinstance(shared.counts(), dict)
    finally:
        shared.close()


def test_facade_validates_inputs(tmp_path) -> None:
    gate = VerityGate(str(tmp_path / "valid.db"))
    try:
        with pytest.raises(ValidationError):
            gate.check("   ")
        with pytest.raises(ValidationError):
            gate.report(days=-1)
        with pytest.raises(ValidationError):
            gate.brief(days=-1)
    finally:
        gate.close()
