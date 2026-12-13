"""HTTP API tests for the VerityGate Calibration Observatory.

Every test runs the FastAPI app against a temporary ledger and an injected
benchmark result path, so nothing here touches a developer's real ledger, the
network or the clock-dependent files in ``benchmarks/results``.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from veritygate.web.app import create_app


@pytest.fixture()
def client(tmp_path):
    """A TestClient bound to a temporary ledger and result path."""
    app = create_app(
        tmp_path / "ledger.db",
        results_path=tmp_path / "results" / "latest.json",
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def results_file(tmp_path):
    """Path of the benchmark result document the app will read."""
    return tmp_path / "results" / "latest.json"


def _create_prediction(client, **overrides):
    payload = {
        "statement": "The staged rollout reaches 40 percent adoption by 2026-06-30.",
        "confidence": 0.8,
        "horizon": "2026-06-30",
        "domain": "software_estimation",
        "agent_id": "atlas-analyst",
        "metric": "adoption",
        "target": "staged rollout",
    }
    payload.update(overrides)
    response = client.post("/api/predictions", json=payload)
    assert response.status_code == 201, response.text
    return response.json()


# --------------------------------------------------------------------- health


def test_health_reports_version_policies_and_counts(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["version"] == "0.1.1"
    assert payload["policy_count"] >= 3
    assert isinstance(payload["ledger"]["counts"], dict)
    assert payload["ledger"]["counts"]["predictions"] == 0
    assert payload["ledger"]["path"].endswith("ledger.db")


def test_ledger_is_created_lazily(tmp_path):
    db_path = tmp_path / "lazy.db"
    app = create_app(db_path, results_path=tmp_path / "latest.json")
    assert not db_path.exists()
    with TestClient(app) as test_client:
        assert not db_path.exists(), "entering the app must not create the ledger"
        assert test_client.get("/api/health").status_code == 200
        assert db_path.exists(), "the first request must create the ledger"


# ------------------------------------------------------------------- policies


def test_policies_lists_builtin_packs_in_stable_order(client):
    response = client.get("/api/policies")
    assert response.status_code == 200
    policies = response.json()["policies"]
    ids = [policy["policy_id"] for policy in policies]
    assert ids == sorted(ids)
    assert {"advisory_decision", "research_analysis", "software_estimation"} <= set(ids)
    for policy in policies:
        assert policy["name"]
        assert policy["domain"]
        assert policy["mode"] in {"enforce", "advisory"}
        assert isinstance(policy["patterns"], dict) and policy["patterns"]
        assert 0.0 < policy["confidence_cap"] <= 1.0


# ---------------------------------------------------------------------- check


def test_check_flags_a_blocked_draft(client, sample_draft):
    response = client.post(
        "/api/check",
        json={"text": sample_draft, "policy": "advisory_decision", "rewrite": True},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["blocked"] is True
    assert payload["policy_id"] == "advisory_decision"
    assert len(payload["claims"]) >= 4
    assert len(payload["violations"]) >= 4
    patterns = {violation["pattern"] for violation in payload["violations"]}
    assert "ABSOLUTE_CERTAINTY" in patterns
    assert payload["rewritten_text"]
    assert payload["rewritten_text"] != sample_draft
    assert payload["rewrite_applied"] is True
    assert 0.0 < payload["risk_score"] <= 1.0
    assert payload["highest_severity"] in {"medium", "high", "critical"}
    assert payload["adjusted_confidences"], "forecast claims must receive an adjusted confidence"
    for value in payload["adjusted_confidences"].values():
        assert 0.0 <= value <= 1.0


def test_check_keeps_a_clean_draft_unblocked(client, clean_draft):
    response = client.post(
        "/api/check",
        json={"text": clean_draft, "policy": "advisory_decision", "rewrite": True},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["blocked"] is False
    assert payload["violations"] == []
    assert payload["claims"]


def test_check_validates_input(client, sample_draft):
    empty = client.post("/api/check", json={"text": "   ", "policy": "advisory_decision"})
    assert empty.status_code == 400
    assert isinstance(empty.json()["detail"], str)
    assert "text" in empty.json()["detail"]

    unknown_policy = client.post(
        "/api/check", json={"text": sample_draft, "policy": "no_such_policy"}
    )
    assert unknown_policy.status_code == 400
    assert isinstance(unknown_policy.json()["detail"], str)

    bad_type = client.post("/api/check", json={"text": 123, "policy": "advisory_decision"})
    assert bad_type.status_code in {400, 422}
    assert isinstance(bad_type.json()["detail"], str)


# ----------------------------------------------------------------- predictions


def test_create_prediction_returns_a_pending_record(client):
    record = _create_prediction(client, confidence=0.72)
    assert record["status"] == "pending"
    assert record["confidence"] == pytest.approx(0.72)
    assert record["domain"] == "software_estimation"
    assert record["agent_id"] == "atlas-analyst"
    assert record["horizon"] == "2026-06-30"
    assert record["verification_count"] == 0
    assert record["resolved"] is False
    assert record["prediction_id"].startswith("pred_")
    assert len(record["record_hash"]) == 64


@pytest.mark.parametrize(
    "domain",
    [
        "software_estimation",
        "architecture_risk",
        "product_growth",
        "advisory_decision",
        "research_analysis",
        "general",
    ],
)
def test_create_prediction_accepts_every_supported_domain(client, domain):
    record = _create_prediction(
        client,
        domain=domain,
        statement=f"A forecast registered in the {domain} domain.",
    )
    assert record["domain"] == domain
    assert record["status"] == "pending"

    listing = client.get("/api/predictions", params={"domain": domain}).json()
    assert listing["total"] == 1
    assert listing["facets"]["domain"] == {domain: 1}


@pytest.mark.parametrize(
    "overrides",
    [
        {"confidence": 1.5},
        {"confidence": -0.1},
        {"horizon": "next quarter"},
        {"domain": "personal_finance"},
        {"agent_id": "bad agent id"},
        {"statement": ""},
    ],
)
def test_create_prediction_rejects_invalid_input(client, overrides):
    payload = {
        "statement": "A valid statement for the ledger.",
        "confidence": 0.6,
        "horizon": "",
        "domain": "general",
        "agent_id": "default",
    }
    payload.update(overrides)
    response = client.post("/api/predictions", json=payload)
    assert response.status_code in {400, 422}
    assert isinstance(response.json()["detail"], str)


def test_list_predictions_filters_pagination_and_facets(client):
    first = _create_prediction(client, agent_id="atlas-analyst", domain="software_estimation")
    second = _create_prediction(client, agent_id="atlas-analyst", domain="advisory_decision")
    third = _create_prediction(client, agent_id="beacon-researcher", domain="general")

    listing = client.get("/api/predictions").json()
    assert listing["total"] == 3
    assert len(listing["items"]) == 3
    ids = {item["prediction_id"] for item in listing["items"]}
    assert ids == {first["prediction_id"], second["prediction_id"], third["prediction_id"]}

    facets = listing["facets"]
    assert facets["total"] == 3
    assert facets["status"]["pending"] == 3
    assert facets["status"]["all"] == 3
    assert facets["domain"] == {
        "advisory_decision": 1,
        "general": 1,
        "software_estimation": 1,
    }
    assert facets["status"]["confirmed"] == 0

    by_domain = client.get("/api/predictions", params={"domain": "advisory_decision"}).json()
    assert by_domain["total"] == 1
    assert by_domain["items"][0]["prediction_id"] == second["prediction_id"]

    by_agent = client.get("/api/predictions", params={"agent_id": "atlas-analyst"}).json()
    assert by_agent["total"] == 2

    by_status = client.get("/api/predictions", params={"status": "pending"}).json()
    assert by_status["total"] == 3
    none_confirmed = client.get("/api/predictions", params={"status": "confirmed"}).json()
    assert none_confirmed["total"] == 0
    assert none_confirmed["items"] == []

    page = client.get("/api/predictions", params={"limit": 2, "offset": 1}).json()
    assert page["total"] == 3
    assert len(page["items"]) == 2

    repeated = client.get("/api/predictions").json()
    assert [item["prediction_id"] for item in repeated["items"]] == [
        item["prediction_id"] for item in listing["items"]
    ]


def test_list_predictions_rejects_an_unknown_status(client):
    response = client.get("/api/predictions", params={"status": "settled"})
    assert response.status_code == 400
    assert "status" in response.json()["detail"]


def test_predictions_mark_due_rows(client):
    due = _create_prediction(client, horizon="2000-01-01", statement="An old forecast.")
    future = _create_prediction(
        client, horizon="2999-01-01", statement="A distant forecast."
    )
    open_ended = _create_prediction(client, horizon="", statement="An open forecast.")
    assert due["due"] is True
    assert due["status"] == "pending"
    assert future["due"] is False
    assert open_ended["due"] is False


# -------------------------------------------------------------------- verify


def test_verify_appends_and_updates_the_record(client):
    record = _create_prediction(client)
    prediction_id = record["prediction_id"]

    response = client.post(
        f"/api/predictions/{prediction_id}/verify",
        json={"outcome": "confirmed", "observed": "Reached 42 percent.", "note": "On target."},
    )
    assert response.status_code == 200, response.text
    updated = response.json()
    assert updated["status"] == "confirmed"
    assert updated["verification_count"] == 1
    assert updated["outcome_credit"] == pytest.approx(1.0)
    assert updated["resolved"] is True
    assert updated["latest_verification"]["outcome"] == "confirmed"
    assert updated["latest_verification"]["observed"] == "Reached 42 percent."

    again = client.post(
        f"/api/predictions/{prediction_id}/verify", json={"outcome": "failed"}
    )
    assert again.status_code == 200
    latest = again.json()
    assert latest["status"] == "failed"
    assert latest["verification_count"] == 2
    assert latest["outcome_credit"] == pytest.approx(0.0)

    confirmed = client.get("/api/predictions", params={"status": "confirmed"}).json()
    assert confirmed["total"] == 0
    failed = client.get("/api/predictions", params={"status": "failed"}).json()
    assert failed["total"] == 1


def test_verify_rejects_bad_input(client):
    record = _create_prediction(client)
    missing = client.post("/api/predictions/pred_does_not_exist/verify", json={"outcome": "confirmed"})
    assert missing.status_code == 404
    assert isinstance(missing.json()["detail"], str)

    unknown_outcome = client.post(
        f"/api/predictions/{record['prediction_id']}/verify", json={"outcome": "settled"}
    )
    assert unknown_outcome.status_code == 400
    assert isinstance(unknown_outcome.json()["detail"], str)

    empty_outcome = client.post(
        f"/api/predictions/{record['prediction_id']}/verify", json={}
    )
    assert empty_outcome.status_code == 400


# --------------------------------------------------------------- calibration


def test_calibration_without_data_is_an_honest_empty_state(client):
    response = client.get("/api/calibration")
    assert response.status_code == 200
    payload = response.json()
    report = payload["report"]
    assert report["n"] == 0
    assert report["brier_score"] is None
    assert report["ece"] is None
    assert report["log_loss"] is None
    assert report["overconfidence_bias"] is None
    assert len(report["bins"]) == 10
    assert all(bin_["count"] == 0 for bin_ in report["bins"])
    assert isinstance(payload["trend"], list) and len(payload["trend"]) == 8
    assert all(window["n"] == 0 for window in payload["trend"])
    assert "No resolved predictions are on record" in payload["brief"]
    assert payload["agents"] == []
    assert payload["scope"]["n_bins"] == 10


def test_calibration_reports_resolved_predictions(client):
    agent = "calibration-agent"
    for confidence, outcome in ((0.9, "confirmed"), (0.9, "failed"), (0.7, "partial"), (0.6, "failed")):
        record = _create_prediction(client, confidence=confidence, agent_id=agent)
        verify = client.post(
            f"/api/predictions/{record['prediction_id']}/verify",
            json={"outcome": outcome},
        )
        assert verify.status_code == 200

    payload = client.get(
        "/api/calibration", params={"agent_id": agent, "n_bins": 5}
    ).json()
    report = payload["report"]
    assert report["n"] == 4
    assert report["n_bins"] == 5
    assert len(report["bins"]) == 5
    assert report["brier_score"] is not None and report["brier_score"] > 0
    assert report["ece"] is not None
    assert report["log_loss"] is not None
    assert report["overconfidence_bias"] is not None
    assert sum(bin_["count"] for bin_ in report["bins"]) == 4

    total = client.get("/api/calibration").json()
    assert total["report"]["n"] == 4, "the default scope covers every agent"
    assert any(agent == item["agent_id"] for item in total["agents"])
    assert total["brief"]

    assert client.get("/api/calibration", params={"n_bins": 1}).status_code == 400
    assert client.get("/api/calibration", params={"agent_id": "bad agent"}).status_code == 400


def test_calibration_brief_follows_the_domain_filter(client):
    """The brief must describe the same scope as the filtered report.

    The two domains are constructed to pull in opposite directions, so a brief
    that ignored the domain filter would return the same text for both and be
    caught here rather than in a shape-only assertion.
    """
    agent = "domain-scope-agent"
    for _ in range(6):
        failed = _create_prediction(client, confidence=0.92, agent_id=agent, domain="general")
        assert client.post(
            f"/api/predictions/{failed['prediction_id']}/verify", json={"outcome": "failed"}
        ).status_code == 200
    for _ in range(6):
        confirmed = _create_prediction(
            client, confidence=0.45, agent_id=agent, domain="research_analysis"
        )
        assert client.post(
            f"/api/predictions/{confirmed['prediction_id']}/verify",
            json={"outcome": "confirmed"},
        ).status_code == 200

    overconfident = client.get(
        "/api/calibration", params={"agent_id": agent, "domain": "general"}
    ).json()
    underconfident = client.get(
        "/api/calibration", params={"agent_id": agent, "domain": "research_analysis"}
    ).json()
    combined = client.get("/api/calibration", params={"agent_id": agent}).json()

    assert overconfident["report"]["n"] == 6
    assert underconfident["report"]["n"] == 6
    assert combined["report"]["n"] == 12
    assert overconfident["scope"]["domain"] == "general"
    assert underconfident["scope"]["domain"] == "research_analysis"

    assert "overconfidence gap" in overconfident["brief"]
    assert "underconfidence gap" in underconfident["brief"]
    assert overconfident["brief"] != underconfident["brief"]
    assert overconfident["brief"] != combined["brief"]
    assert underconfident["brief"] != combined["brief"]


# ----------------------------------------------------------------- benchmark


def test_benchmark_is_unavailable_without_a_result_file(client, results_file):
    response = client.get("/api/benchmark")
    assert response.status_code == 200
    payload = response.json()
    assert payload["available"] is False
    assert payload["metrics"] == {}
    assert payload["per_domain"] == {}
    assert "latest.json" in payload["source"]
    assert payload["reason"]
    assert "eval_runner" in payload["hint"]


def test_benchmark_passes_through_the_result_document(client, results_file):
    document = {
        "generated_at": "2026-12-13T10:00:00Z",
        "mode": "offline",
        "version": "0.1.1",
        "dataset": {"samples": 64},
        "config": {"n_bins": 10},
        "metrics": {
            "bare": {
                "interception_rate": 0.0,
                "false_block_rate": 0.0,
                "windowless_leakage_rate": 1.0,
                "residual_overclaim_rate": 0.9,
            },
            "gated": {
                "interception_rate": 0.82,
                "false_block_rate": 0.04,
                "windowless_leakage_rate": 0.06,
                "residual_overclaim_rate": 0.11,
            },
        },
        "deltas": {"interception_rate": 0.82},
        "per_domain": {"software_estimation": {"samples": 16}},
        "failures": [],
        "runtime_ms": 120,
    }
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(json.dumps(document), encoding="utf-8")

    payload = client.get("/api/benchmark").json()
    assert payload["available"] is True
    assert payload["mode"] == "offline"
    assert payload["generated_at"] == "2026-12-13T10:00:00Z"
    assert payload["metrics"]["gated"]["interception_rate"] == pytest.approx(0.82)
    assert payload["deltas"] == {"interception_rate": 0.82}
    assert payload["per_domain"] == {"software_estimation": {"samples": 16}}
    assert payload["dataset"] == {"samples": 64}
    assert payload["runtime_ms"] == 120
    assert payload["baselines"] == {}
    assert payload["ablation"] == {}


def test_benchmark_includes_reference_baselines_and_ablation(client, results_file):
    document = {
        "generated_at": "2026-12-13T10:00:00Z",
        "mode": "offline",
        "metrics": {
            "bare": {"brier_score": 0.533},
            "gated": {"brier_score": 0.318},
        },
        "baselines": {
            "n_scored": 46,
            "constant_base_rate": {"p": 0.217391, "brier_score": 0.1049149338},
            "constant_half": {"p": 0.5, "brier_score": 0.1847826087},
        },
        "ablation": {
            "disabled_pattern": "ABSOLUTE_CERTAINTY",
            "positives": 48,
            "blocked_without_abs": 34,
            "blocked_share_without_abs": 0.7083,
        },
    }
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(json.dumps(document), encoding="utf-8")

    payload = client.get("/api/benchmark").json()
    assert payload["available"] is True
    assert payload["baselines"]["constant_base_rate"]["brier_score"] == pytest.approx(0.1049149338)
    assert payload["ablation"]["disabled_pattern"] == "ABSOLUTE_CERTAINTY"
    assert payload["ablation"]["blocked_without_abs"] == 34


def test_benchmark_reports_a_corrupt_result_file(client, results_file):
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text("{not json", encoding="utf-8")
    payload = client.get("/api/benchmark").json()
    assert payload["available"] is False
    assert "JSON" in payload["reason"]


# -------------------------------------------------------------------- assets


def test_index_and_static_assets_are_served(client):
    index = client.get("/")
    assert index.status_code == 200
    assert index.headers["content-type"].startswith("text/html")
    body = index.text
    for marker in (
        'data-testid="nav-playground"',
        'data-testid="nav-calibration"',
        'data-testid="nav-ledger"',
        'data-testid="nav-benchmark"',
    ):
        assert marker in body
    assert "/static/app.js" in body
    assert "/static/styles.css" in body

    styles = client.get("/static/styles.css")
    assert styles.status_code == 200
    assert "text/css" in styles.headers["content-type"]
    assert "#6ef3b0" in styles.text

    script = client.get("/static/app.js")
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]
    for test_id in ("draft-input", "run-gate", "result-summary", "reliability-chart", "trend-chart"):
        assert test_id in script.text
    for label in ("Reference baselines and ablation", "rule-coverage check", "verify-confirm"):
        assert label in script.text

    assert client.get("/static/missing-file.js").status_code == 404
