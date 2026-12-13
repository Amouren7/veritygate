"""Tests for the VerityGate command-line interface.

Every test calls :func:`veritygate.cli.main` in process, so the CLI contract
(exit codes, JSON documents, aligned text) is verified without spawning a
shell. No test touches the network or the developer's default ledger.
"""

from __future__ import annotations

import json
import os
import sys
import types

import pytest

from veritygate import __version__, cli


def read_json(capsys: pytest.CaptureFixture[str]) -> object:
    """Parse the single JSON document the CLI printed on stdout."""
    captured = capsys.readouterr()
    return json.loads(captured.out)


def test_version_flag(capsys) -> None:
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == "veritygate {0}".format(__version__)


def test_help_flag(capsys) -> None:
    assert cli.main(["--help"]) == 0
    assert "check" in capsys.readouterr().out


def test_missing_command_returns_usage_error(capsys) -> None:
    assert cli.main([]) == cli.EXIT_USAGE
    assert "usage" in capsys.readouterr().err.lower()


def test_unknown_command_returns_usage_error() -> None:
    assert cli.main(["bogus"]) == cli.EXIT_USAGE


def test_check_json_document(capsys, tmp_path, sample_draft) -> None:
    code = cli.main(
        [
            "check",
            "--db",
            str(tmp_path / "check.db"),
            "--text",
            sample_draft,
            "--rewrite",
            "--json",
        ]
    )

    payload = read_json(capsys)
    assert code == cli.EXIT_OK
    assert payload["draft"] == sample_draft
    assert payload["policy_id"] == "advisory_decision"
    assert payload["blocked"] is True
    assert payload["claims"]
    assert payload["violations"]
    assert payload["rewritten_text"]
    assert payload["risk_score"] > 0


def test_check_human_output_is_aligned(capsys, tmp_path, sample_draft) -> None:
    code = cli.main(["check", "--db", str(tmp_path / "human.db"), "--text", sample_draft])
    out = capsys.readouterr().out

    assert code == cli.EXIT_OK
    assert out.startswith("VerityGate check\n")
    assert "policy" in out
    assert "blocked" in out
    assert "Violations" in out
    assert "ABSOLUTE_CERTAINTY" in out


def test_check_fail_on_block_returns_three(capsys, tmp_path, sample_draft) -> None:
    code = cli.main(
        [
            "check",
            "--db",
            str(tmp_path / "blocked.db"),
            "--text",
            sample_draft,
            "--fail-on-block",
        ]
    )
    out = capsys.readouterr().out

    assert code == cli.EXIT_BLOCKED
    assert "blocked" in out


def test_check_clean_draft_does_not_fail(capsys, tmp_path, clean_draft) -> None:
    code = cli.main(
        [
            "check",
            "--db",
            str(tmp_path / "clean.db"),
            "--text",
            clean_draft,
            "--fail-on-block",
            "--json",
        ]
    )
    payload = read_json(capsys)

    assert code == cli.EXIT_OK
    assert payload["blocked"] is False
    assert payload["violations"] == []


def seed_resolved_agent(capsys, db: str, *, agent_id: str, count: int = 6) -> None:
    """Create and resolve ``count`` predictions for one agent through the CLI."""
    prediction_ids: list[str] = []
    for index in range(count):
        code = cli.main(
            [
                "predict",
                "--db",
                db,
                "--statement",
                "Forecast {0} resolves as expected.".format(index),
                "--confidence",
                "0.95",
                "--agent-id",
                agent_id,
                "--json",
            ]
        )
        record = read_json(capsys)
        assert code == cli.EXIT_OK
        prediction_ids.append(record["prediction_id"])
    for prediction_id in prediction_ids:
        code = cli.main(
            [
                "verify",
                "--db",
                db,
                prediction_id,
                "--outcome",
                "failed",
                "--json",
            ]
        )
        assert code == cli.EXIT_OK
        capsys.readouterr()


def seed_anchor_ledger(capsys, db: str) -> list[str]:
    """Create two predictions and one verification through the CLI."""
    prediction_ids: list[str] = []
    for index in range(2):
        code = cli.main(
            [
                "predict",
                "--db",
                db,
                "--statement",
                "Anchor forecast {0} for the rollout.".format(index),
                "--confidence",
                "0.7",
                "--json",
            ]
        )
        record = read_json(capsys)
        assert code == cli.EXIT_OK
        prediction_ids.append(record["prediction_id"])
    code = cli.main(["verify", "--db", db, prediction_ids[1], "--outcome", "confirmed", "--json"])
    assert code == cli.EXIT_OK
    capsys.readouterr()
    return prediction_ids


def test_check_injects_calibration_feedback_for_an_explicit_agent(capsys, tmp_path, sample_draft) -> None:
    db = str(tmp_path / "check-feedback.db")
    seed_resolved_agent(capsys, db, agent_id="cli-agent")

    code = cli.main(
        ["check", "--db", db, "--text", sample_draft, "--agent-id", "cli-agent", "--json"]
    )
    payload = read_json(capsys)

    assert code == cli.EXIT_OK
    assert isinstance(payload["feedback_brief"], str)
    assert payload["feedback_brief"]
    assert "overconfidence gap" in payload["feedback_brief"]
    assert "Lower stated confidence" in payload["feedback_brief"]

    code = cli.main(["check", "--db", db, "--text", sample_draft, "--agent-id", "cli-agent"])
    out = capsys.readouterr().out

    assert code == cli.EXIT_OK
    assert "Calibration brief" in out
    assert "overconfidence gap" in out

    # Without --agent-id the CLI consults its own "default" agent, which has no
    # resolved predictions here, so no brief is injected.
    code = cli.main(["check", "--db", db, "--text", sample_draft, "--json"])
    payload = read_json(capsys)
    assert code == cli.EXIT_OK
    assert payload["feedback_brief"] is None


def test_check_never_creates_a_ledger(capsys, tmp_path, sample_draft) -> None:
    db = tmp_path / "nested" / "never-created.db"

    code = cli.main(["check", "--db", str(db), "--text", sample_draft, "--json"])
    payload = read_json(capsys)
    assert code == cli.EXIT_OK
    assert payload["feedback_brief"] is None
    assert not db.exists()
    assert not db.parent.exists()

    code = cli.main(["check", "--db", str(db), "--text", sample_draft, "--agent-id", "cli-agent", "--json"])
    payload = read_json(capsys)
    assert code == cli.EXIT_OK
    assert payload["feedback_brief"] is None
    assert not db.exists()
    assert not db.parent.exists()


def test_check_reads_a_file(capsys, tmp_path, sample_draft) -> None:
    draft_path = tmp_path / "draft.txt"
    draft_path.write_text(sample_draft, encoding="utf-8")

    code = cli.main(
        [
            "check",
            "--db",
            str(tmp_path / "file.db"),
            "--file",
            str(draft_path),
            "--json",
        ]
    )
    payload = read_json(capsys)

    assert code == cli.EXIT_OK
    assert payload["draft"] == sample_draft


def test_check_reads_stdin(capsys, tmp_path, sample_draft, monkeypatch) -> None:
    monkeypatch.setattr(sys, "stdin", type("FakeStdin", (), {"read": lambda self: sample_draft})())

    code = cli.main(["check", "--db", str(tmp_path / "stdin.db"), "--file", "-", "--json"])
    payload = read_json(capsys)

    assert code == cli.EXIT_OK
    assert payload["draft"] == sample_draft


def test_check_requires_a_draft(capsys, tmp_path) -> None:
    code = cli.main(["check", "--db", str(tmp_path / "none.db")])
    err = capsys.readouterr().err

    assert code == cli.EXIT_USAGE
    assert "--text" in err


def test_check_rejects_two_sources(capsys, tmp_path) -> None:
    code = cli.main(
        ["check", "--db", str(tmp_path / "two.db"), "--text", "Some text.", "--file", "x.txt"]
    )
    err = capsys.readouterr().err

    assert code == cli.EXIT_USAGE
    assert "not both" in err


def test_check_missing_file_returns_usage_error(capsys, tmp_path) -> None:
    code = cli.main(
        ["check", "--db", str(tmp_path / "missing.db"), "--file", str(tmp_path / "absent.txt")]
    )
    err = capsys.readouterr().err

    assert code == cli.EXIT_USAGE
    assert "file not found" in err


def test_check_unknown_policy_returns_usage_error(capsys, tmp_path) -> None:
    code = cli.main(
        [
            "check",
            "--db",
            str(tmp_path / "policy.db"),
            "--text",
            "The build will definitely pass.",
            "--policy",
            "no_such_policy",
        ]
    )
    captured = capsys.readouterr()

    assert code == cli.EXIT_USAGE
    assert "PolicyError" in captured.err


def test_json_error_document(capsys, tmp_path) -> None:
    code = cli.main(
        [
            "check",
            "--db",
            str(tmp_path / "jsonerr.db"),
            "--text",
            "The build will definitely pass.",
            "--policy",
            "no_such_policy",
            "--json",
        ]
    )
    payload = read_json(capsys)

    assert code == cli.EXIT_USAGE
    assert payload["ok"] is False
    assert payload["error_type"] == "PolicyError"


def test_predict_verify_report_loop(capsys, tmp_path) -> None:
    db = str(tmp_path / "loop.db")

    code = cli.main(
        [
            "--db",
            db,
            "predict",
            "--statement",
            "The migration ships by 2026-04-30.",
            "--confidence",
            "0.9",
            "--horizon",
            "2999-01-01",
            "--domain",
            "software_estimation",
            "--agent-id",
            "cli-tester",
            "--json",
        ]
    )
    record = read_json(capsys)
    assert code == cli.EXIT_OK
    assert record["status"] == "pending"
    assert record["agent_id"] == "cli-tester"
    prediction_id = record["prediction_id"]

    code = cli.main(
        [
            "verify",
            "--db",
            db,
            prediction_id,
            "--outcome",
            "confirmed",
            "--observed",
            "Shipped on time.",
            "--json",
        ]
    )
    verified = read_json(capsys)
    assert code == cli.EXIT_OK
    assert verified["status"] == "confirmed"
    assert verified["outcome"] == "confirmed"

    code = cli.main(["report", "--db", db, "--agent-id", "cli-tester", "--json"])
    report = read_json(capsys)
    assert code == cli.EXIT_OK
    assert report["n"] == 1
    assert report["brier_score"] == pytest.approx(0.01)

    code = cli.main(["brief", "--db", db, "--agent-id", "cli-tester", "--json"])
    brief = read_json(capsys)
    assert code == cli.EXIT_OK
    assert brief["brief"]
    assert "below the 5-sample threshold" in brief["brief"]


def test_predict_human_output(capsys, tmp_path) -> None:
    code = cli.main(
        [
            "predict",
            "--db",
            str(tmp_path / "human-predict.db"),
            "--statement",
            "Latency halves after the index change.",
            "--confidence",
            "0.7",
        ]
    )
    out = capsys.readouterr().out

    assert code == cli.EXIT_OK
    assert out.startswith("Prediction registered")
    assert "confidence" in out
    assert "open-ended" in out


def test_predict_rejects_out_of_range_confidence(capsys, tmp_path) -> None:
    code = cli.main(
        [
            "predict",
            "--db",
            str(tmp_path / "range.db"),
            "--statement",
            "Unlikely outcome.",
            "--confidence",
            "1.5",
        ]
    )
    err = capsys.readouterr().err

    assert code == cli.EXIT_USAGE
    assert "confidence" in err.lower()


def test_verify_unknown_prediction_returns_usage_error(capsys, tmp_path) -> None:
    code = cli.main(
        [
            "verify",
            "--db",
            str(tmp_path / "unknown.db"),
            "pred_missing",
            "--outcome",
            "confirmed",
        ]
    )
    assert code == cli.EXIT_USAGE


def test_list_and_due(capsys, tmp_path) -> None:
    db = str(tmp_path / "list.db")
    cli.main(
        [
            "predict",
            "--db",
            db,
            "--statement",
            "Backups are restored once per sprint.",
            "--confidence",
            "0.6",
            "--horizon",
            "2020-01-01",
        ]
    )
    capsys.readouterr()

    code = cli.main(["list", "--db", db, "--json"])
    listing = read_json(capsys)
    assert code == cli.EXIT_OK
    assert listing["total"] == 1
    assert listing["items"][0]["due"] is True

    code = cli.main(["due", "--db", db, "--json"])
    due = read_json(capsys)
    assert code == cli.EXIT_OK
    assert due["total"] == 1

    code = cli.main(["list", "--db", db])
    out = capsys.readouterr().out
    assert code == cli.EXIT_OK
    assert "Predictions (1 total)" in out
    assert "Showing 1-1 of 1." in out


def test_list_empty_state(capsys, tmp_path) -> None:
    code = cli.main(["list", "--db", str(tmp_path / "empty.db")])
    out = capsys.readouterr().out

    assert code == cli.EXIT_OK
    assert "No predictions are stored." in out

    code = cli.main(["due", "--db", str(tmp_path / "empty.db")])
    out = capsys.readouterr().out
    assert code == cli.EXIT_OK
    assert "No predictions are due." in out


def test_list_rejects_negative_limit(capsys, tmp_path) -> None:
    code = cli.main(["list", "--db", str(tmp_path / "neg.db"), "--limit", "-1"])
    assert code == cli.EXIT_USAGE


def test_brief_empty_state(capsys, tmp_path) -> None:
    code = cli.main(["brief", "--db", str(tmp_path / "brief.db")])
    out = capsys.readouterr().out

    assert code == cli.EXIT_OK
    assert "No resolved predictions are on record" in out


def test_report_empty_state(capsys, tmp_path) -> None:
    code = cli.main(["report", "--db", str(tmp_path / "report.db")])
    out = capsys.readouterr().out

    assert code == cli.EXIT_OK
    assert "Calibration report" in out
    assert "No resolved predictions are on record" in out


def test_policies_command(capsys, tmp_path) -> None:
    code = cli.main(["policies", "--json"])
    payload = read_json(capsys)

    assert code == cli.EXIT_OK
    assert len(payload["policies"]) == 3
    ids = {policy["policy_id"] for policy in payload["policies"]}
    assert ids == {"software_estimation", "advisory_decision", "research_analysis"}

    code = cli.main(["policies"])
    out = capsys.readouterr().out
    assert code == cli.EXIT_OK
    assert "Built-in policies (3)" in out
    assert "advisory_decision" in out


def test_anchor_export_and_verify(capsys, tmp_path) -> None:
    db = str(tmp_path / "anchor.db")
    seed_anchor_ledger(capsys, db)
    out_dir = tmp_path / "anchor-out"

    code = cli.main(["anchor", "export", "--db", db, "--out", str(out_dir), "--json"])
    exported = read_json(capsys)

    assert code == cli.EXIT_OK
    assert exported["event_count"] == 3
    assert exported["prediction_count"] == 2
    assert exported["verification_count"] == 1
    assert exported["head_hash"]
    assert (out_dir / "ledger.jsonl").is_file()
    anchor_file = out_dir / "anchor.json"
    assert anchor_file.is_file()

    code = cli.main(
        [
            "anchor",
            "verify",
            "--anchor",
            str(anchor_file),
            "--export",
            str(out_dir / "ledger.jsonl"),
            "--json",
        ]
    )
    verdict = read_json(capsys)

    assert code == cli.EXIT_OK
    assert verdict["ok"] is True
    assert verdict["errors"] == []
    assert verdict["event_count"] == 3
    assert verdict["head_hash"] == exported["head_hash"]

    code = cli.main(["anchor", "export", "--db", db, "--out", str(out_dir / "human")])
    out = capsys.readouterr().out
    assert code == cli.EXIT_OK
    assert "Anchor exported" in out
    assert "path" in out
    assert "events" in out
    assert "head hash" in out
    assert "anchor.json" in out

    code = cli.main(
        [
            "anchor",
            "verify",
            "--anchor",
            str(anchor_file),
            "--export",
            str(out_dir / "ledger.jsonl"),
        ]
    )
    out = capsys.readouterr().out
    assert code == cli.EXIT_OK
    assert "Anchor verify" in out
    assert "yes" in out


def test_anchor_verify_detects_tampering(capsys, tmp_path) -> None:
    db = str(tmp_path / "tamper.db")
    seed_anchor_ledger(capsys, db)
    out_dir = tmp_path / "tamper-out"
    assert cli.main(["anchor", "export", "--db", db, "--out", str(out_dir), "--json"]) == cli.EXIT_OK
    capsys.readouterr()
    export_file = out_dir / "ledger.jsonl"
    original = export_file.read_text(encoding="utf-8")
    tampered = original.replace("Anchor forecast 0", "Anchor forecast 9", 1)
    assert tampered != original
    export_file.write_text(tampered, encoding="utf-8", newline="\n")

    code = cli.main(
        [
            "anchor",
            "verify",
            "--anchor",
            str(out_dir / "anchor.json"),
            "--export",
            str(export_file),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    verdict = json.loads(captured.out)

    assert code == cli.EXIT_BLOCKED
    assert verdict["ok"] is False
    assert verdict["errors"]
    assert "anchor verification failed" in captured.err
    assert any(message in captured.err for message in verdict["errors"])


def test_anchor_export_of_an_empty_ledger(capsys, tmp_path) -> None:
    db = tmp_path / "empty-anchor.db"
    out_dir = tmp_path / "empty-anchor-out"

    code = cli.main(["anchor", "export", "--db", str(db), "--out", str(out_dir), "--json"])
    exported = read_json(capsys)

    assert code == cli.EXIT_OK
    assert exported["event_count"] == 0
    assert exported["prediction_count"] == 0
    assert exported["verification_count"] == 0
    assert exported["head_hash"] == "0" * 64

    code = cli.main(
        [
            "anchor",
            "verify",
            "--anchor",
            str(out_dir / "anchor.json"),
            "--export",
            str(out_dir / "ledger.jsonl"),
            "--json",
        ]
    )
    verdict = read_json(capsys)

    assert code == cli.EXIT_OK
    assert verdict["ok"] is True
    assert verdict["event_count"] == 0
    assert verdict["head_hash"] == "0" * 64


def test_anchor_requires_arguments(capsys, tmp_path) -> None:
    assert cli.main(["anchor"]) == cli.EXIT_USAGE
    assert "export or verify" in capsys.readouterr().err

    assert cli.main(["anchor", "export"]) == cli.EXIT_USAGE
    assert cli.main(["anchor", "verify"]) == cli.EXIT_USAGE


def test_anchor_without_the_ledger_api(capsys, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cli, "_anchor_api", lambda: (None, None))

    assert cli.main(["anchor", "export", "--out", str(tmp_path)]) == cli.EXIT_USAGE
    assert "anchor API is unavailable" in capsys.readouterr().err


def test_anchor_verify_runtime_error(capsys, tmp_path, monkeypatch) -> None:
    def boom(anchor_path, export_path):
        raise RuntimeError("simulated anchor failure")

    monkeypatch.setattr(cli, "_anchor_api", lambda: (lambda ledger, directory: {}, boom))

    code = cli.main(
        [
            "anchor",
            "verify",
            "--anchor",
            str(tmp_path / "a.json"),
            "--export",
            str(tmp_path / "b.jsonl"),
        ]
    )
    captured = capsys.readouterr()

    assert code == cli.EXIT_RUNTIME
    assert "simulated anchor failure" in captured.err


def test_demo_runs_offline(capsys) -> None:
    code = cli.main(["demo"])
    out = capsys.readouterr().out

    assert code == cli.EXIT_OK
    assert out.startswith("VerityGate demo (offline, temporary ledger)")
    for marker in ("gate", "rewrite", "registered", "verified", "ledger", "calibration", "brief"):
        assert marker in out
    assert "Done." in out


def test_serve_wires_uvicorn_factory(capsys, tmp_path, monkeypatch) -> None:
    calls: dict[str, object] = {}
    fake_uvicorn = types.ModuleType("uvicorn")

    def run(target: str, **kwargs: object) -> None:
        calls["target"] = target
        calls["kwargs"] = kwargs
        calls["db"] = os.environ.get("VERITYGATE_DB")

    fake_uvicorn.run = run  # type: ignore[attr-defined]
    fake_web = types.ModuleType("veritygate.web.app")
    fake_web.create_app = lambda db_path=None: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setitem(sys.modules, "veritygate.web.app", fake_web)
    monkeypatch.delenv("VERITYGATE_DB", raising=False)
    db = tmp_path / "serve.db"

    code = cli.main(
        ["serve", "--db", str(db), "--host", "0.0.0.0", "--port", "9123", "--log-level", "warning"]
    )

    assert code == cli.EXIT_OK
    assert calls["target"] == "veritygate.web.app:create_app"
    kwargs = calls["kwargs"]
    assert kwargs["factory"] is True
    assert kwargs["host"] == "0.0.0.0"
    assert kwargs["port"] == 9123
    assert kwargs["log_level"] == "warning"
    assert str(calls["db"]).endswith("serve.db")
    assert "VERITYGATE_DB" not in os.environ
    assert "Serving VerityGate" in capsys.readouterr().out


def test_serve_without_web_app_returns_runtime_error(capsys, tmp_path, monkeypatch) -> None:
    fake_uvicorn = types.ModuleType("uvicorn")
    fake_uvicorn.run = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    fake_web = types.ModuleType("veritygate.web.app")  # no create_app
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setitem(sys.modules, "veritygate.web.app", fake_web)

    code = cli.main(["serve", "--db", str(tmp_path / "bad-serve.db")])
    err = capsys.readouterr().err

    assert code == cli.EXIT_RUNTIME
    assert "create_app" in err


def test_db_option_before_and_after_the_command(capsys, tmp_path) -> None:
    db = str(tmp_path / "positions.db")
    statements = ["First prediction statement.", "Second prediction statement."]

    assert (
        cli.main(
            [
                "--db",
                db,
                "predict",
                "--statement",
                statements[0],
                "--confidence",
                "0.5",
            ]
        )
        == cli.EXIT_OK
    )
    assert (
        cli.main(
            [
                "predict",
                "--db",
                db,
                "--statement",
                statements[1],
                "--confidence",
                "0.5",
            ]
        )
        == cli.EXIT_OK
    )
    capsys.readouterr()

    code = cli.main(["list", "--db", db, "--json"])
    payload = read_json(capsys)
    assert code == cli.EXIT_OK
    assert payload["total"] == 2


def test_uses_veritygate_db_environment_variable(capsys, tmp_path, monkeypatch) -> None:
    db = tmp_path / "env.db"
    monkeypatch.setenv("VERITYGATE_DB", str(db))
    assert (
        cli.main(
            ["predict", "--statement", "Environment configured prediction.", "--confidence", "0.5"]
        )
        == cli.EXIT_OK
    )
    capsys.readouterr()
    assert db.exists()
