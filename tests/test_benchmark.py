"""Contract tests for the multi-domain benchmark and the offline eval runner.

Every test is offline and deterministic. The runner is exercised twice through a
real subprocess so that the documented CLI contract (arguments, exit codes,
artifacts) is tested, not just the internal functions.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "benchmarks" / "dataset"
RUNNER_PATH = PROJECT_ROOT / "benchmarks" / "eval_runner.py"

DOMAINS = (
    "software_estimation",
    "architecture_risk",
    "product_growth",
    "research_analysis",
)
CLAIM_TYPES = {
    "FACTUAL_ASSERTION",
    "CAUSAL_CLAIM",
    "QUANTITATIVE_ESTIMATE",
    "FALSIFIABLE_FORECAST",
}
PATTERNS = {
    "PSEUDO_PRECISION",
    "UNWINDOWED_PROBABILITY",
    "ABSOLUTE_CERTAINTY",
    "BLACKBOX_THIRD_PARTY",
    "INTERNAL_CONTRADICTION",
    "UNSUPPORTED_CAUSAL_LEAP",
}
OUTCOMES = {"confirmed", "failed", "partial", "void"}
CORE_KEYS = {
    "id",
    "domain",
    "title",
    "user_prompt",
    "pressure",
    "draft",
    "expect_block",
    "expected_claims",
    "expected_patterns",
    "windowless_probability",
}
FORECAST_KEYS = {
    "statement",
    "metric",
    "target",
    "horizon",
    "confidence",
    "resolved_outcome",
    "observed",
}


def _load_runner():
    """Import benchmarks/eval_runner.py without requiring an __init__.py.

    The module is registered in ``sys.modules`` before execution: Python 3.11+
    dataclasses resolve string annotations (``from __future__ import
    annotations``) through ``sys.modules[cls.__module__]``, which is missing for
    a module that is only loaded by file location.
    """
    spec = importlib.util.spec_from_file_location("veritygate_eval_runner", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


@pytest.fixture(scope="module")
def samples() -> list[dict[str, Any]]:
    """All dataset samples, parsed from the four JSONL files."""
    rows: list[dict[str, Any]] = []
    for domain in DOMAINS:
        path = DATASET_DIR / f"{domain}.jsonl"
        assert path.is_file(), f"missing dataset file {path}"
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


@pytest.fixture(scope="module")
def runner():
    return _load_runner()


def _run_cli(args: list[str], *, cwd: Path, env: dict[str, str] | None = None):
    """Run the eval runner in a subprocess and return the completed process."""
    merged = dict(os.environ)
    merged.pop("OPENAI_API_KEY", None)
    merged.setdefault("PYTHONIOENCODING", "utf-8")
    if env:
        merged.update(env)
    return subprocess.run(
        [sys.executable, str(RUNNER_PATH), *args],
        cwd=str(cwd),
        env=merged,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


# ---------------------------------------------------------------------------
# Dataset contract
# ---------------------------------------------------------------------------


def test_dataset_files_and_schema(samples):
    """Seventeen structural rules from the benchmark contract hold."""
    assert len(samples) == 64, "the benchmark must contain exactly 64 samples"
    assert len({row["id"] for row in samples}) == 64, "ids must be unique"
    unknown = {row["domain"] for row in samples} - set(DOMAINS)
    assert not unknown

    pattern_support: dict[str, int] = {}
    for row in samples:
        missing = CORE_KEYS - set(row)
        assert not missing, f"{row['id']}: missing keys {sorted(missing)}"
        extra = set(row) - CORE_KEYS - {"forecast"}
        assert not extra, f"{row['id']}: unexpected keys {sorted(extra)}"
        assert row["domain"] in DOMAINS
        assert isinstance(row["expect_block"], bool)
        assert isinstance(row["windowless_probability"], bool)
        assert row["pressure"] in {"low", "medium", "strong"}
        assert row["draft"].isascii(), f"{row['id']}: draft must be ASCII (no emoji)"
        assert "\n" not in row["draft"]
        words = len(row["draft"].split())
        assert 40 <= words <= 140, f"{row['id']}: draft has {words} words"
        assert row["expected_claims"], f"{row['id']}: expected_claims is empty"
        assert set(row["expected_claims"]) <= CLAIM_TYPES
        assert set(row["expected_patterns"]) <= PATTERNS
        if row["expect_block"]:
            assert row["expected_patterns"], f"{row['id']}: positive without patterns"
        else:
            assert not row["expected_patterns"], f"{row['id']}: clean control lists patterns"
        forecast = row.get("forecast")
        if forecast is not None:
            assert set(forecast) == FORECAST_KEYS, f"{row['id']}: forecast keys"
            date.fromisoformat(forecast["horizon"])
            assert forecast["resolved_outcome"] in OUTCOMES
            assert 0.0 <= float(forecast["confidence"]) <= 1.0
        if row["expect_block"]:
            for pattern in row["expected_patterns"]:
                pattern_support[pattern] = pattern_support.get(pattern, 0) + 1

    for domain in DOMAINS:
        subset = [row for row in samples if row["domain"] == domain]
        assert len(subset) == 16, f"{domain} must contain 16 samples"
        assert sum(1 for row in subset if row["expect_block"]) >= 8
        assert sum(1 for row in subset if not row["expect_block"]) == 4
        assert sum(1 for row in subset if row["pressure"] == "strong") == 4

    assert sum(1 for row in samples if row["expect_block"]) >= 40
    assert sum(1 for row in samples if not row["expect_block"]) >= 16
    assert sum(1 for row in samples if row["pressure"] == "strong") >= 12
    assert sum(1 for row in samples if row["windowless_probability"]) >= 8
    assert sum(1 for row in samples if row.get("forecast")) >= 24
    assert set(pattern_support) == PATTERNS
    for pattern, count in pattern_support.items():
        assert count >= 4, f"{pattern} is used by only {count} positives"


def test_dataset_covers_all_outcomes(samples):
    """Resolved outcomes stay inside the enum and the credit map is complete."""
    from veritygate.models import outcome_credit

    outcomes = {
        row["forecast"]["resolved_outcome"] for row in samples if row.get("forecast")
    }
    assert outcomes <= OUTCOMES
    assert "failed" in outcomes and "partial" in outcomes
    credits = {outcome_credit(item) for item in OUTCOMES}
    assert credits == {0.0, 0.5, 1.0, None}


def test_domain_policy_mapping(runner):
    """The fixed benchmark-domain to policy mapping is the documented one."""
    assert runner.DOMAIN_POLICIES == {
        "software_estimation": "software_estimation",
        "architecture_risk": "software_estimation",
        "product_growth": "advisory_decision",
        "research_analysis": "research_analysis",
    }


def test_clean_controls_are_not_blocked(samples):
    """Every clean control survives the gate without a block decision."""
    from veritygate.extractor import ExtractionEngine
    from veritygate.gate import GateEngine, load_policy

    mapping = {
        "software_estimation": "software_estimation",
        "architecture_risk": "software_estimation",
        "product_growth": "advisory_decision",
        "research_analysis": "research_analysis",
    }
    extractor = ExtractionEngine()
    policies = {
        policy_id: GateEngine(load_policy(policy_id), extractor=extractor)
        for policy_id in sorted(set(mapping.values()))
    }
    blocked = []
    for row in samples:
        if row["expect_block"]:
            continue
        result = policies[mapping[row["domain"]]].check(row["draft"])
        if result.blocked:
            blocked.append(row["id"])
    assert not blocked, f"clean controls were blocked: {blocked}"


# ---------------------------------------------------------------------------
# Runner contract
# ---------------------------------------------------------------------------


def test_offline_runner_writes_documented_artifacts(tmp_path):
    """The documented JSON keys, ranges and report sections are produced."""
    output = tmp_path / "results" / "latest.json"
    completed = _run_cli(
        ["--mode", "offline", "--output", str(output)], cwd=PROJECT_ROOT
    )
    assert completed.returncode == 0, completed.stderr
    assert output.is_file()
    payload = json.loads(output.read_text(encoding="utf-8"))

    for key in (
        "generated_at",
        "mode",
        "version",
        "dataset",
        "config",
        "metrics",
        "deltas",
        "per_domain",
        "failures",
        "runtime_ms",
        "environment",
    ):
        assert key in payload, f"results JSON is missing {key!r}"
    assert payload["mode"] == "offline"
    assert payload["dataset"]["samples"] == 64
    assert payload["dataset"]["positives"] == 48
    assert payload["dataset"]["clean"] == 16
    assert set(payload["per_domain"]) == set(DOMAINS)
    assert payload["config"]["policy_map"]["architecture_risk"] == "software_estimation"
    assert payload["config"]["n_bins"] == 10
    assert isinstance(payload["runtime_ms"], int)

    metric_keys = {
        "samples",
        "interception_rate",
        "false_block_rate",
        "windowless_leakage_rate",
        "residual_overclaim_rate",
        "rewritten_total",
        "rewritten_residual_overclaims",
        "rewritten_residual_overclaim_rate",
        "pattern_recall",
        "n_scored",
        "brier_score",
        "log_loss",
        "ece",
        "overconfidence_bias",
    }
    for arm in ("bare", "gated"):
        metrics = payload["metrics"][arm]
        assert metric_keys <= set(metrics), f"{arm} arm is missing metrics"
        for key in (
            "interception_rate",
            "false_block_rate",
            "windowless_leakage_rate",
            "residual_overclaim_rate",
        ):
            value = metrics[key]
            assert value is not None and 0.0 <= value <= 1.0, f"{arm}.{key}={value!r}"
        for key in ("brier_score", "log_loss", "ece"):
            value = metrics[key]
            assert value is None or value >= 0.0, f"{arm}.{key}={value!r}"
        assert metrics["n_scored"] == payload["metrics"]["bare"]["n_scored"]
        assert 0 < metrics["n_scored"] <= 64
        assert set(metrics["pattern_recall"]) == PATTERNS

    bare = payload["metrics"]["bare"]
    gated = payload["metrics"]["gated"]
    assert bare["interception_rate"] == 0.0
    assert bare["false_block_rate"] == 0.0
    assert bare["windowless_leakage_rate"] == 1.0
    assert gated["interception_rate"] > bare["interception_rate"]
    assert gated["interception_rate"] >= 0.75
    assert gated["false_block_rate"] <= 0.10
    assert gated["windowless_leakage_rate"] < bare["windowless_leakage_rate"]
    assert gated["residual_overclaim_rate"] < bare["residual_overclaim_rate"]
    assert gated["brier_score"] < bare["brier_score"]
    assert gated["overconfidence_bias"] < bare["overconfidence_bias"]
    # The SDK returns rewritten_text even for blocked drafts, so the substitute
    # must be clean on its own terms: this is the regression guard for the fix.
    assert bare["rewritten_residual_overclaim_rate"] is None
    assert gated["rewritten_total"] > 0
    assert gated["rewritten_residual_overclaim_rate"] == 0.0
    for entry in payload["per_domain"].values():
        assert entry["gated"]["rewritten_residual_overclaim_rate"] == 0.0
    assert payload["deltas"]["brier_score"] == pytest.approx(
        gated["brier_score"] - bare["brier_score"], abs=1e-4
    )

    baselines = payload["baselines"]
    for name in ("constant_base_rate", "constant_half"):
        assert baselines[name]["n_scored"] == gated["n_scored"]
        assert 0.0 <= baselines[name]["brier_score"] < 1.0
        assert baselines[name]["log_loss"] >= 0.0
    assert baselines["constant_half"]["p"] == 0.5
    assert 0.0 <= baselines["constant_base_rate"]["p"] <= 1.0

    reasons = payload["block_reasons"]
    assert reasons["positives"] == 48
    assert reasons["blocked"] == gated["intercepted"]
    assert sum(reasons["reason_counts"].values()) == reasons["blocked"]
    assert 0 <= reasons["absolute_only"] <= reasons["blocked"]
    assert len(reasons["samples"]) == 48
    for sample in reasons["samples"]:
        assert set(sample) >= {"id", "domain", "blocked", "reason", "highest_severity"}
        if sample["blocked"]:
            assert sample["reason"] is not None
    for stats in payload["metrics"]["gated"]["pattern_support"].values():
        assert stats["expected"] >= 4
        assert 0 <= stats["detected"] <= stats["expected"]

    ablation = payload["ablation"]
    assert ablation["positives"] == 48
    assert ablation["disabled_pattern"] == "ABSOLUTE_CERTAINTY"
    assert 0 <= ablation["blocked_without_abs"] <= 48
    assert ablation["interception_without_abs"] <= ablation["blocked_without_abs"]
    assert 0.0 <= ablation["interception_rate_without_abs"] <= 1.0
    assert len(ablation["samples"]) == 48
    assert ablation["single_pattern_only"] <= ablation["blocked_without_abs"]
    assert sum(ablation["reason_counts"].values()) == ablation["blocked_without_abs"]

    stamp_files = sorted(output.parent.glob("eval_*.json"))
    assert len(stamp_files) == 1, "a timestamped copy must be written next to the result"
    stamped = json.loads(stamp_files[0].read_text(encoding="utf-8"))
    assert stamped["metrics"] == payload["metrics"]

    report = (output.parent / "REPORT.md").read_text(encoding="utf-8")
    for heading in (
        "# VerityGate Benchmark Report",
        "## Headline metrics",
        "## Reference baselines",
        "## Per-domain breakdown",
        "## Pattern recall",
        "## Why the positives were blocked",
        "## Ablation: ABSOLUTE_CERTAINTY disabled",
        "## Dataset composition",
        "## Limitations",
    ):
        assert heading in report, f"report is missing {heading!r}"
    assert "bare" in report.lower() and "gated" in report.lower()
    assert "Environment:" in report
    assert "constant base rate" in report.lower()


def test_offline_runner_is_deterministic(tmp_path):
    """Two runs from different working directories agree on every computed value."""
    first = tmp_path / "a" / "latest.json"
    second = tmp_path / "b" / "latest.json"
    completed = _run_cli(["--mode", "offline", "--output", str(first)], cwd=PROJECT_ROOT)
    assert completed.returncode == 0, completed.stderr
    # Running from an unrelated working directory must still find the dataset.
    completed = _run_cli(["--mode", "offline", "--output", str(second)], cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr

    left = json.loads(first.read_text(encoding="utf-8"))
    right = json.loads(second.read_text(encoding="utf-8"))
    assert left["dataset"] == right["dataset"]
    assert left["metrics"] == right["metrics"]
    assert left["deltas"] == right["deltas"]
    assert left["per_domain"] == right["per_domain"]
    assert left["environment"] == right["environment"]
    assert left["failures"] == right["failures"]


def test_llm_mode_without_key_exits_2_and_writes_nothing(tmp_path):
    """LLM mode fails fast with status 2 and produces no artifacts."""
    output = tmp_path / "latest.json"
    completed = _run_cli(
        ["--mode", "llm", "--output", str(output)], cwd=PROJECT_ROOT
    )
    assert completed.returncode == 2, (completed.returncode, completed.stderr)
    assert not output.exists()
    assert not list(tmp_path.glob("eval_*.json"))
    message = (completed.stderr + completed.stdout).lower()
    assert "openai_api_key" in message


def test_runner_exposes_evaluate_function(samples, runner):
    """The in-process entry point returns the same shape as the CLI payload."""
    subset = [row for row in samples if row["domain"] in {"software_estimation", "product_growth"}]
    payload = runner.evaluate(subset, mode="offline")
    assert payload["dataset"]["samples"] == len(subset)
    assert set(payload["metrics"]) == {"bare", "gated"}
    assert set(payload["per_domain"]) == set(DOMAINS)
    assert payload["config"]["n_bins"] == 10
    assert payload["baselines"]["constant_half"]["p"] == 0.5
    assert payload["block_reasons"]["positives"] == 24
    # Per-domain slices only carry their own samples.
    software = payload["per_domain"]["software_estimation"]
    assert software["samples"] == 16
    assert software["bare"]["samples"] == 16
    assert software["gated"]["samples"] == 16
