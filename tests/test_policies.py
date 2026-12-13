"""Tests for the YAML/JSON/dict policy loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from veritygate.errors import PolicyError
from veritygate.gate import (
    PatternRule,
    Policy,
    builtin_policy_ids,
    list_builtin_policies,
    load_policy,
)
from veritygate.models import OverclaimPattern, Severity

YAML_DOCUMENT = """\
schema_version: 1
policy_id: custom_policy
name: Custom Policy
description: Test policy document.
domain: general
mode: advisory
block_at: medium
confidence_cap: 0.7
max_rewrite_iterations: 1
patterns:
  ABSOLUTE_CERTAINTY: { enabled: true, severity: high, action: block }
  PSEUDO_PRECISION: { enabled: false }
confidence_adjustments:
  ABSOLUTE_CERTAINTY: { cap: 0.4 }
  PSEUDO_PRECISION: { multiplier: 0.5 }
rewrite:
  round_false_precision: false
  add_timeframe_note: false
  add_evidence_note: false
  max_note_length: 40
"""


def _json_document() -> dict:
    return {
        "schema_version": 1,
        "policy_id": "json_policy",
        "name": "JSON Policy",
        "description": "Loaded from JSON.",
        "domain": "research_analysis",
        "mode": "enforce",
        "block_at": "critical",
        "confidence_cap": 0.9,
        "max_rewrite_iterations": 3,
        "patterns": {
            "UNWINDOWED_PROBABILITY": {
                "enabled": True,
                "severity": "high",
                "action": "rewrite",
            }
        },
        "confidence_adjustments": {"UNWINDOWED_PROBABILITY": {"cap": 0.6}},
        "rewrite": {"add_timeframe_note": True, "max_note_length": 100},
    }


def test_builtin_policy_ids() -> None:
    assert builtin_policy_ids() == [
        "software_estimation",
        "advisory_decision",
        "research_analysis",
    ]


def test_list_builtin_policies() -> None:
    policies = list_builtin_policies()
    assert [policy.policy_id for policy in policies] == builtin_policy_ids()
    by_id = {policy.policy_id: policy for policy in policies}
    assert by_id["software_estimation"].confidence_cap == pytest.approx(0.85)
    assert by_id["advisory_decision"].confidence_cap == pytest.approx(0.80)
    assert by_id["research_analysis"].confidence_cap == pytest.approx(0.90)
    for policy in policies:
        assert isinstance(policy, Policy)
        assert policy.mode == "enforce"
        assert len(policy.rules) == len(OverclaimPattern)
        assert policy.source == policy.policy_id
        assert policy.block_at in {Severity.HIGH, Severity.CRITICAL}


def test_builtin_policy_actions_match_contract() -> None:
    advisory = load_policy("advisory_decision")
    assert advisory.block_at is Severity.HIGH
    assert advisory.rule_for(OverclaimPattern.ABSOLUTE_CERTAINTY).action == "block"
    assert advisory.rule_for(OverclaimPattern.ABSOLUTE_CERTAINTY).severity is Severity.CRITICAL
    assert advisory.rule_for(OverclaimPattern.PSEUDO_PRECISION).action == "rewrite"
    assert advisory.confidence_adjustments[OverclaimPattern.ABSOLUTE_CERTAINTY]["cap"] == pytest.approx(0.6)
    assert advisory.rewrite["max_note_length"] == 220

    research = load_policy("research_analysis")
    assert research.block_at is Severity.CRITICAL
    assert research.rule_for(OverclaimPattern.UNSUPPORTED_CAUSAL_LEAP).severity is Severity.MEDIUM
    assert research.rule_for(OverclaimPattern.UNWINDOWED_PROBABILITY).action == "rewrite"


def test_load_policy_from_yaml_path(tmp_path: Path) -> None:
    path = tmp_path / "custom.yaml"
    path.write_text(YAML_DOCUMENT, encoding="utf-8")
    policy = load_policy(path)
    assert policy.policy_id == "custom_policy"
    assert policy.mode == "advisory"
    assert policy.block_at is Severity.MEDIUM
    assert policy.confidence_cap == pytest.approx(0.7)
    assert policy.max_rewrite_iterations == 1
    assert len(policy.rules) == 2
    assert policy.rule_for(OverclaimPattern.ABSOLUTE_CERTAINTY).action == "block"
    assert policy.rule_for(OverclaimPattern.PSEUDO_PRECISION).enabled is False
    assert policy.confidence_adjustments[OverclaimPattern.PSEUDO_PRECISION]["multiplier"] == pytest.approx(0.5)
    assert policy.rewrite == {
        "round_false_precision": False,
        "add_timeframe_note": False,
        "add_evidence_note": False,
        "max_note_length": 40,
    }
    assert policy.source is not None and policy.source.endswith("custom.yaml")


def test_load_policy_from_yaml_string_path(tmp_path: Path) -> None:
    path = tmp_path / "custom.yaml"
    path.write_text(YAML_DOCUMENT, encoding="utf-8")
    policy = load_policy(str(path))
    assert policy.policy_id == "custom_policy"


def test_load_policy_from_json_path(tmp_path: Path) -> None:
    path = tmp_path / "custom.json"
    path.write_text(json.dumps(_json_document()), encoding="utf-8")
    policy = load_policy(path)
    assert policy.policy_id == "json_policy"
    assert policy.domain == "research_analysis"
    assert policy.max_rewrite_iterations == 3
    assert policy.rule_for(OverclaimPattern.UNWINDOWED_PROBABILITY).action == "rewrite"
    assert policy.rewrite["add_timeframe_note"] is True
    assert policy.rewrite["add_evidence_note"] is True


def test_load_policy_from_mapping() -> None:
    policy = load_policy(_json_document())
    assert policy.policy_id == "json_policy"
    assert policy.source is None
    assert policy.to_dict()["policy_id"] == "json_policy"


def test_mapping_defaults() -> None:
    policy = load_policy({"policy_id": "minimal"})
    assert policy.mode == "enforce"
    assert policy.block_at is Severity.HIGH
    assert policy.confidence_cap == pytest.approx(0.85)
    assert policy.max_rewrite_iterations == 2
    assert policy.rules == {}
    default_rule = policy.rule_for(OverclaimPattern.PSEUDO_PRECISION)
    assert default_rule == PatternRule(pattern=OverclaimPattern.PSEUDO_PRECISION)
    assert policy.rewrite["round_false_precision"] is True
    assert policy.rewrite["max_note_length"] == 220


def test_boolean_rule_shorthand() -> None:
    policy = load_policy(
        {"policy_id": "shorthand", "patterns": {"PSEUDO_PRECISION": False}}
    )
    rule = policy.rule_for(OverclaimPattern.PSEUDO_PRECISION)
    assert rule.enabled is False
    assert rule.action == "rewrite"


def test_unknown_policy_id_raises() -> None:
    with pytest.raises(PolicyError, match="unknown policy"):
        load_policy("does_not_exist")


def test_missing_policy_file_raises(tmp_path: Path) -> None:
    with pytest.raises(PolicyError, match="not found"):
        load_policy(tmp_path / "missing.yaml")


def test_unknown_pattern_name_raises() -> None:
    with pytest.raises(PolicyError, match="unknown overclaim pattern"):
        load_policy(
            {
                "policy_id": "bad_patterns",
                "patterns": {"TOTALLY_MADE_UP": {"enabled": True}},
            }
        )


def test_unknown_pattern_in_yaml_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        "policy_id: bad\npatterns:\n  NOT_A_PATTERN: { enabled: true }\n",
        encoding="utf-8",
    )
    with pytest.raises(PolicyError, match="unknown overclaim pattern"):
        load_policy(path)


@pytest.mark.parametrize(
    "document",
    [
        {"policy_id": "bad_mode", "mode": "silent"},
        {"policy_id": "bad_block", "block_at": "severe"},
        {"policy_id": "bad_cap", "confidence_cap": 1.5},
        {"policy_id": "bad_iterations", "max_rewrite_iterations": -1},
        {"policy_id": "bad_schema", "schema_version": 2},
        {"policy_id": "bad_action", "patterns": {"PSEUDO_PRECISION": {"action": "explode"}}},
        {"policy_id": "bad_severity", "patterns": {"PSEUDO_PRECISION": {"severity": "severe"}}},
        {"policy_id": "bad_enabled", "patterns": {"PSEUDO_PRECISION": {"enabled": "yes"}}},
        {"policy_id": "bad_adjustment", "confidence_adjustments": {"PSEUDO_PRECISION": {"cap": 2}}},
        {"policy_id": "bad_multiplier", "confidence_adjustments": {"PSEUDO_PRECISION": {"multiplier": -1}}},
        {"policy_id": "bad_rewrite", "rewrite": {"round_false_precision": "yes"}},
        {"policy_id": "bad_note", "rewrite": {"max_note_length": -2}},
    ],
)
def test_invalid_documents_raise(document: dict) -> None:
    with pytest.raises(PolicyError):
        load_policy(document)


def test_malformed_yaml_raises(tmp_path: Path) -> None:
    path = tmp_path / "malformed.yaml"
    path.write_text("patterns: [unclosed\n", encoding="utf-8")
    with pytest.raises(PolicyError, match="cannot parse"):
        load_policy(path)


def test_malformed_json_raises(tmp_path: Path) -> None:
    path = tmp_path / "malformed.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(PolicyError, match="cannot parse"):
        load_policy(path)


def test_non_mapping_document_raises(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- one\n- two\n", encoding="utf-8")
    with pytest.raises(PolicyError, match="must contain a mapping"):
        load_policy(path)


def test_policy_to_dict_round_trip() -> None:
    policy = load_policy("advisory_decision")
    document = policy.to_dict()
    assert document["policy_id"] == "advisory_decision"
    assert document["mode"] == "enforce"
    assert document["block_at"] == "high"
    assert document["confidence_cap"] == pytest.approx(0.8)
    assert set(document["patterns"]) == {pattern.value for pattern in OverclaimPattern}
    assert document["patterns"]["ABSOLUTE_CERTAINTY"] == {
        "enabled": True,
        "severity": "critical",
        "action": "block",
    }
    assert document["confidence_adjustments"]["ABSOLUTE_CERTAINTY"] == {"cap": 0.6}
    assert document["rewrite"]["max_note_length"] == 220
    assert document["source"] == "advisory_decision"
