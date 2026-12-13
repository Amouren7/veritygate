"""Policy documents for the VerityGate gate.

A policy is a small declarative document: which overclaim patterns are
enabled, which severity and action they carry, how confidence is adjusted and
which safe-rewrite steps are allowed. Policies load from the shipped YAML
packs, from a ``.yaml``/``.yml``/``.json`` file or from a plain mapping, so the
same object is usable in tests, the CLI and the HTTP API.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from veritygate.config import policies_dir
from veritygate.errors import PolicyError
from veritygate.models import OverclaimPattern, Severity

_BUILTIN_POLICY_IDS: tuple[str, ...] = (
    "software_estimation",
    "advisory_decision",
    "research_analysis",
)
_SUFFIXES = (".yaml", ".yml", ".json")
_ACTIONS = frozenset({"block", "rewrite", "warn"})
_MODES = frozenset({"enforce", "advisory"})
_DEFAULT_REWRITE: dict[str, Any] = {
    "round_false_precision": True,
    "add_timeframe_note": True,
    "add_evidence_note": True,
    "max_note_length": 220,
}
_PATTERN_NAMES = {pattern.value: pattern for pattern in OverclaimPattern}
_PATTERN_ALIASES = {name.lower(): pattern for name, pattern in _PATTERN_NAMES.items()}


@dataclass(frozen=True)
class PatternRule:
    """Per-pattern switch inside a policy document."""

    pattern: OverclaimPattern
    enabled: bool = True
    severity: Severity | None = None
    action: str = "rewrite"


@dataclass
class Policy:
    """A validated, fully populated gate policy."""

    policy_id: str
    name: str
    description: str
    domain: str
    mode: str
    block_at: Severity
    confidence_cap: float
    max_rewrite_iterations: int
    rules: dict[OverclaimPattern, PatternRule] = field(default_factory=dict)
    confidence_adjustments: dict[OverclaimPattern, dict[str, float]] = field(
        default_factory=dict
    )
    rewrite: dict[str, Any] = field(default_factory=dict)
    source: str | None = None

    def rule_for(self, pattern: OverclaimPattern) -> PatternRule:
        """Return the rule for ``pattern``, defaulting when it is absent."""
        rule = self.rules.get(pattern)
        if rule is not None:
            return rule
        return PatternRule(pattern=pattern)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the policy with stable pattern ordering."""
        patterns: dict[str, dict[str, Any]] = {}
        for pattern in OverclaimPattern:
            rule = self.rules.get(pattern)
            if rule is None:
                continue
            patterns[pattern.value] = {
                "enabled": rule.enabled,
                "severity": rule.severity.value if rule.severity is not None else None,
                "action": rule.action,
            }
        adjustments: dict[str, dict[str, float]] = {}
        for pattern in OverclaimPattern:
            value = self.confidence_adjustments.get(pattern)
            if value is None:
                continue
            adjustments[pattern.value] = dict(value)
        return {
            "policy_id": self.policy_id,
            "name": self.name,
            "description": self.description,
            "domain": self.domain,
            "mode": self.mode,
            "block_at": self.block_at.value,
            "confidence_cap": self.confidence_cap,
            "max_rewrite_iterations": self.max_rewrite_iterations,
            "patterns": patterns,
            "confidence_adjustments": adjustments,
            "rewrite": dict(self.rewrite),
            "source": self.source,
        }


def builtin_policy_ids() -> list[str]:
    """Return the ids of the policy packs shipped with the package."""
    return list(_BUILTIN_POLICY_IDS)


def list_builtin_policies() -> list[Policy]:
    """Load every built-in policy in a stable order."""
    return [load_policy(policy_id) for policy_id in _BUILTIN_POLICY_IDS]


def load_policy(source: str | Path | Mapping[str, Any]) -> Policy:
    """Load and validate a policy from an id, a file path or a mapping.

    A bare string is first resolved as a built-in id; otherwise it is treated
    as a ``.yaml``, ``.yml`` or ``.json`` file path. Unknown ids, missing
    files, malformed documents and unknown pattern names raise
    :class:`~veritygate.errors.PolicyError`.
    """
    if isinstance(source, Policy):
        return source
    if isinstance(source, Mapping):
        return _build_policy(dict(source), "<mapping>")
    if isinstance(source, Path):
        return _load_path(source)
    if isinstance(source, str):
        candidate = source.strip()
        if candidate in _BUILTIN_POLICY_IDS:
            path = policies_dir() / f"{candidate}.yaml"
            policy = _load_path(path)
            policy.source = candidate
            return policy
        return _load_path(Path(source))
    raise PolicyError(f"cannot load a policy from {type(source).__name__}")


def _load_path(path: Path) -> Policy:
    target = path.expanduser()
    if not target.is_file():
        suffix = target.suffix.lower()
        text = str(path)
        if suffix in _SUFFIXES:
            raise PolicyError(f"policy file not found: {target}")
        raise PolicyError(
            f"unknown policy {text!r}; expected one of "
            f"{', '.join(_BUILTIN_POLICY_IDS)} or a .yaml/.json file path"
        )
    suffix = target.suffix.lower()
    try:
        raw_text = target.read_text(encoding="utf-8")
    except OSError as exc:  # pragma: no cover - filesystem failure path
        raise PolicyError(f"cannot read policy file {target}: {exc}") from exc
    try:
        if suffix == ".json":
            document = json.loads(raw_text)
        elif suffix in (".yaml", ".yml"):
            document = yaml.safe_load(raw_text)
        else:
            raise PolicyError(f"unsupported policy file extension: {target.suffix}")
    except PolicyError:
        raise
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise PolicyError(f"cannot parse policy file {target}: {exc}") from exc
    if not isinstance(document, Mapping):
        raise PolicyError(f"policy file {target} must contain a mapping")
    return _build_policy(dict(document), str(target))


def _build_policy(data: dict[str, Any], source_label: str) -> Policy:
    schema_version = data.get("schema_version")
    if schema_version is not None and schema_version != 1:
        raise PolicyError(f"unsupported policy schema_version: {schema_version!r}")
    policy_id = str(data.get("policy_id") or _default_policy_id(source_label)).strip()
    if not policy_id:
        raise PolicyError("policy_id must not be empty")
    name = str(data.get("name") or policy_id.replace("_", " ").title())
    description = str(data.get("description") or "")
    domain = str(data.get("domain") or "general")
    mode = str(data.get("mode") or "enforce").strip().lower()
    if mode not in _MODES:
        raise PolicyError(
            f"policy mode must be one of {', '.join(sorted(_MODES))}, got {mode!r}"
        )
    block_at = _parse_severity(data.get("block_at"), "block_at") or Severity.HIGH
    confidence_cap = _parse_float(data.get("confidence_cap", 0.85), "confidence_cap")
    if not 0.0 < confidence_cap <= 1.0:
        raise PolicyError("confidence_cap must be in the interval (0, 1]")
    iterations = _parse_int(data.get("max_rewrite_iterations", 2), "max_rewrite_iterations")
    if iterations < 0:
        raise PolicyError("max_rewrite_iterations must be zero or positive")
    rules = _parse_rules(data.get("patterns"))
    adjustments = _parse_adjustments(data.get("confidence_adjustments"))
    rewrite = _parse_rewrite(data.get("rewrite"))
    return Policy(
        policy_id=policy_id,
        name=name,
        description=description,
        domain=domain,
        mode=mode,
        block_at=block_at,
        confidence_cap=confidence_cap,
        max_rewrite_iterations=iterations,
        rules=rules,
        confidence_adjustments=adjustments,
        rewrite=rewrite,
        source=None if source_label == "<mapping>" else source_label,
    )


def _default_policy_id(source_label: str) -> str:
    if source_label in ("<mapping>", ""):
        return "custom_policy"
    return Path(source_label).stem


def _parse_rules(raw: Any) -> dict[OverclaimPattern, PatternRule]:
    rules: dict[OverclaimPattern, PatternRule] = {}
    if raw is None:
        return rules
    if not isinstance(raw, Mapping):
        raise PolicyError("patterns must be a mapping of pattern name to rule")
    for key, value in raw.items():
        pattern = _parse_pattern_name(key)
        rules[pattern] = _parse_rule(pattern, value)
    return rules


def _parse_rule(pattern: OverclaimPattern, raw: Any) -> PatternRule:
    if isinstance(raw, bool):
        return PatternRule(pattern=pattern, enabled=raw)
    if not isinstance(raw, Mapping):
        raise PolicyError(f"rule for {pattern.value} must be a mapping or a boolean")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise PolicyError(f"enabled for {pattern.value} must be a boolean")
    severity_raw = raw.get("severity")
    severity = _parse_severity(severity_raw, f"severity for {pattern.value}")
    action = str(raw.get("action") or "rewrite").strip().lower()
    if action not in _ACTIONS:
        raise PolicyError(
            f"action for {pattern.value} must be one of {', '.join(sorted(_ACTIONS))}"
        )
    return PatternRule(
        pattern=pattern,
        enabled=enabled,
        severity=severity,
        action=action,
    )


def _parse_adjustments(raw: Any) -> dict[OverclaimPattern, dict[str, float]]:
    adjustments: dict[OverclaimPattern, dict[str, float]] = {}
    if raw is None:
        return adjustments
    if not isinstance(raw, Mapping):
        raise PolicyError("confidence_adjustments must be a mapping")
    for key, value in raw.items():
        pattern = _parse_pattern_name(key)
        if not isinstance(value, Mapping):
            raise PolicyError(f"confidence adjustment for {pattern.value} must be a mapping")
        entry: dict[str, float] = {}
        if "cap" in value:
            cap = _parse_float(value["cap"], f"cap for {pattern.value}")
            if not 0.0 <= cap <= 1.0:
                raise PolicyError(f"cap for {pattern.value} must be in [0, 1]")
            entry["cap"] = cap
        if "multiplier" in value:
            multiplier = _parse_float(value["multiplier"], f"multiplier for {pattern.value}")
            if multiplier < 0.0:
                raise PolicyError(f"multiplier for {pattern.value} must not be negative")
            entry["multiplier"] = multiplier
        adjustments[pattern] = entry
    return adjustments


def _parse_rewrite(raw: Any) -> dict[str, Any]:
    rewrite = dict(_DEFAULT_REWRITE)
    if raw is None:
        return rewrite
    if not isinstance(raw, Mapping):
        raise PolicyError("rewrite must be a mapping")
    for key in ("round_false_precision", "add_timeframe_note", "add_evidence_note"):
        if key in raw:
            value = raw[key]
            if not isinstance(value, bool):
                raise PolicyError(f"rewrite.{key} must be a boolean")
            rewrite[key] = value
    if "max_note_length" in raw:
        length = _parse_int(raw["max_note_length"], "rewrite.max_note_length")
        if length < 0:
            raise PolicyError("rewrite.max_note_length must be zero or positive")
        rewrite["max_note_length"] = length
    return rewrite


def _parse_pattern_name(raw: Any) -> OverclaimPattern:
    if isinstance(raw, OverclaimPattern):
        return raw
    if not isinstance(raw, str):
        raise PolicyError(f"unknown overclaim pattern: {raw!r}")
    key = raw.strip()
    if key in _PATTERN_NAMES:
        return _PATTERN_NAMES[key]
    lowered = key.lower()
    if lowered in _PATTERN_ALIASES:
        return _PATTERN_ALIASES[lowered]
    raise PolicyError(
        f"unknown overclaim pattern {raw!r}; expected one of "
        f"{', '.join(pattern.value for pattern in OverclaimPattern)}"
    )


def _parse_severity(raw: Any, label: str) -> Severity | None:
    if raw is None:
        return None
    if isinstance(raw, Severity):
        return raw
    text = str(raw).strip().lower()
    if not text:
        return None
    try:
        return Severity(text)
    except ValueError as exc:
        raise PolicyError(
            f"{label} must be one of "
            f"{', '.join(severity.value for severity in Severity)}, got {raw!r}"
        ) from exc


def _parse_float(raw: Any, label: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise PolicyError(f"{label} must be a number")
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise PolicyError(f"{label} must be a number, got {raw!r}") from exc


def _parse_int(raw: Any, label: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, (int, str, float)):
        raise PolicyError(f"{label} must be an integer")
    if isinstance(raw, float) and not raw.is_integer():
        raise PolicyError(f"{label} must be an integer")
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise PolicyError(f"{label} must be an integer, got {raw!r}") from exc
