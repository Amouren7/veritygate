"""VerityGate gate layer.

Public surface:

* :class:`Policy` and :class:`PatternRule` - validated policy documents.
* :func:`load_policy`, :func:`list_builtin_policies`,
  :func:`builtin_policy_ids` - policy loading and discovery.
* :class:`GateEngine` - analyse a draft, decide ``blocked`` and optionally
  rewrite it.
* :func:`adjust_confidence` - per-claim confidence adjustment.
* :class:`Rewriter` - the deterministic safe rewriter.

The default policy id comes from :mod:`veritygate.config` so the CLI, SDK, web
server and MCP server all agree on ``advisory_decision``.
"""

from __future__ import annotations

from veritygate.config import DEFAULT_POLICY
from veritygate.gate.engine import GateEngine, adjust_confidence
from veritygate.gate.policy import (
    PatternRule,
    Policy,
    builtin_policy_ids,
    list_builtin_policies,
    load_policy,
)
from veritygate.gate.rewriter import Rewriter

__all__ = [
    "DEFAULT_POLICY",
    "GateEngine",
    "PatternRule",
    "Policy",
    "Rewriter",
    "adjust_confidence",
    "builtin_policy_ids",
    "list_builtin_policies",
    "load_policy",
]
