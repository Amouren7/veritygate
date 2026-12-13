"""Standard MCP server exposing VerityGate over stdio.

The transport is newline-delimited JSON-RPC 2.0: one request object per line on
stdin, one response object per line on stdout. The implementation depends only
on the Python standard library and the VerityGate SDK, so no MCP client package
is required. :class:`MCPServer` keeps a pure :meth:`MCPServer.handle` method so
the protocol behaviour can be tested without spawning a process, while
:func:`main` wires the same object to the real streams.

Tools:

* ``verity_check_draft`` -- run a draft through the overclaim gate.
* ``verity_register_prediction`` -- record a falsifiable prediction.
* ``verity_verify_prediction`` -- resolve a stored prediction.
* ``verity_get_calibration_brief`` -- calibration brief plus the full report.

Malformed JSON is answered with JSON-RPC ``-32700``; an unknown tool name with
``-32602``; a failure inside a known tool with a normal tool result carrying
``isError: true``. Notifications are never answered.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections.abc import Mapping
from typing import Any, Sequence, TextIO

from veritygate import __version__
from veritygate.config import DEFAULT_POLICY
from veritygate.models import Outcome
from veritygate.sdk import VerityGate

JSONRPC_VERSION = "2.0"
PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2024-10-07")

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

SERVER_NAME = "veritygate"
SERVER_INSTRUCTIONS = (
    "Run agent drafts through verity_check_draft before publishing them. "
    "Register measurable forecasts with verity_register_prediction, resolve "
    "them with verity_verify_prediction, then read verity_get_calibration_brief "
    "to see whether stated confidence matches observed outcomes."
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "verity_check_draft",
        "description": (
            "Run an agent draft through the overclaim gate. Returns the "
            "extracted claims, detected violations with spans, the risk score, "
            "the blocked flag, adjusted forecast confidences and, with "
            "rewrite=true, a safe substitute draft."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Draft text to check.",
                },
                "policy": {
                    "type": "string",
                    "description": (
                        "Built-in policy id or policy file path. Defaults to "
                        "{0}.".format(DEFAULT_POLICY)
                    ),
                },
                "rewrite": {
                    "type": "boolean",
                    "description": "Return a safe rewrite when findings exist.",
                },
                "agent_id": {
                    "type": "string",
                    "description": (
                        "Agent identity; when supplied, the calibration brief "
                        "for that agent is injected into the result."
                    ),
                },
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "verity_register_prediction",
        "description": (
            "Record a falsifiable prediction in the append-only ledger and "
            "return the stored record with its prediction_id, hash chain links "
            "and derived status."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "statement": {
                    "type": "string",
                    "description": "The prediction as a resolvable statement.",
                },
                "confidence": {
                    "type": "number",
                    "description": "Stated probability between 0 and 1.",
                    "minimum": 0,
                    "maximum": 1,
                },
                "horizon": {
                    "type": "string",
                    "description": "Resolution date as YYYY-MM-DD, or empty.",
                },
                "domain": {
                    "type": "string",
                    "description": "Domain label, for example software_estimation.",
                },
                "agent_id": {
                    "type": "string",
                    "description": "Agent identity that owns the prediction.",
                },
                "metric": {
                    "type": "string",
                    "description": "Metric keyword the prediction is scored on.",
                },
                "target": {
                    "type": "string",
                    "description": "Subject the prediction is about.",
                },
                "evidence_refs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Evidence references supporting the forecast.",
                },
            },
            "required": ["statement", "confidence"],
            "additionalProperties": False,
        },
    },
    {
        "name": "verity_verify_prediction",
        "description": (
            "Resolve a stored prediction with an observed outcome. Returns the "
            "updated record, the outcome credit used by the calibration layer "
            "and the append-only verification event."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prediction_id": {
                    "type": "string",
                    "description": "Identifier returned by verity_register_prediction.",
                },
                "outcome": {
                    "type": "string",
                    "enum": [item.value for item in Outcome],
                    "description": "Observed outcome.",
                },
                "observed": {
                    "type": "string",
                    "description": "What was actually observed.",
                },
                "note": {
                    "type": "string",
                    "description": "Free-form note stored with the verification.",
                },
            },
            "required": ["prediction_id", "outcome"],
            "additionalProperties": False,
        },
    },
    {
        "name": "verity_get_calibration_brief",
        "description": (
            "Return the calibration brief for an agent together with the full "
            "report (Brier score, ECE, log loss, overconfidence gap and "
            "reliability bins)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent_id": {
                    "type": "string",
                    "description": "Agent identity; omit to score every agent.",
                },
                "days": {
                    "type": "integer",
                    "description": (
                        "Look-back window in days (minimum 1, default 30)."
                    ),
                    "minimum": 1,
                    "default": 30,
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
]

_TOOL_NAMES = tuple(tool["name"] for tool in TOOLS)


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    """Build one JSON-RPC error response."""
    return {
        "jsonrpc": JSONRPC_VERSION,
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def _result(request_id: Any, result: Any) -> dict[str, Any]:
    """Build one JSON-RPC success response."""
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}


def _required_str(arguments: Mapping[str, Any], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing required string argument: {0}".format(key))
    return value


def _optional_str(arguments: Mapping[str, Any], key: str) -> str | None:
    value = arguments.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("argument {0} must be a string".format(key))
    return value


def _optional_bool(arguments: Mapping[str, Any], key: str, default: bool = False) -> bool:
    value = arguments.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    raise ValueError("argument {0} must be a boolean".format(key))


def _required_number(arguments: Mapping[str, Any], key: str) -> float:
    value = arguments.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("missing required numeric argument: {0}".format(key))
    return float(value)


def _optional_int(arguments: Mapping[str, Any], key: str, default: int) -> int:
    value = arguments.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("argument {0} must be a whole number".format(key))
    return int(value)


def _optional_str_list(arguments: Mapping[str, Any], key: str) -> list[str] | None:
    value = arguments.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    if not isinstance(value, (list, tuple)):
        raise ValueError("argument {0} must be an array of strings".format(key))
    collected: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError("argument {0} must be an array of strings".format(key))
        collected.append(item)
    return collected


class MCPServer:
    """JSON-RPC 2.0 MCP server for VerityGate.

    ``handle`` is pure: it takes one parsed request (or the raw line) and
    returns the response object, or ``None`` for a notification. ``run`` pumps
    the same method over a pair of text streams.
    """

    def __init__(
        self,
        *,
        db: Any = None,
        policy: Any = DEFAULT_POLICY,
        gate: Any = None,
    ) -> None:
        self._db = db
        self._policy = policy
        self._gate = gate if gate is not None else VerityGate(db=db, policy=policy)
        self._gates: dict[str, Any] = {}
        self._handlers = {
            "verity_check_draft": self._tool_check_draft,
            "verity_register_prediction": self._tool_register_prediction,
            "verity_verify_prediction": self._tool_verify_prediction,
            "verity_get_calibration_brief": self._tool_calibration_brief,
        }

    # -- gate selection -----------------------------------------------------

    def _gate_for(self, policy: Any) -> Any:
        """Return a gate for ``policy``, sharing this server's ledger."""
        source = policy if policy else self._policy
        key = str(source)
        if key == str(self._policy):
            return self._gate
        existing = self._gates.get(key)
        if existing is not None:
            return existing
        shared = getattr(self._gate, "ledger", None)
        if shared is not None:
            gate = VerityGate(ledger=shared, policy=source)
        else:  # pragma: no cover - only for injected test doubles
            gate = VerityGate(self._db, policy=source)
        self._gates[key] = gate
        return gate

    # -- tool implementations ----------------------------------------------

    def _tool_check_draft(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        text = _required_str(arguments, "text")
        policy = _optional_str(arguments, "policy")
        agent_id = _optional_str(arguments, "agent_id")
        rewrite = _optional_bool(arguments, "rewrite", False)
        gate = self._gate_for(policy)
        result = gate.check(
            text,
            rewrite=rewrite,
            agent_id=agent_id,
            inject_feedback=bool(agent_id),
        )
        return result.to_dict()

    def _tool_register_prediction(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        statement = _required_str(arguments, "statement")
        confidence = _required_number(arguments, "confidence")
        return self._gate.predict(
            statement,
            confidence=confidence,
            horizon=_optional_str(arguments, "horizon") or "",
            domain=_optional_str(arguments, "domain") or "general",
            agent_id=_optional_str(arguments, "agent_id") or "default",
            metric=_optional_str(arguments, "metric") or "",
            target=_optional_str(arguments, "target") or "",
            evidence_refs=_optional_str_list(arguments, "evidence_refs"),
        )

    def _tool_verify_prediction(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        prediction_id = _required_str(arguments, "prediction_id")
        outcome = _required_str(arguments, "outcome").strip().lower()
        allowed = tuple(item.value for item in Outcome)
        if outcome not in allowed:
            raise ValueError(
                "unknown outcome {0!r}; expected one of {1}".format(
                    outcome, ", ".join(allowed)
                )
            )
        return self._gate.verify(
            prediction_id,
            outcome,
            observed=_optional_str(arguments, "observed") or "",
            note=_optional_str(arguments, "note") or "",
        )

    def _tool_calibration_brief(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        agent_id = _optional_str(arguments, "agent_id")
        days = _optional_int(arguments, "days", 30)
        if days < 1:
            raise ValueError(
                "days must be at least 1 (default 30), got {0}".format(days)
            )
        report = self._gate.report(agent_id, days=days)
        brief = self._gate.brief(agent_id, days=days)
        return {
            "agent_id": agent_id,
            "days": days,
            "brief": brief,
            "report": report.to_dict(),
        }

    # -- protocol -----------------------------------------------------------

    def handle(self, request: Any) -> dict[str, Any] | None:
        """Handle one request and return the response, or ``None``.

        Accepts a parsed mapping or the raw JSON line. Notifications (objects
        without an ``id``) never produce a response.
        """
        if isinstance(request, (bytes, bytearray)):
            request = request.decode("utf-8", "replace")
        if isinstance(request, str):
            try:
                payload = json.loads(request)
            except json.JSONDecodeError as exc:
                return _error(None, PARSE_ERROR, "Parse error: {0}".format(exc.msg))
            return self._dispatch(payload)
        return self._dispatch(request)

    def _dispatch(self, payload: Any) -> dict[str, Any] | None:
        if not isinstance(payload, Mapping):
            return _error(None, INVALID_REQUEST, "Invalid Request: expected an object")
        request_id = payload.get("id")
        method = payload.get("method")
        if not isinstance(method, str):
            return _error(
                request_id,
                INVALID_REQUEST,
                "Invalid Request: method must be a string",
            )
        is_notification = "id" not in payload
        if method.startswith("notifications/"):
            return None
        if method == "initialize":
            return None if is_notification else _result(request_id, self._initialize(payload.get("params")))
        if method == "ping":
            return None if is_notification else _result(request_id, {})
        if method == "tools/list":
            return None if is_notification else _result(request_id, {"tools": copy.deepcopy(TOOLS)})
        if method == "tools/call":
            if is_notification:
                return None
            return self._tools_call(request_id, payload.get("params"))
        return None if is_notification else _error(
            request_id,
            METHOD_NOT_FOUND,
            "Method not found: {0}".format(method),
        )

    def _initialize(self, params: Any) -> dict[str, Any]:
        client_version = params.get("protocolVersion") if isinstance(params, Mapping) else None
        if client_version in SUPPORTED_PROTOCOL_VERSIONS:
            version = str(client_version)
        else:
            version = PROTOCOL_VERSION
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": __version__},
            "instructions": SERVER_INSTRUCTIONS,
        }

    def _tools_call(self, request_id: Any, params: Any) -> dict[str, Any]:
        if not isinstance(params, Mapping):
            return _error(
                request_id,
                INVALID_PARAMS,
                "Invalid params: expected an object with name and arguments",
            )
        name = params.get("name")
        if not isinstance(name, str) or not name:
            return _error(request_id, INVALID_PARAMS, "Invalid params: missing tool name")
        handler = self._handlers.get(name)
        if handler is None:
            return _error(
                request_id,
                INVALID_PARAMS,
                "Unknown tool: {0}; available tools: {1}".format(
                    name, ", ".join(_TOOL_NAMES)
                ),
            )
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            return _error(
                request_id,
                INVALID_PARAMS,
                "Invalid params: arguments must be an object",
            )
        try:
            payload = handler(arguments)
        except Exception as exc:  # noqa: BLE001 - tool errors stay tool errors
            return _result(request_id, _tool_error(exc))
        return _result(request_id, _tool_content(payload))

    def run(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
        """Serve requests until stdin closes."""
        source = stdin if stdin is not None else sys.stdin
        sink = stdout if stdout is not None else sys.stdout
        for line in source:
            if not line or not line.strip():
                continue
            response = self.handle(line)
            if response is None:
                continue
            sink.write(json.dumps(response, ensure_ascii=False) + "\n")
            sink.flush()
        return 0

    def close(self) -> None:
        """Close every gate owned by this server."""
        for gate in [self._gate] + list(self._gates.values()):
            close = getattr(gate, "close", None)
            if callable(close):
                close()
        self._gates.clear()


def _tool_content(payload: Any) -> dict[str, Any]:
    """Wrap a tool payload in the MCP content envelope."""
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, ensure_ascii=False, default=str),
            }
        ]
    }


def _tool_error(exc: BaseException) -> dict[str, Any]:
    """Wrap a tool failure in the MCP content envelope with ``isError``."""
    payload = {"error": str(exc), "error_type": type(exc).__name__}
    envelope = _tool_content(payload)
    envelope["isError"] = True
    return envelope


def _configure_streams() -> None:
    """Force UTF-8 on the JSON-RPC pipes."""
    for stream in (sys.stdin, sys.stdout):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            if stream is sys.stdin:
                reconfigure(encoding="utf-8")
            else:
                reconfigure(encoding="utf-8", newline="\n")
        except (ValueError, OSError):  # pragma: no cover - exotic stream wrappers
            continue


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for ``python -m veritygate.mcp_server``."""
    parser = argparse.ArgumentParser(
        prog="python -m veritygate.mcp_server",
        description="Run the VerityGate MCP server over stdio.",
    )
    parser.add_argument(
        "--db",
        default=None,
        metavar="PATH",
        help="Ledger path. Defaults to VERITYGATE_DB, then ./.veritygate/ledger.db.",
    )
    parser.add_argument(
        "--policy",
        default=DEFAULT_POLICY,
        metavar="ID",
        help="Default policy id or policy file path (default: {0}).".format(
            DEFAULT_POLICY
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the stdio MCP server and return its exit code."""
    args = build_argument_parser().parse_args(list(argv) if argv is not None else None)
    _configure_streams()
    server = MCPServer(db=args.db, policy=args.policy)
    try:
        return server.run()
    finally:
        server.close()


if __name__ == "__main__":
    sys.exit(main())
