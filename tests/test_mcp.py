"""Tests for the stdio MCP server.

The protocol layer is tested in process through :meth:`MCPServer.handle`, and
one test launches the real module as a subprocess to prove the newline-delimited
JSON-RPC transport works end to end.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from veritygate.mcp_server import (
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    TOOLS,
    MCPServer,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_DRAFT = (
    "Based on our analysis, the migration will definitely finish by 2026-04-30. "
    "We are 100% certain the team can absorb the work. "
    "The rollout has a 73.6% chance of success and will save $1,284,537 in the first year. "
    "The board will approve the budget because the ROI is obvious."
)

TOOL_NAMES = [
    "verity_check_draft",
    "verity_register_prediction",
    "verity_verify_prediction",
    "verity_get_calibration_brief",
]


def rpc(server: MCPServer, method: str, params=None, request_id: int = 1) -> dict:
    """Send one JSON-RPC request through the pure handler."""
    request: dict = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        request["params"] = params
    response = server.handle(request)
    assert response is not None
    return response


def tool_payload(response: dict) -> object:
    """Decode the JSON payload carried by a tool result."""
    content = response["result"]["content"]
    assert content and content[0]["type"] == "text"
    return json.loads(content[0]["text"])


def call_tool(server: MCPServer, name: str, arguments: dict, request_id: int = 10) -> dict:
    """Invoke one MCP tool."""
    return rpc(
        server,
        "tools/call",
        {"name": name, "arguments": arguments},
        request_id=request_id,
    )


# ---------------------------------------------------------------------------
# Handshake and protocol plumbing
# ---------------------------------------------------------------------------


def test_initialize_handshake(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "mcp.db"))
    try:
        response = rpc(
            server,
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "1.0"},
            },
        )
    finally:
        server.close()

    assert response["jsonrpc"] == "2.0"
    assert response["id"] == 1
    result = response["result"]
    assert result["protocolVersion"] == PROTOCOL_VERSION
    assert result["serverInfo"]["name"] == "veritygate"
    assert result["serverInfo"]["version"]
    assert result["capabilities"]["tools"] == {"listChanged": False}
    assert isinstance(result["instructions"], str) and result["instructions"]


def test_initialize_negotiates_the_protocol_version(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "version.db"))
    try:
        echoed = rpc(server, "initialize", {"protocolVersion": SUPPORTED_PROTOCOL_VERSIONS[-1]})
        assert echoed["result"]["protocolVersion"] == SUPPORTED_PROTOCOL_VERSIONS[-1]

        fallback = rpc(server, "initialize", {"protocolVersion": "1999-01-01"}, request_id=2)
        assert fallback["result"]["protocolVersion"] == PROTOCOL_VERSION
    finally:
        server.close()


def test_notifications_get_no_response(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "notify.db"))
    try:
        assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
        assert server.handle({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}}) is None
        assert server.handle({"jsonrpc": "2.0", "method": "tools/list"}) is None
    finally:
        server.close()


def test_ping(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "ping.db"))
    try:
        response = rpc(server, "ping")
    finally:
        server.close()
    assert response["result"] == {}


def test_malformed_json_is_parse_error(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "parse.db"))
    try:
        response = server.handle("{not valid json")
    finally:
        server.close()
    assert response is not None
    assert response["id"] is None
    assert response["error"]["code"] == PARSE_ERROR


def test_invalid_requests(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "invalid.db"))
    try:
        missing_method = server.handle({"jsonrpc": "2.0", "id": 3})
        list_request = server.handle([{"jsonrpc": "2.0", "id": 4, "method": "ping"}])
        not_object = server.handle("42")
    finally:
        server.close()

    assert missing_method["error"]["code"] == INVALID_REQUEST
    assert missing_method["id"] == 3
    assert list_request["error"]["code"] == INVALID_REQUEST
    assert not_object["error"]["code"] == INVALID_REQUEST


def test_unknown_method_is_method_not_found(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "method.db"))
    try:
        response = rpc(server, "resources/list")
    finally:
        server.close()
    assert response["error"]["code"] == METHOD_NOT_FOUND


# ---------------------------------------------------------------------------
# Tool discovery
# ---------------------------------------------------------------------------


def test_tools_list_exposes_four_tools(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "tools.db"))
    try:
        response = rpc(server, "tools/list")
    finally:
        server.close()

    tools = response["result"]["tools"]
    assert [tool["name"] for tool in tools] == TOOL_NAMES
    for tool in tools:
        assert tool["description"]
        schema = tool["inputSchema"]
        assert schema["type"] == "object"
        assert isinstance(schema["properties"], dict)
        assert "required" in schema
    schemas = {tool["name"]: tool["inputSchema"] for tool in tools}
    assert schemas["verity_check_draft"]["required"] == ["text"]
    assert schemas["verity_register_prediction"]["required"] == ["statement", "confidence"]
    assert schemas["verity_verify_prediction"]["required"] == ["prediction_id", "outcome"]
    assert "horizon" in schemas["verity_register_prediction"]["properties"]
    assert len(TOOLS) == 4


def test_tools_list_returns_a_copy(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "copy.db"))
    try:
        first = rpc(server, "tools/list")["result"]["tools"]
        first.clear()
        second = rpc(server, "tools/list", request_id=2)["result"]["tools"]
    finally:
        server.close()
    assert len(second) == 4


def test_unknown_tool_is_invalid_params(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "unknown-tool.db"))
    try:
        response = call_tool(server, "verity_not_a_tool", {})
    finally:
        server.close()
    assert response["error"]["code"] == INVALID_PARAMS
    assert "verity_not_a_tool" in response["error"]["message"]


def test_non_object_arguments_are_invalid_params(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "bad-args.db"))
    try:
        response = rpc(
            server,
            "tools/call",
            {"name": "verity_check_draft", "arguments": "not an object"},
        )
    finally:
        server.close()
    assert response["error"]["code"] == INVALID_PARAMS


def test_omitted_arguments_run_the_tool_and_report_missing_input(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "no-args.db"))
    try:
        response = rpc(server, "tools/call", {"name": "verity_check_draft"})
    finally:
        server.close()
    assert "error" not in response
    assert response["result"]["isError"] is True
    assert "text" in response["result"]["content"][0]["text"]


# ---------------------------------------------------------------------------
# Tool behaviour
# ---------------------------------------------------------------------------


def test_check_draft_tool(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "check.db"))
    try:
        response = call_tool(
            server,
            "verity_check_draft",
            {"text": SAMPLE_DRAFT, "rewrite": True},
        )
    finally:
        server.close()

    assert "error" not in response
    payload = tool_payload(response)
    assert payload["blocked"] is True
    assert payload["policy_id"] == "advisory_decision"
    assert payload["violations"]
    assert payload["rewritten_text"]


def test_check_draft_tool_honours_the_policy(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "policy.db"))
    try:
        response = call_tool(
            server,
            "verity_check_draft",
            {"text": "The build will definitely pass every check today.", "policy": "research_analysis"},
        )
    finally:
        server.close()
    payload = tool_payload(response)
    assert payload["policy_id"] == "research_analysis"


def test_register_verify_and_brief_tools(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "loop.db"))
    try:
        registered = call_tool(
            server,
            "verity_register_prediction",
            {
                "statement": "The migration ships by 2026-04-30.",
                "confidence": 0.8,
                "horizon": "2999-01-01",
                "domain": "software_estimation",
                "agent_id": "mcp-tester",
                "metric": "duration",
                "target": "migration",
                "evidence_refs": ["https://example.com/review"],
            },
        )
        record = tool_payload(registered)
        assert record["status"] == "pending"
        assert record["agent_id"] == "mcp-tester"
        prediction_id = record["prediction_id"]

        verified = call_tool(
            server,
            "verity_verify_prediction",
            {
                "prediction_id": prediction_id,
                "outcome": "confirmed",
                "observed": "Shipped on schedule.",
            },
            request_id=11,
        )
        updated = tool_payload(verified)
        assert updated["status"] == "confirmed"
        assert updated["outcome"] == "confirmed"

        briefed = call_tool(
            server,
            "verity_get_calibration_brief",
            {"agent_id": "mcp-tester", "days": 3650},
            request_id=12,
        )
        brief_payload = tool_payload(briefed)
        assert isinstance(brief_payload["brief"], str)
        assert "below the 5-sample threshold" in brief_payload["brief"]
        assert brief_payload["report"]["n"] == 1
        assert brief_payload["report"]["brier_score"] is not None
    finally:
        server.close()


def test_brief_tool_schema_requires_a_positive_window() -> None:
    schema = next(
        tool["inputSchema"]
        for tool in TOOLS
        if tool["name"] == "verity_get_calibration_brief"
    )
    days = schema["properties"]["days"]
    assert days["minimum"] == 1
    assert days["default"] == 30
    assert "minimum 1" in days["description"]


def test_brief_tool_rejects_a_non_positive_window(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "days.db"))
    try:
        for request_id, days in ((40, 0), (41, -5)):
            response = call_tool(
                server,
                "verity_get_calibration_brief",
                {"days": days},
                request_id=request_id,
            )
            assert "error" not in response
            result = response["result"]
            assert result["isError"] is True
            payload = json.loads(result["content"][0]["text"])
            assert "days must be at least 1" in payload["error"]
            assert "default 30" in payload["error"]

        # The server survives a rejected window, and the documented minimum
        # still works.
        still_alive = rpc(server, "ping", request_id=42)
        assert still_alive["result"] == {}

        accepted = call_tool(
            server,
            "verity_get_calibration_brief",
            {"days": 1, "agent_id": "mcp-days"},
            request_id=43,
        )
        assert accepted["result"].get("isError") is not True
        accepted_payload = tool_payload(accepted)
        assert accepted_payload["days"] == 1
        assert isinstance(accepted_payload["brief"], str)
    finally:
        server.close()


def test_tool_failure_is_a_tool_error_not_a_protocol_error(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "error.db"))
    try:
        response = call_tool(
            server,
            "verity_verify_prediction",
            {"prediction_id": "pred_missing", "outcome": "confirmed"},
        )
    finally:
        server.close()

    assert "error" not in response
    result = response["result"]
    assert result["isError"] is True
    payload = json.loads(result["content"][0]["text"])
    assert payload["error"]


def test_missing_required_argument_is_a_tool_error(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "missing.db"))
    try:
        response = call_tool(server, "verity_register_prediction", {"statement": "No confidence."})
    finally:
        server.close()
    assert response["result"]["isError"] is True
    assert "confidence" in response["result"]["content"][0]["text"]


def test_invalid_outcome_is_a_tool_error(tmp_path) -> None:
    server = MCPServer(db=str(tmp_path / "outcome.db"))
    try:
        record = tool_payload(
            call_tool(
                server,
                "verity_register_prediction",
                {"statement": "A measurable statement.", "confidence": 0.5},
            )
        )
        response = call_tool(
            server,
            "verity_verify_prediction",
            {"prediction_id": record["prediction_id"], "outcome": "probably"},
            request_id=11,
        )
    finally:
        server.close()
    assert response["result"]["isError"] is True


def test_run_pumps_newline_delimited_json(tmp_path) -> None:
    from io import StringIO

    server = MCPServer(db=str(tmp_path / "run.db"))
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": PROTOCOL_VERSION}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
    ]
    stdin = StringIO("\n".join(json.dumps(item) for item in requests) + "\n")
    stdout = StringIO()
    try:
        code = server.run(stdin=stdin, stdout=stdout)
    finally:
        server.close()

    assert code == 0
    lines = [line for line in stdout.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2
    assert [json.loads(line)["id"] for line in lines] == [1, 2]


# ---------------------------------------------------------------------------
# Real subprocess transport
# ---------------------------------------------------------------------------


def test_stdio_server_subprocess(tmp_path) -> None:
    db = tmp_path / "subprocess.db"
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "pytest-subprocess", "version": "1.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "verity_check_draft", "arguments": {"text": SAMPLE_DRAFT, "rewrite": True}},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "verity_register_prediction",
                "arguments": {
                    "statement": "The migration ships by 2026-04-30.",
                    "confidence": 0.8,
                    "horizon": "2999-01-01",
                    "agent_id": "subprocess-tester",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "verity_get_calibration_brief",
                "arguments": {"agent_id": "subprocess-tester"},
            },
        },
        {"jsonrpc": "2.0", "id": 6, "method": "ping"},
    ]
    payload = "\n".join(json.dumps(item) for item in requests) + "\n"

    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(PROJECT_ROOT) + (os.pathsep + existing if existing else "")
    completed = subprocess.run(
        [sys.executable, "-m", "veritygate.mcp_server", "--db", str(db)],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(PROJECT_ROOT),
        env=env,
        timeout=180,
    )

    assert completed.returncode == 0, completed.stderr
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    assert len(lines) == len(requests) - 1, completed.stderr
    responses = [json.loads(line) for line in lines]
    assert [response["id"] for response in responses] == [1, 2, 3, 4, 5, 6]

    initialize = responses[0]["result"]
    assert initialize["protocolVersion"] == PROTOCOL_VERSION
    assert initialize["serverInfo"]["name"] == "veritygate"
    assert initialize["capabilities"]["tools"] == {"listChanged": False}

    tools = responses[1]["result"]["tools"]
    assert [tool["name"] for tool in tools] == TOOL_NAMES

    checked = tool_payload(responses[2])
    assert checked["blocked"] is True
    assert checked["violations"]

    registered = tool_payload(responses[3])
    assert registered["status"] == "pending"
    assert registered["prediction_id"]

    brief = tool_payload(responses[4])
    assert brief["brief"]
    assert brief["report"]["n"] == 0

    assert responses[5]["result"] == {}
    assert db.exists()


def test_stdio_server_exits_cleanly_on_eof(tmp_path) -> None:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(PROJECT_ROOT) + (os.pathsep + existing if existing else "")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "veritygate.mcp_server",
            "--db",
            str(tmp_path / "eof.db"),
        ],
        input="",
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(PROJECT_ROOT),
        env=env,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == ""
