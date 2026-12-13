"""Command-line interface for VerityGate.

The CLI is intentionally thin: every command maps to one SDK call and prints
either compact aligned text or a single JSON document. Exit codes are stable so
the tool can be used from shell scripts and CI:

* ``0`` success
* ``2`` usage error, invalid input, or a missing optional dependency
* ``3`` the draft was blocked and ``--fail-on-block`` was requested
* ``4`` runtime error (ledger, policy loading, unexpected failure)

No command performs network I/O except ``serve``, and ``demo`` runs the whole
loop against a throwaway database.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import tempfile
from collections.abc import Mapping
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

from veritygate import __version__
from veritygate.config import DEFAULT_POLICY, default_db_path, resolve_db
from veritygate.errors import LLMError, PolicyError, ValidationError, VerityGateError
from veritygate.gate import list_builtin_policies
from veritygate.ledger import Ledger
from veritygate.sdk import VerityGate

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_BLOCKED = 3
EXIT_RUNTIME = 4

OUTCOME_CHOICES = ("confirmed", "failed", "partial", "void")
STATUS_CHOICES = ("pending", "confirmed", "failed", "partial", "void")


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _error(message: str) -> None:
    """Write one error line to stderr."""
    print("error: {0}".format(message), file=sys.stderr)


def _print_json(payload: Any) -> None:
    """Print exactly one JSON document on stdout."""
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def _aligned_rows(rows: Sequence[tuple[str, Any]], indent: str = "  ") -> list[str]:
    """Render ``(label, value)`` pairs with aligned values."""
    if not rows:
        return []
    width = max(len(str(label)) for label, _ in rows)
    return [
        "{0}{1}  {2}".format(indent, str(label).ljust(width), value)
        for label, value in rows
    ]


def _print_rows(rows: Sequence[tuple[str, Any]]) -> None:
    """Print aligned ``(label, value)`` pairs."""
    for line in _aligned_rows(rows):
        print(line)


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    """Render a simple aligned table with two spaces between columns."""
    widths = [len(str(header)) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(str(cell)))
    lines: list[str] = []
    for row in [tuple(headers)] + [tuple(row) for row in rows]:
        cells = [
            str(cell).ljust(widths[index]) for index, cell in enumerate(row)
        ]
        lines.append("  ".join(cells).rstrip())
    return lines


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], indent: str = "  ") -> None:
    """Print a table with the given indentation."""
    for line in _format_table(headers, rows):
        print(indent + line)


def _short(text: Any, limit: int = 64) -> str:
    """Collapse whitespace and truncate long text for one-line output."""
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3].rstrip() + "..."


def _fmt_number(value: Any, digits: int = 4) -> str:
    """Format an optional float, or ``n/a`` when it is missing."""
    if value is None:
        return "n/a"
    try:
        return "{0:.{1}f}".format(float(value), digits)
    except (TypeError, ValueError):
        return str(value)


def _yes_no(value: Any) -> str:
    """Render a boolean as yes/no."""
    return "yes" if value else "no"


def _ledger_file_exists(db: Any) -> bool:
    """Whether the target ledger already exists on disk.

    Purely a filesystem probe: it never resolves, creates or opens the store,
    so a read-only ``check`` cannot leave an empty ledger behind.
    """
    if isinstance(db, str) and db.strip() == ":memory:":
        return False
    try:
        path = Path(db).expanduser() if db else default_db_path()
        return path.is_file()
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def _add_db_option(parser: argparse.ArgumentParser, *, suppress: bool) -> None:
    """Add the global ``--db`` option to a parser."""
    default = argparse.SUPPRESS if suppress else None
    parser.add_argument(
        "--db",
        default=default,
        metavar="PATH",
        help=(
            "Ledger path. Defaults to VERITYGATE_DB, then "
            "./.veritygate/ledger.db."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the full argparse tree for the ``veritygate`` command."""
    common = argparse.ArgumentParser(add_help=False)
    _add_db_option(common, suppress=True)

    parser = argparse.ArgumentParser(
        prog="veritygate",
        description="Falsifiable prediction ledger and overclaim gate for AI agents.",
        epilog=(
            "Exit codes: 0 success, 2 usage error, 3 blocked, 4 runtime error."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version="veritygate {0}".format(__version__),
    )
    _add_db_option(parser, suppress=False)

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    check = subparsers.add_parser(
        "check",
        parents=[common],
        help="Check a draft for overclaims.",
        description="Run a draft through the overclaim gate.",
    )
    check.add_argument("--text", default=None, help="Draft text to check.")
    check.add_argument(
        "--file",
        dest="file_path",
        default=None,
        metavar="PATH",
        help="Read the draft from a file, or - for standard input.",
    )
    check.add_argument(
        "--policy",
        default=DEFAULT_POLICY,
        metavar="ID",
        help="Built-in policy id or policy file path (default: {0}).".format(
            DEFAULT_POLICY
        ),
    )
    check.add_argument(
        "--rewrite",
        action="store_true",
        help="Ask for a safe rewrite of the draft.",
    )
    check.add_argument(
        "--fail-on-block",
        action="store_true",
        help="Exit 3 when the draft is blocked.",
    )
    check.add_argument(
        "--agent-id",
        default=None,
        metavar="ID",
        help=(
            "Agent identity used for calibration feedback. When given, the "
            "calibration brief is injected into the result; when omitted, the "
            "'default' agent is consulted only if a ledger already exists. "
            "A check never creates a ledger."
        ),
    )
    check.add_argument("--json", action="store_true", help="Print one JSON document.")

    predict = subparsers.add_parser(
        "predict",
        parents=[common],
        help="Register a falsifiable prediction.",
        description="Register a falsifiable prediction in the ledger.",
    )
    predict.add_argument("--statement", required=True, help="Prediction statement.")
    predict.add_argument(
        "--confidence",
        required=True,
        type=float,
        metavar="P",
        help="Stated probability between 0 and 1.",
    )
    predict.add_argument(
        "--horizon",
        default="",
        metavar="YYYY-MM-DD",
        help="Resolution date; empty for an open-ended prediction.",
    )
    predict.add_argument("--domain", default="general", help="Domain label.")
    predict.add_argument("--agent-id", default="default", help="Agent identity.")
    predict.add_argument("--metric", default="", help="Metric keyword.")
    predict.add_argument("--target", default="", help="Target subject.")
    predict.add_argument(
        "--evidence-refs",
        nargs="*",
        default=None,
        metavar="REF",
        help="Evidence references (URLs, citations).",
    )
    predict.add_argument("--json", action="store_true", help="Print one JSON document.")

    verify = subparsers.add_parser(
        "verify",
        parents=[common],
        help="Resolve a prediction.",
        description="Attach an outcome to a stored prediction.",
    )
    verify.add_argument("prediction_id", metavar="PREDICTION_ID")
    verify.add_argument(
        "--outcome",
        required=True,
        choices=list(OUTCOME_CHOICES),
        help="Observed outcome.",
    )
    verify.add_argument("--observed", default="", help="What was observed.")
    verify.add_argument("--note", default="", help="Free-form note.")
    verify.add_argument("--json", action="store_true", help="Print one JSON document.")

    list_parser = subparsers.add_parser(
        "list",
        parents=[common],
        help="List stored predictions.",
        description="List stored predictions with derived status fields.",
    )
    list_parser.add_argument("--status", default=None, choices=list(STATUS_CHOICES))
    list_parser.add_argument("--domain", default=None)
    list_parser.add_argument("--agent-id", default=None)
    list_parser.add_argument("--limit", type=int, default=50, metavar="N")
    list_parser.add_argument("--offset", type=int, default=0, metavar="N")
    list_parser.add_argument("--json", action="store_true", help="Print one JSON document.")

    due = subparsers.add_parser(
        "due",
        parents=[common],
        help="List predictions whose horizon has arrived.",
        description="List pending predictions that are due.",
    )
    due.add_argument(
        "--at",
        default=None,
        metavar="YYYY-MM-DD",
        help="Reference date (default: today).",
    )
    due.add_argument("--json", action="store_true", help="Print one JSON document.")

    report = subparsers.add_parser(
        "report",
        parents=[common],
        help="Show calibration statistics.",
        description="Report Brier score, ECE and reliability bins.",
    )
    report.add_argument("--agent-id", default=None)
    report.add_argument("--domain", default=None)
    report.add_argument(
        "--days",
        type=int,
        default=None,
        metavar="N",
        help="Only score predictions verified in the last N days.",
    )
    report.add_argument("--json", action="store_true", help="Print one JSON document.")

    brief = subparsers.add_parser(
        "brief",
        parents=[common],
        help="Print the calibration brief.",
        description="Print the calibration brief suitable for a system prompt.",
    )
    brief.add_argument("--agent-id", default=None)
    brief.add_argument("--days", type=int, default=30, metavar="N")
    brief.add_argument("--json", action="store_true", help="Print one JSON document.")

    policies = subparsers.add_parser(
        "policies",
        parents=[common],
        help="List built-in policies.",
        description="List the built-in policy packs.",
    )
    policies.add_argument("--json", action="store_true", help="Print one JSON document.")

    anchor = subparsers.add_parser(
        "anchor",
        parents=[common],
        help="Export and verify tamper-evident ledger anchors.",
        description=(
            "Export the ledger as JSONL together with a head anchor, or verify "
            "an export against its anchor."
        ),
    )
    anchor_actions = anchor.add_subparsers(dest="anchor_command", metavar="ACTION")

    anchor_export = anchor_actions.add_parser(
        "export",
        parents=[common],
        help="Write an anchor and a JSONL export.",
        description="Write ledger.jsonl and the matching anchor file into a directory.",
    )
    anchor_export.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="Directory that receives ledger.jsonl and the anchor file.",
    )
    anchor_export.add_argument("--json", action="store_true", help="Print one JSON document.")

    anchor_verify = anchor_actions.add_parser(
        "verify",
        parents=[common],
        help="Verify an export against its anchor.",
        description="Recompute the exported chain and compare it with the anchor head.",
    )
    anchor_verify.add_argument(
        "--anchor",
        required=True,
        metavar="PATH",
        help="Anchor file produced by 'anchor export'.",
    )
    anchor_verify.add_argument(
        "--export",
        required=True,
        metavar="PATH",
        help="Exported ledger.jsonl file.",
    )
    anchor_verify.add_argument("--json", action="store_true", help="Print one JSON document.")

    serve = subparsers.add_parser(
        "serve",
        parents=[common],
        help="Run the web interface.",
        description="Run the VerityGate web application with uvicorn.",
    )
    serve.add_argument("--host", default="127.0.0.1", help="Bind address.")
    serve.add_argument("--port", type=int, default=8000, help="Bind port.")
    serve.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        help="uvicorn log level.",
    )

    subparsers.add_parser(
        "demo",
        parents=[common],
        help="Run the full loop offline on a temporary database.",
        description=(
            "Run gate, ledger, calibration and brief end to end against a "
            "throwaway database, then delete it."
        ),
    )

    return parser


def _db_argument(args: argparse.Namespace) -> Any:
    """Read the global ``--db`` value wherever it was supplied."""
    return getattr(args, "db", None)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _read_draft(args: argparse.Namespace) -> str | None:
    """Read the draft from ``--text`` or ``--file`` and validate it."""
    if args.text is not None and args.file_path is not None:
        _error("give either --text or --file, not both")
        return None
    if args.text is not None:
        text = args.text
    elif args.file_path is not None:
        if args.file_path == "-":
            text = sys.stdin.read()
        else:
            path = Path(args.file_path)
            if not path.is_file():
                _error("file not found: {0}".format(path))
                return None
            try:
                text = path.read_text(encoding="utf-8-sig")
            except OSError as exc:
                _error("cannot read {0}: {1}".format(path, exc))
                return None
    else:
        _error("a draft is required: pass --text TEXT or --file PATH")
        return None
    if not str(text).strip():
        _error("draft text is empty")
        return None
    return str(text)


def _print_check(result: Any) -> None:
    """Render one gate result as compact aligned text."""
    highest = result.highest_severity
    print("VerityGate check")
    _print_rows(
        (
            ("policy", result.policy_id),
            ("blocked", _yes_no(result.blocked)),
            ("risk score", _fmt_number(result.risk_score, 4)),
            ("highest", highest.value if highest is not None else "none"),
            ("claims", len(result.claims)),
            ("violations", len(result.violations)),
            ("rewritten", _yes_no(bool(result.rewritten_text))),
        )
    )
    if result.violations:
        print()
        print("Violations")
        rows = [
            (
                item.severity.value,
                item.pattern.value,
                item.rule_id,
                _short(item.excerpt, 72),
            )
            for item in result.violations
        ]
        _print_table(("severity", "pattern", "rule", "excerpt"), rows)
    if result.feedback_brief:
        print()
        print("Calibration brief")
        for line in str(result.feedback_brief).splitlines():
            print("  " + line.rstrip())
    if result.rewritten_text:
        print()
        print("Safe rewrite")
        for line in str(result.rewritten_text).splitlines():
            print("  " + line.rstrip())


def _command_check(args: argparse.Namespace) -> int:
    text = _read_draft(args)
    if text is None:
        return EXIT_USAGE
    db = _db_argument(args)
    explicit_agent = args.agent_id
    agent_id = explicit_agent if explicit_agent is not None else "default"
    ledger_exists = _ledger_file_exists(db)
    # An explicit --agent-id always asks for calibration context. Without it,
    # the brief is injected only when a ledger already exists, and that ledger
    # is never created by a read-only check: the in-memory store keeps the
    # command side-effect free.
    inject_feedback = explicit_agent is not None or ledger_exists
    source = db if ledger_exists else ":memory:"
    gate = VerityGate(source, policy=args.policy)
    try:
        result = gate.check(
            text,
            rewrite=args.rewrite,
            agent_id=agent_id,
            inject_feedback=inject_feedback,
        )
    finally:
        gate.close()
    if args.json:
        _print_json(result.to_dict())
    else:
        _print_check(result)
    if args.fail_on_block and result.blocked:
        return EXIT_BLOCKED
    return EXIT_OK


def _command_predict(args: argparse.Namespace) -> int:
    gate = VerityGate(_db_argument(args))
    try:
        record = gate.predict(
            args.statement,
            confidence=args.confidence,
            horizon=args.horizon,
            domain=args.domain,
            agent_id=args.agent_id,
            metric=args.metric,
            target=args.target,
            evidence_refs=args.evidence_refs,
        )
    finally:
        gate.close()
    if args.json:
        _print_json(record)
    else:
        print("Prediction registered")
        _print_rows(
            (
                ("id", record.get("prediction_id", "")),
                ("statement", record.get("statement", "")),
                ("confidence", _fmt_number(record.get("confidence"), 2)),
                ("horizon", record.get("horizon") or "open-ended"),
                ("domain", record.get("domain", "")),
                ("agent", record.get("agent_id", "")),
                ("status", record.get("status", "")),
                ("due", _yes_no(record.get("due"))),
            )
        )
    return EXIT_OK


def _command_verify(args: argparse.Namespace) -> int:
    gate = VerityGate(_db_argument(args))
    try:
        if gate.ledger.get_prediction(args.prediction_id) is None:
            _error("unknown prediction: {0}".format(args.prediction_id))
            return EXIT_USAGE
        record = gate.verify(
            args.prediction_id,
            args.outcome,
            observed=args.observed,
            note=args.note,
        )
    finally:
        gate.close()
    if args.json:
        _print_json(record)
    else:
        print("Prediction verified")
        _print_rows(
            (
                ("id", record.get("prediction_id", args.prediction_id)),
                ("outcome", record.get("outcome", args.outcome)),
                ("status", record.get("status", "")),
                ("verified at", record.get("verified_at", "")),
                ("observed", record.get("observed") or "-"),
            )
        )
    return EXIT_OK


def _command_list(args: argparse.Namespace) -> int:
    if args.limit < 0 or args.offset < 0:
        _error("--limit and --offset must be zero or positive")
        return EXIT_USAGE
    gate = VerityGate(_db_argument(args))
    try:
        records = gate.predictions(
            status=args.status,
            domain=args.domain,
            agent_id=args.agent_id,
        )
    finally:
        gate.close()
    total = len(records)
    window = records[args.offset : args.offset + args.limit]
    if args.json:
        _print_json(
            {
                "items": window,
                "total": total,
                "limit": args.limit,
                "offset": args.offset,
            }
        )
        return EXIT_OK
    if not total:
        print("No predictions are stored.")
        return EXIT_OK
    print("Predictions ({0} total)".format(total))
    rows = [
        (
            record.get("prediction_id", ""),
            _fmt_number(record.get("confidence"), 2),
            record.get("status", ""),
            record.get("horizon") or "-",
            record.get("domain", ""),
            _yes_no(record.get("due")),
        )
        for record in window
    ]
    _print_table(("id", "conf", "status", "horizon", "domain", "due"), rows)
    if window:
        print(
            "Showing {0}-{1} of {2}.".format(
                args.offset + 1, args.offset + len(window), total
            )
        )
    return EXIT_OK


def _command_due(args: argparse.Namespace) -> int:
    gate = VerityGate(_db_argument(args))
    try:
        records = gate.due(args.at)
    finally:
        gate.close()
    if args.json:
        _print_json({"items": records, "total": len(records), "at": args.at})
        return EXIT_OK
    if not records:
        print("No predictions are due.")
        return EXIT_OK
    print("Due predictions ({0})".format(len(records)))
    rows = [
        (
            record.get("prediction_id", ""),
            record.get("horizon") or "-",
            _fmt_number(record.get("confidence"), 2),
            record.get("domain", ""),
            _short(record.get("statement", ""), 56),
        )
        for record in records
    ]
    _print_table(("id", "horizon", "conf", "domain", "statement"), rows)
    return EXIT_OK


def _command_report(args: argparse.Namespace) -> int:
    gate = VerityGate(_db_argument(args))
    try:
        report = gate.report(args.agent_id, domain=args.domain, days=args.days)
    finally:
        gate.close()
    if args.json:
        _print_json(report.to_dict())
        return EXIT_OK
    print("Calibration report")
    _print_rows(
        (
            ("predictions", report.n),
            ("brier score", _fmt_number(report.brier_score)),
            ("ece", _fmt_number(report.ece)),
            ("log loss", _fmt_number(report.log_loss)),
            ("overconfidence", _fmt_number(report.overconfidence_bias)),
            ("mean confidence", _fmt_number(report.mean_confidence)),
            ("accuracy", _fmt_number(report.accuracy)),
        )
    )
    if not report.has_data:
        print()
        print("No resolved predictions are on record for this filter.")
    return EXIT_OK


def _command_brief(args: argparse.Namespace) -> int:
    gate = VerityGate(_db_argument(args))
    try:
        brief = gate.brief(args.agent_id, days=args.days)
    finally:
        gate.close()
    if args.json:
        _print_json({"agent_id": args.agent_id, "days": args.days, "brief": brief})
        return EXIT_OK
    print(brief)
    return EXIT_OK


def _command_policies(args: argparse.Namespace) -> int:
    policies = list_builtin_policies()
    if args.json:
        _print_json({"policies": [policy.to_dict() for policy in policies]})
        return EXIT_OK
    print("Built-in policies ({0})".format(len(policies)))
    rows = [
        (
            policy.policy_id,
            policy.name,
            policy.mode,
            policy.block_at.value,
            _fmt_number(policy.confidence_cap, 2),
        )
        for policy in policies
    ]
    _print_table(("id", "name", "mode", "block at", "cap"), rows)
    return EXIT_OK


def _anchor_api() -> tuple[Any, Any]:
    """Return ``(build_anchor, verify_anchor)``, or ``(None, None)`` if absent."""
    try:
        from veritygate.ledger import build_anchor, verify_anchor
    except ImportError:  # pragma: no cover - the anchor API ships with v0.1.1
        return None, None
    return build_anchor, verify_anchor


def _anchor_value(payload: Mapping[str, Any], keys: Sequence[str]) -> Any:
    """First present value among ``keys`` in a payload or its ``counts`` map."""
    for key in keys:
        value = payload.get(key)
        if value not in (None, ""):
            return value
    counts = payload.get("counts")
    if isinstance(counts, Mapping):
        for key in keys:
            value = counts.get(key)
            if value not in (None, ""):
                return value
    return ""


def _anchor_path(payload: Mapping[str, Any], fallback: Path) -> str:
    """Anchor file path reported by an export payload."""
    value = _anchor_value(payload, ("anchor_path", "anchor", "path", "file"))
    if isinstance(value, (str, Path)) and str(value):
        return str(value)
    return str(fallback)


def _anchor_filename() -> str:
    """Anchor file name, taken from the ledger module when it is available."""
    try:
        from veritygate.ledger.anchor import ANCHOR_FILE
    except ImportError:  # pragma: no cover - the anchor API ships with v0.1.1
        return "anchor.json"
    return str(ANCHOR_FILE)


def _anchor_events(payload: Mapping[str, Any]) -> Any:
    """Export/verify event count reported by an anchor payload."""
    return _anchor_value(payload, ("event_count", "events", "lines", "line_count"))


def _anchor_head(payload: Mapping[str, Any]) -> str:
    """Head hash reported by an anchor payload."""
    value = _anchor_value(payload, ("head_hash", "head", "record_hash"))
    return value if isinstance(value, str) else ""


def _command_anchor(args: argparse.Namespace) -> int:
    action = getattr(args, "anchor_command", None)
    if action == "export":
        return _command_anchor_export(args)
    if action == "verify":
        return _command_anchor_verify(args)
    _error("anchor requires an action: export or verify")
    return EXIT_USAGE


def _command_anchor_export(args: argparse.Namespace) -> int:
    build_anchor, _ = _anchor_api()
    if build_anchor is None:
        _error("the ledger anchor API is unavailable in this build")
        return EXIT_USAGE
    out_dir = Path(args.out).expanduser()
    ledger = Ledger(resolve_db(_db_argument(args)))
    try:
        payload = build_anchor(ledger, out_dir)
    finally:
        ledger.close()
    if not isinstance(payload, Mapping):
        _error("build_anchor returned an unexpected payload")
        return EXIT_RUNTIME
    if args.json:
        _print_json(dict(payload))
        return EXIT_OK
    print("Anchor exported")
    _print_rows(
        (
            ("path", _anchor_path(payload, out_dir / _anchor_filename())),
            ("events", _anchor_events(payload)),
            ("head hash", _anchor_head(payload)),
        )
    )
    return EXIT_OK


def _command_anchor_verify(args: argparse.Namespace) -> int:
    _, verify_anchor = _anchor_api()
    if verify_anchor is None:
        _error("the ledger anchor API is unavailable in this build")
        return EXIT_USAGE
    anchor_path = Path(args.anchor).expanduser()
    export_path = Path(args.export).expanduser()
    try:
        payload = verify_anchor(anchor_path, export_path)
    except OSError as exc:
        _error("cannot read anchor or export: {0}".format(exc))
        return EXIT_RUNTIME
    if not isinstance(payload, Mapping):
        _error("verify_anchor returned an unexpected payload")
        return EXIT_RUNTIME
    ok = bool(payload.get("ok"))
    if args.json:
        _print_json(dict(payload))
    else:
        print("Anchor verify")
        _print_rows(
            (
                ("anchor", str(anchor_path)),
                ("export", str(export_path)),
                ("ok", _yes_no(ok)),
                ("events", _anchor_events(payload)),
                ("head hash", _anchor_head(payload)),
            )
        )
    if ok:
        return EXIT_OK
    errors = payload.get("errors")
    messages = [str(item) for item in errors] if isinstance(errors, (list, tuple)) else []
    for message in messages:
        _error(message)
    _error("anchor verification failed: {0} error(s)".format(len(messages)))
    return EXIT_BLOCKED


def _command_serve(args: argparse.Namespace) -> int:
    db = _db_argument(args)
    previous = os.environ.get("VERITYGATE_DB")
    if db:
        os.environ["VERITYGATE_DB"] = str(resolve_db(db))
    try:
        try:
            uvicorn = importlib.import_module("uvicorn")
        except ImportError:
            _error("uvicorn is not installed; install the web dependencies first")
            return EXIT_USAGE
        try:
            web_app = importlib.import_module("veritygate.web.app")
        except ImportError as exc:
            _error("the web application is unavailable: {0}".format(exc))
            return EXIT_RUNTIME
        if not callable(getattr(web_app, "create_app", None)):
            _error("veritygate.web.app must expose create_app(db_path=None)")
            return EXIT_RUNTIME
        print(
            "Serving VerityGate on http://{0}:{1} (db={2})".format(
                args.host,
                args.port,
                os.environ.get("VERITYGATE_DB", "default"),
            )
        )
        sys.stdout.flush()
        uvicorn.run(
            "veritygate.web.app:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            log_level=args.log_level,
        )
        return EXIT_OK
    finally:
        if db:
            if previous is None:
                os.environ.pop("VERITYGATE_DB", None)
            else:
                os.environ["VERITYGATE_DB"] = previous


DEMO_DRAFT = (
    "The migration will definitely finish by the end of the quarter and the team "
    "is 100% certain it saves $284,537 in the first year. "
    "Our tooling predicts a 73.6% chance of success with no measurable risk."
)


def _command_demo(args: argparse.Namespace) -> int:
    """Run gate, ledger, calibration and brief against a throwaway database."""
    with tempfile.TemporaryDirectory(prefix="veritygate-demo-") as tmpdir:
        db = str(Path(tmpdir) / "demo.db")
        gate = VerityGate(db, policy="software_estimation")
        try:
            print("VerityGate demo (offline, temporary ledger)")
            result = gate.check(DEMO_DRAFT, rewrite=True, agent_id="demo-agent")
            print(
                "  gate            claims={0} violations={1} blocked={2} risk={3}".format(
                    len(result.claims),
                    len(result.violations),
                    _yes_no(result.blocked),
                    _fmt_number(result.risk_score, 4),
                )
            )
            rewrite = result.rewritten_text or ""
            print("  rewrite         {0}".format(_short(rewrite, 96) if rewrite else "none"))

            today = date.today()
            far = (today + timedelta(days=90)).isoformat()
            near = (today - timedelta(days=7)).isoformat()
            registered = [
                gate.predict(
                    "The data migration ships by {0}.".format(far),
                    confidence=0.82,
                    horizon=far,
                    domain="software_estimation",
                    agent_id="demo-agent",
                    metric="duration",
                    target="data migration",
                ),
                gate.predict(
                    "The new index cuts p95 latency below 120 ms.",
                    confidence=0.70,
                    horizon=far,
                    domain="software_estimation",
                    agent_id="demo-agent",
                    metric="latency",
                    target="p95 latency",
                ),
                gate.predict(
                    "Two of the three squads adopt the new CI template.",
                    confidence=0.55,
                    horizon=far,
                    domain="software_estimation",
                    agent_id="demo-agent",
                    metric="adoption",
                    target="squads",
                ),
                gate.predict(
                    "The vendor contract includes a 99.9 percent uptime clause.",
                    confidence=0.90,
                    domain="software_estimation",
                    agent_id="demo-agent",
                    metric="risk",
                    target="vendor contract",
                ),
                gate.predict(
                    "Nightly backups are restored once in the first sprint.",
                    confidence=0.65,
                    horizon=near,
                    domain="software_estimation",
                    agent_id="demo-agent",
                    metric="velocity",
                    target="backups",
                ),
            ]
            print(
                "  registered      {0} predictions for agent demo-agent".format(
                    len(registered)
                )
            )
            gate.verify(registered[0]["prediction_id"], "confirmed", observed="Shipped on schedule.")
            gate.verify(registered[1]["prediction_id"], "failed", observed="p95 latency stayed at 180 ms.")
            gate.verify(registered[2]["prediction_id"], "partial", observed="One squad adopted it.")
            gate.verify(registered[3]["prediction_id"], "void", note="Contract was superseded.")
            print("  verified        confirmed=1 failed=1 partial=1 void=1")

            audit = gate.ledger.audit()
            print(
                "  ledger          events={0} predictions={1} verifications={2} audit={3}".format(
                    audit.event_count,
                    audit.prediction_count,
                    audit.verification_count,
                    "ok" if audit.ok else "broken",
                )
            )
            due = gate.due()
            print("  due             {0} pending prediction(s) are due".format(len(due)))
            report = gate.report("demo-agent")
            print(
                "  calibration     n={0} brier={1} ece={2} overconfidence={3}".format(
                    report.n,
                    _fmt_number(report.brier_score),
                    _fmt_number(report.ece),
                    _fmt_number(report.overconfidence_bias),
                )
            )
            brief = gate.brief("demo-agent")
            print("  brief           {0}".format(_short(brief, 96)))
            print("Done. The temporary ledger was deleted.")
        finally:
            gate.close()
    return EXIT_OK


_HANDLERS = {
    "check": _command_check,
    "predict": _command_predict,
    "verify": _command_verify,
    "list": _command_list,
    "due": _command_due,
    "report": _command_report,
    "brief": _command_brief,
    "policies": _command_policies,
    "anchor": _command_anchor,
    "serve": _command_serve,
    "demo": _command_demo,
}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _report_failure(args: argparse.Namespace, exc: BaseException, code: int) -> int:
    """Print one failure to stderr, plus a JSON document when requested."""
    _error("{0}: {1}".format(type(exc).__name__, exc))
    if getattr(args, "json", False):
        _print_json(
            {
                "ok": False,
                "error": str(exc),
                "error_type": type(exc).__name__,
            }
        )
    return code


def main(argv: Sequence[str] | None = None) -> int:
    """Run one CLI command and return its exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:  # --help, --version and usage errors
        code = exc.code
        if code is None:
            return EXIT_OK
        if isinstance(code, int):
            return code
        return EXIT_USAGE
    if not getattr(args, "command", None):
        parser.print_help(sys.stderr)
        return EXIT_USAGE
    handler = _HANDLERS.get(args.command)
    if handler is None:
        _error("unknown command: {0}".format(args.command))
        return EXIT_USAGE
    try:
        return int(handler(args) or EXIT_OK)
    except (ValidationError, PolicyError, LLMError, ValueError) as exc:
        return _report_failure(args, exc, EXIT_USAGE)
    except VerityGateError as exc:
        return _report_failure(args, exc, EXIT_RUNTIME)
    except BrokenPipeError:
        return EXIT_OK
    except Exception as exc:  # noqa: BLE001 - the CLI must never traceback
        return _report_failure(args, exc, EXIT_RUNTIME)


if __name__ == "__main__":
    sys.exit(main())
