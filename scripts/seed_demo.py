#!/usr/bin/env python
"""Seed a deterministic VerityGate demo ledger.

The seeder writes synthetic, clearly labelled prediction history so the
Calibration Observatory has something real to plot: two agents, four domains,
a mostly resolved record that is overconfident by roughly 0.2, a few partial
and void outcomes, and enough due rows for the ledger view to stay
interactive.

Everything is driven by ``random.Random(20260101)`` plus the run date, so two
runs on the same day produce the same statements, confidences, outcomes and
timestamps. Only the record identifiers differ, because the ledger assigns
them.

Usage::

    python scripts/seed_demo.py --db D:/temp/veritygate/demo.db
    python scripts/seed_demo.py --db D:/temp/veritygate/demo.db --reset

Safety: the script refuses to modify a non-empty database unless ``--reset``
is given, and even then it only deletes a ledger whose predictions were
written by this seeder. ``--force`` overrides the provenance check for a
deliberate reset.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from veritygate.calibration import CalibrationEngine  # noqa: E402
from veritygate.ledger import Ledger  # noqa: E402
from veritygate.models import to_iso  # noqa: E402

SEED = 20260101
SOURCE_TAG = "demo_seed"
MIN_PREDICTIONS = 120
MAX_PREDICTIONS = 160
RESOLVED_SHARE = (0.55, 0.65)
PARTIAL_SHARE = 0.08
VOID_SHARE = 0.05
MIN_DUE_ROWS = 6
OVERCONFIDENCE_TARGET = (0.17, 0.23)

AGENTS = ("atlas-analyst", "beacon-researcher")

DOMAINS = (
    "software_estimation",
    "advisory_decision",
    "research_analysis",
    "general",
)

DOMAIN_PROFILES: dict[str, dict[str, Any]] = {
    "software_estimation": {
        "subjects": (
            "the checkout service migration",
            "the search indexing rewrite",
            "the mobile release train",
            "the pipeline consolidation",
            "the authentication upgrade",
            "the API gateway split",
            "the test suite modernisation",
            "the batch reporting job",
        ),
        "metrics": ("latency", "velocity", "duration", "cost", "accuracy"),
        "dated": (
            "{subject} will ship on or before {date}.",
            "{subject} will cut median build latency by {pct} percent by {date}.",
            "{subject} will raise delivery velocity by {pct} percent by {date}.",
            "After {subject}, the defect escape rate will stay below {pct} percent through {date}.",
            "{subject} will reduce release duration to under {n} hours by {date}.",
        ),
        "undated": (
            "{subject} will remove at least {n} hours of manual release work per week.",
            "{subject} will lower change failures without adding release steps.",
            "{subject} will reduce on-call pages by roughly {pct} percent.",
        ),
    },
    "advisory_decision": {
        "subjects": (
            "the enterprise pricing change",
            "the self-serve onboarding programme",
            "the partner referral programme",
            "the annual support contract",
            "the usage-based billing pilot",
            "the regional expansion plan",
            "the customer health scorecard",
            "the renewal incentive scheme",
        ),
        "metrics": ("revenue", "conversion", "churn", "adoption", "cost"),
        "dated": (
            "{subject} will reach {pct} percent adoption by {date}.",
            "{subject} will improve gross margin by {pct} points by {date}.",
            "{subject} will lift trial conversion by {pct} percent by {date}.",
            "{subject} will hold churn below {pct} percent through {date}.",
            "{subject} will reduce support cost per ticket by {pct} percent by {date}.",
        ),
        "undated": (
            "{subject} will pay back its build cost within {n} quarters.",
            "{subject} will keep renewal volume flat while raising list price.",
            "{subject} will shorten the average sales cycle by roughly {pct} percent.",
        ),
    },
    "research_analysis": {
        "subjects": (
            "the retrieval baseline",
            "the calibration study",
            "the chunk-size ablation",
            "the reranking experiment",
            "the synthetic data augmentation",
            "the annotation protocol revision",
            "the long-context evaluation",
        ),
        "metrics": ("accuracy", "cost", "latency", "adoption"),
        "dated": (
            "{subject} will reproduce within {pct} percent of the reported accuracy by {date}.",
            "{subject} will reduce annotation cost by {pct} percent by {date}.",
            "{subject} will show a measurable accuracy gain by {date}.",
            "{subject} will not lose more than {pct} points of accuracy by {date}.",
        ),
        "undated": (
            "{subject} will hold its improvement across at least {n} of 5 replications.",
            "{subject} will survive an independent rerun without a metric change.",
            "{subject} will generalise to the held-out split at roughly the same accuracy.",
        ),
    },
    "general": {
        "subjects": (
            "the vendor evaluation",
            "the security review",
            "the documentation refresh",
            "the incident postmortem",
            "the capacity planning cycle",
            "the dependency audit",
            "the support escalation review",
        ),
        "metrics": ("risk", "budget", "duration", "headcount"),
        "dated": (
            "{subject} will complete before {date}.",
            "{subject} will close its open risk items by {date}.",
            "{subject} will reduce open findings by {pct} percent by {date}.",
            "{subject} will be adopted by at least {n} teams by {date}.",
        ),
        "undated": (
            "{subject} will finish inside the current budget envelope.",
            "{subject} will keep at least {n} engineers allocated for the whole cycle.",
            "{subject} will close without escalating to the steering group.",
        ),
    },
}

VERIFICATION_TEXT = {
    "confirmed": "Target met as stated.",
    "failed": "Target missed; the gap was reported in the review.",
    "partial": "Partially met; only the first milestone landed on time.",
    "void": "Superseded by a scope change before the horizon.",
}


@dataclass(slots=True)
class DemoRow:
    """One synthetic prediction with its planned resolution."""

    statement: str
    confidence: float
    domain: str
    agent_id: str
    metric: str
    target: str
    horizon: str
    created_at: datetime
    outcome: str
    verified_at: datetime | None
    observed: str


class _Clock:
    """Callable clock used to backdate ledger events during seeding."""

    def __init__(self, current: datetime) -> None:
        self._current = current

    def __call__(self) -> datetime:
        return self._current

    def set(self, current: datetime) -> None:
        self._current = current


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #


def _iso_date(day: date) -> str:
    return day.isoformat()


def _build_rows(rng: random.Random, now: datetime, days: int) -> list[DemoRow]:
    """Generate the full synthetic history, deterministically."""
    total = rng.randint(MIN_PREDICTIONS, MAX_PREDICTIONS)
    resolved_share = rng.uniform(*RESOLVED_SHARE)
    low_share, high_share = RESOLVED_SHARE
    resolved = int(round(total * resolved_share))
    resolved = max(math.ceil(total * low_share), min(math.floor(total * high_share), resolved))
    resolved = max(1, min(total - 1, resolved))
    void_count = max(1, int(round(total * VOID_SHARE)))
    partial_count = max(1, int(round(total * PARTIAL_SHARE)))
    if void_count + partial_count >= resolved:
        partial_count = max(1, resolved // 4)
        void_count = max(1, resolved // 6)
    pending_count = total - resolved

    today = now.date()
    created_floor = now - timedelta(days=days)

    rows: list[DemoRow] = []
    plan: list[dict[str, Any]] = []

    for index in range(total):
        domain = DOMAINS[index % len(DOMAINS)]
        agent_id = AGENTS[(index + 1) % len(AGENTS)]
        profile = DOMAIN_PROFILES[domain]
        subject = profile["subjects"][rng.randrange(len(profile["subjects"]))]
        confidence = round(min(0.98, max(0.5, rng.triangular(0.55, 0.98, 0.82))), 2)

        created_at = created_floor + timedelta(
            seconds=rng.uniform(3600.0, max(7200.0, (now - created_floor).total_seconds() - 7200.0))
        )
        if created_at >= now - timedelta(hours=1):
            created_at = now - timedelta(hours=1, minutes=rng.randint(0, 90))
        created_at = _floor_second(created_at)

        plan.append(
            {
                "index": index,
                "domain": domain,
                "agent_id": agent_id,
                "subject": subject,
                "confidence": confidence,
                "created_at": created_at,
            }
        )

    # Resolve the schedule: which indices are pending, void, partial, decisive.
    order = list(range(total))
    rng.shuffle(order)
    pending_idx = set(order[:pending_count])
    resolved_order = [item for item in order if item not in pending_idx]
    void_idx = set(resolved_order[:void_count])
    partial_idx = set(resolved_order[void_count : void_count + partial_count])
    decisive_order = resolved_order[void_count + partial_count :]

    outcomes: dict[int, str] = {}
    for index in void_idx:
        outcomes[index] = "void"
    for index in partial_idx:
        outcomes[index] = "partial"
    for index in decisive_order:
        probability = min(0.95, max(0.03, plan[index]["confidence"] - 0.2))
        outcomes[index] = "confirmed" if rng.random() < probability else "failed"

    # Nudge the overconfidence gap into the target band by flipping decisive rows.
    _balance_overconfidence(plan, outcomes, decisive_order, rng)

    for item in plan:
        index = item["index"]
        pending = index in pending_idx
        outcome = "pending" if pending else outcomes[index]
        created_at: datetime = item["created_at"]

        if pending:
            horizon_day = _pending_horizon(rng, today)
            horizon = _iso_date(horizon_day)
            verified_at = None
            observed = ""
        else:
            horizon_day = created_at.date() + timedelta(days=rng.randint(10, 45))
            if horizon_day > today - timedelta(days=1):
                horizon_day = today - timedelta(days=rng.randint(1, 12))
            horizon = _iso_date(horizon_day)
            span = (now - created_at).total_seconds()
            offset = span * rng.uniform(0.25, 0.85)
            verified_at = _floor_second(min(now - timedelta(hours=1), created_at + timedelta(seconds=offset)))
            if verified_at <= created_at:
                verified_at = _floor_second(created_at + timedelta(minutes=45))
            observed = VERIFICATION_TEXT[outcome]

        statement = _render_statement(rng, item["domain"], item["subject"], horizon)
        rows.append(
            DemoRow(
                statement=statement,
                confidence=item["confidence"],
                domain=item["domain"],
                agent_id=item["agent_id"],
                metric=rng.choice(DOMAIN_PROFILES[item["domain"]]["metrics"]),
                target=item["subject"],
                horizon=horizon,
                created_at=created_at,
                outcome="pending" if pending else outcome,
                verified_at=verified_at,
                observed=observed,
            )
        )

    _ensure_due_rows(rows, rng, today)
    return rows


def _floor_second(value: datetime) -> datetime:
    """Drop sub-second precision so ISO timestamps stay stable."""
    return value.replace(microsecond=0)


def _pending_horizon(rng: random.Random, today: date) -> date:
    """Pick a past horizon for a due row or a nearby future horizon."""
    if rng.random() < 0.55:
        return today - timedelta(days=rng.randint(1, 22))
    return today + timedelta(days=rng.randint(7, 110))


def _render_statement(rng: random.Random, domain: str, subject: str, horizon: str) -> str:
    """Fill one statement template for the given domain and horizon."""
    profile = DOMAIN_PROFILES[domain]
    templates = profile["dated"] if horizon else profile["undated"]
    template = templates[rng.randrange(len(templates))]
    statement = template.format(
        subject=subject,
        pct=rng.choice((5, 8, 12, 15, 18, 20, 25, 30)),
        n=rng.choice((2, 3, 4, 6, 8)),
        date=horizon,
    )
    return statement[:1].upper() + statement[1:]


def _balance_overconfidence(
    plan: list[dict[str, Any]],
    outcomes: dict[int, str],
    decisive_order: Iterable[int],
    rng: random.Random,
) -> None:
    """Flip outcomes until mean confidence exceeds mean credit by about 0.2."""
    decisive = [item for item in decisive_order if outcomes[item] in {"confirmed", "failed"}]
    if not decisive:
        return
    credit = {"confirmed": 1.0, "failed": 0.0, "partial": 0.5, "void": None}
    scores = [
        (plan[item]["confidence"], credit[outcomes[item]]) for item in sorted(outcomes) if credit[outcomes[item]] is not None
    ]
    if not scores:
        return
    low, high = OVERCONFIDENCE_TARGET
    for _ in range(len(decisive)):
        mean_confidence = sum(pair[0] for pair in scores) / len(scores)
        mean_credit = sum(pair[1] for pair in scores) / len(scores)
        gap = mean_confidence - mean_credit
        if low <= gap <= high:
            return
        candidate = None
        if gap > high:
            candidate = next((item for item in decisive if outcomes[item] == "failed"), None)
            if candidate is not None:
                outcomes[candidate] = "confirmed"
        else:
            candidate = next((item for item in decisive if outcomes[item] == "confirmed"), None)
            if candidate is not None:
                outcomes[candidate] = "failed"
        if candidate is None:
            return
        decisive.remove(candidate)
        scores = [
            (plan[item]["confidence"], credit[outcomes[item]])
            for item in sorted(outcomes)
            if credit[outcomes[item]] is not None
        ]


def _ensure_due_rows(rows: list[DemoRow], rng: random.Random, today: date) -> None:
    """Guarantee a handful of pending rows whose horizon has already passed."""
    due = [
        row
        for row in rows
        if row.outcome == "pending" and row.horizon and date.fromisoformat(row.horizon) <= today
    ]
    if len(due) >= MIN_DUE_ROWS:
        return
    pending = [row for row in rows if row.outcome == "pending"]
    rng.shuffle(pending)
    for row in pending:
        if len(due) >= MIN_DUE_ROWS:
            break
        if row.horizon and date.fromisoformat(row.horizon) <= today:
            continue
        day = today - timedelta(days=rng.randint(1, 20))
        row.horizon = _iso_date(day)
        row.statement = _render_statement(rng, row.domain, row.target, row.horizon)
        due.append(row)


# --------------------------------------------------------------------------- #
# Database handling
# --------------------------------------------------------------------------- #


def _connect_readonly(path: Path) -> sqlite3.Connection:
    """Open an existing SQLite file read-only."""
    return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)


def _inspect(path: Path) -> dict[str, Any]:
    """Describe an existing database file and its demo provenance."""
    info: dict[str, Any] = {"sqlite": False, "veritygate": False, "events": 0, "predictions": 0, "seeded": 0}
    try:
        connection = _connect_readonly(path)
    except sqlite3.Error as exc:
        info["reason"] = f"cannot open the file as SQLite ({exc})"
        return info
    try:
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        info["sqlite"] = True
        if "events" not in tables:
            info["reason"] = "the file is SQLite but has no VerityGate events table"
            return info
        columns = {
            str(row[1]) for row in connection.execute("PRAGMA table_info(events)").fetchall()
        }
        if not {"event_type", "payload_json", "record_hash", "prev_hash"} <= columns:
            info["reason"] = "the events table does not match the VerityGate schema"
            return info
        info["veritygate"] = True
        info["events"] = int(
            connection.execute("SELECT COUNT(*) FROM events").fetchone()[0] or 0
        )
        rows = connection.execute(
            "SELECT payload_json FROM events WHERE event_type = 'prediction'"
        ).fetchall()
        for (payload,) in rows:
            info["predictions"] += 1
            try:
                data = json.loads(payload)
            except (TypeError, ValueError):
                continue
            if isinstance(data, dict) and (data.get("metadata") or {}).get("source") == SOURCE_TAG:
                info["seeded"] += 1
    except sqlite3.Error as exc:
        info["veritygate"] = False
        info["reason"] = f"the database could not be inspected ({exc})"
    finally:
        connection.close()
    return info


def _remove_database(path: Path) -> None:
    """Delete a ledger file together with its SQLite sidecar files."""
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(path) + suffix)
        if candidate.exists():
            candidate.unlink()


def prepare_target(path: Path, reset: bool, force: bool) -> int:
    """Validate the target path, returning a process exit code (0 means go)."""
    if path.exists() and path.stat().st_size > 0:
        if not reset:
            print(f"refusing to write: {path} already exists and is not empty", file=sys.stderr)
            print("pass --reset to replace a demo ledger", file=sys.stderr)
            return 2
        info = _inspect(path)
        if not info.get("veritygate"):
            reason = info.get("reason", "the file is not a VerityGate ledger")
            print(f"refusing to reset {path}: {reason}", file=sys.stderr)
            return 2
        predictions = int(info.get("predictions") or 0)
        seeded = int(info.get("seeded") or 0)
        if predictions and seeded < predictions and not force:
            print(
                f"refusing to reset {path}: {predictions - seeded} of {predictions} "
                "predictions were not written by this seeder",
                file=sys.stderr,
            )
            print("pass --force to delete it anyway", file=sys.stderr)
            return 2
        print(f"resetting {path} ({info.get('events', 0)} events removed)")
        try:
            _remove_database(path)
        except OSError as exc:
            print(f"cannot reset {path}: {exc}", file=sys.stderr)
            print(
                "close any process using the database (a running server or CLI) and retry",
                file=sys.stderr,
            )
            return 2
    elif path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    return 0


# --------------------------------------------------------------------------- #
# Seeding
# --------------------------------------------------------------------------- #


def seed(rows: list[DemoRow], path: Path, now: datetime) -> dict[str, Any]:
    """Write the rows to a fresh ledger using the injectable clock."""
    clock = _Clock(now)
    ledger = Ledger(path, clock=clock)
    try:
        for row in rows:
            clock.set(row.created_at)
            record = ledger.register_prediction(
                statement=row.statement,
                confidence=row.confidence,
                agent_id=row.agent_id,
                domain=row.domain,
                horizon=row.horizon,
                metric=row.metric,
                target=row.target,
                evidence_refs=[],
                metadata={"source": SOURCE_TAG, "seed": SEED},
                created_at=to_iso(row.created_at),
            )
            if row.outcome != "pending" and row.verified_at is not None:
                clock.set(row.verified_at)
                ledger.verify_prediction(
                    record.prediction_id,
                    row.outcome,
                    observed=row.observed,
                    verified_at=to_iso(row.verified_at),
                )
        clock.set(now)
        stats = _collect_stats(ledger, rows)
    finally:
        ledger.close()
    return stats


def _collect_stats(ledger: Ledger, rows: list[DemoRow]) -> dict[str, Any]:
    """Compute the summary printed after seeding."""
    statuses: dict[str, int] = {}
    for row in rows:
        statuses[row.outcome] = statuses.get(row.outcome, 0) + 1
    resolved = [row for row in rows if row.outcome != "pending"]
    pairs = [
        (row.confidence, {"confirmed": 1.0, "failed": 0.0, "partial": 0.5}[row.outcome])
        for row in resolved
        if row.outcome in {"confirmed", "failed", "partial"}
    ]
    mean_confidence = sum(pair[0] for pair in pairs) / len(pairs) if pairs else None
    mean_credit = sum(pair[1] for pair in pairs) / len(pairs) if pairs else None
    gap = (
        mean_confidence - mean_credit
        if mean_confidence is not None and mean_credit is not None
        else None
    )
    try:
        report = CalibrationEngine(ledger).report()
        brier = report.brier_score
        ece = report.ece
    except Exception:  # pragma: no cover - the summary must never fail a seed
        brier = None
        ece = None
    try:
        due = len(ledger.list_due())
    except Exception:  # pragma: no cover - defensive
        due = None
    if due is None:
        today = date.today()
        due = sum(
            1
            for row in rows
            if row.outcome == "pending" and row.horizon and date.fromisoformat(row.horizon) <= today
        )
    agents: dict[str, int] = {}
    domains: dict[str, int] = {}
    for row in rows:
        agents[row.agent_id] = agents.get(row.agent_id, 0) + 1
        domains[row.domain] = domains.get(row.domain, 0) + 1
    return {
        "total": len(rows),
        "statuses": statuses,
        "resolved": len(resolved),
        "due": due,
        "agents": agents,
        "domains": domains,
        "mean_confidence": mean_confidence,
        "mean_credit": mean_credit,
        "gap": gap,
        "brier": brier,
        "ece": ece,
        "counts": ledger.counts(),
    }


def _format_groups(values: dict[str, int]) -> str:
    """Render ``name=count`` pairs sorted by name."""
    return ", ".join(f"{key}={values[key]}" for key in sorted(values))


def print_summary(path: Path, stats: dict[str, Any], days: int, now: datetime) -> None:
    """Print a plain-text summary of the seeded ledger."""
    total = int(stats["total"])
    statuses: dict[str, int] = stats["statuses"]
    resolved = int(stats["resolved"])
    window_end = now.date().isoformat()
    window_start = (now.date() - timedelta(days=days)).isoformat()

    def share(value: int | None) -> str:
        if not value:
            return "0.0%"
        return f"{100.0 * value / total:.1f}%"

    def fixed(value: float | None, digits: int) -> str:
        return "-" if value is None else f"{value:.{digits}f}"

    print("VerityGate demo ledger seeded")
    print(f"  database        {path}")
    print(f"  seed            {SEED}")
    print(f"  window          {days} days ({window_start} to {window_end})")
    print(f"  agents          {_format_groups(stats['agents'])}")
    print(f"  domains         {_format_groups(stats['domains'])}")
    print(f"  predictions     {total}")
    print(f"  resolved        {resolved} ({share(resolved)})")
    for name in ("confirmed", "failed", "partial", "void", "pending"):
        value = int(statuses.get(name, 0))
        print(f"  {name:<15} {value} ({share(value)})")
    print(f"  due pending     {stats['due']}")
    print(f"  mean confidence {fixed(stats['mean_confidence'], 2)}")
    print(f"  accuracy        {fixed(stats['mean_credit'], 2)}")
    gap = stats["gap"]
    print(f"  overconfidence  {('+' if gap and gap > 0 else '')}{fixed(gap, 2)}")
    print(f"  brier           {fixed(stats['brier'], 4)}")
    print(f"  ece             {fixed(stats['ece'], 4)}")
    print("")
    print("Next steps:")
    print(f"  python -m veritygate.cli serve --db {path}")
    print("  then open http://127.0.0.1:8765/#/calibration")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Seed a deterministic VerityGate demo ledger.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--db", required=True, help="SQLite ledger file to create")
    parser.add_argument("--days", type=int, default=90, help="history window in days")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="replace an existing demo ledger instead of refusing to write",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="with --reset, delete a ledger that was not written by this seeder",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the seeder and return a process exit code."""
    args = parse_args(argv)
    if str(args.db).strip() == ":memory:":
        print("refusing to seed :memory:; pass a file path", file=sys.stderr)
        return 2
    if args.days < 1:
        print("--days must be at least 1", file=sys.stderr)
        return 2
    target = Path(args.db).expanduser().resolve()
    code = prepare_target(target, args.reset, args.force)
    if code:
        return code

    now = _floor_second(datetime.now(timezone.utc))
    rng = random.Random(SEED)
    rows = _build_rows(rng, now, args.days)
    stats = seed(rows, target, now)
    print_summary(target, stats, args.days, now)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
