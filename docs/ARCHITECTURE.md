# VerityGate Architecture

VerityGate turns an agent's prose into typed claims, blocks or rewrites
unsupported confidence, files every dated forecast in an append-only ledger,
and feeds the resulting calibration record back into the next prompt.

## System context

```mermaid
flowchart LR
    U[User or orchestrator] -->|prompt| A[Agent / LLM]
    A -->|draft| G[VerityGate gate]
    G -->|blocked or safe rewrite| U
    G -->|typed claims and violations| L[(Append-only ledger)]
    L -->|dated forecasts| V[Verification loop]
    V -->|confirmed / failed / partial / void| L
    L --> C[Calibration engine]
    C -->|Brier, ECE, reliability bins| O[Observatory and reports]
    C -->|calibration brief| P[Next system prompt]
    P --> A
```

The loop is deliberately local-first. The gate, ledger, statistics and web
observatory run on the operator's machine; no telemetry leaves the process.
An optional LLM judge is the only component that can make a network call, and
it is disabled by default.

## Request pipeline

```mermaid
sequenceDiagram
    autonumber
    participant O as Orchestrator
    participant E as Extractor
    participant D as Detectors
    participant G as Gate
    participant R as Rewriter
    participant L as Ledger
    participant C as Calibration

    O->>G: check(draft, policy, rewrite=True)
    G->>E: analyze(draft)
    E-->>G: claims, sentence offsets
    G->>D: detect(draft, claims)
    D-->>G: violations with spans, rule ids, severity
    G->>G: apply policy (block_at, actions, caps)
    alt violations and rewrite requested
        G->>R: rewrite(draft, violations)
        R-->>G: safe text, change count
        G->>D: re-detect(safe text)
        D-->>G: residual violations
    end
    G-->>O: GateResult(blocked, claims, violations, rewritten_text)
    O->>L: register_prediction(statement, confidence, horizon)
    Note over L: hash-chained append
    O->>L: verify_prediction(id, outcome)
    O->>C: report(agent_id)
    C-->>O: Brier, ECE, bins, brief
```

The gate is synchronous and dependency-free apart from its policy pack. The
ledger is the only stateful component. Calibration is a pure function over the
ledger's resolved predictions, which keeps scores reproducible and auditable.

## Modules

| Component | Responsibility | Key files |
|---|---|---|
| Extractor | Sentence segmentation, claim typing, forecast field recovery | `veritygate/extractor/` |
| Detectors | Six overclaim families, including probability and unit-aware contradictions, plus optional LLM judge | `veritygate/extractor/detectors.py` |
| Gate | Policy loading, violation aggregation, block decision, risk score | `veritygate/gate/engine.py` |
| Rewriter | Conservative, evidence-bounded rewrite that preserves stance | `veritygate/gate/rewriter.py` |
| Ledger | Append-only SQLite event log with a global SHA-256 chain, derived read projections and external anchors | `veritygate/ledger/store.py`, `veritygate/ledger/anchor.py` |
| Calibration | Brier, ECE, log loss, reliability bins, trend windows | `veritygate/calibration/metrics.py` |
| Feedback injector | Converts a calibration record into a short prompt block | `veritygate/calibration/feedback.py` |
| SDK | `VerityGate` facade, decorator, OpenAI-compatible wrapper with optional pre-request calibration injection | `veritygate/sdk.py` |
| CLI | `check`, `predict`, `verify`, `report`, `anchor`, `serve`, `demo` | `veritygate/cli.py` |
| MCP server | Four tools over newline-delimited JSON-RPC 2.0 stdio | `veritygate/mcp_server.py` |
| Web API | FastAPI endpoints consumed by the observatory | `veritygate/web/app.py` |
| Observatory | Four-view dark dashboard with hand-written SVG charts | `veritygate/web/static/` |
| Benchmark | 64 synthetic samples and a deterministic evaluator | `benchmarks/` |

## Ledger integrity

Every event stores the canonical JSON of its signing payload. The record hash
is:

```text
record_hash = sha256(prev_hash + "\n" + event_type + "\n" + canonical_json(payload))
```

The first event uses `prev_hash = "0" * 64`. A global sequence number defines
the chain order across predictions and verifications. SQLite triggers reject
`UPDATE` and `DELETE`; the Python API exposes no mutation method. `audit()`
recomputes the whole chain and reports the first broken sequence number instead
of raising.

Reads do not replay the event log. Two derived tables,
`predictions_projection` and `verifications_projection`, are written in the same
transaction as each event; `get_prediction`, `list_predictions`, `list_due` and
`counts` query those indexes. The event log remains the source of truth:
projections can be rebuilt at any time with `rebuild_projections()`, and
`audit()` compares every projection row against its event payload. A mismatch
is reported as a `projection:` error rather than silently healed.

Threat model: this design detects accidental corruption, hand-edited rows and
out-of-order appends. It does not protect against an attacker who can rewrite
the entire database and all hashes; that requires external anchoring. The
recommended practice is to publish the head hash of a periodic JSONL export in
a separate system (release notes, a signed commit, a timestamping service).

## External anchoring

`veritygate anchor export` writes two files:

- `ledger.jsonl`: the event log, one JSON object per line;
- `anchor.json`: event counts, the head hash, the genesis hash, the chain
  algorithm, the export size and the SHA-256 digest of the export bytes.

`veritygate anchor verify --anchor ... --export ...` runs offline. It
recomputes every record hash, every `prev_hash` link, the sequence order, the
head hash and the export digest. It returns a structured result and never
raises on malformed input, so an anchor can be published anywhere (release
notes, a timestamping service, another repository) and checked later without
the original machine. Truncating the newest events is detectable only relative
to a previously published anchor; that is the purpose of external anchoring.

## Calibration math

Given resolved pairs `(p_i, y_i)` where `y` is 1.0 for confirmed, 0.5 for
partial and 0.0 for failed (void is excluded):

```text
Brier       = mean((p_i - y_i)^2)
LogLoss     = mean(-(y_i ln p_i + (1 - y_i) ln(1 - p_i)))
ECE         = sum_b (n_b / N) * |accuracy_b - mean_confidence_b|
Bias        = mean(p_i) - mean(y_i)
```

Bins are equal width over `[0, 1]`, with `p = 1.0` in the last bin. Positive
bias means overconfidence. The feedback injector only speaks when at least
`min_samples` resolved predictions exist, so a three-sample history cannot
produce a dramatic-sounding verdict.

## Trust boundaries

1. The draft is untrusted text. Detectors never execute it, and the rewriter
   operates on spans, not on model-generated replacements.
2. Policy files are trusted configuration. Loading rejects unknown pattern
   names and out-of-range caps instead of silently ignoring them.
3. The ledger path is operator-controlled. The library defaults to
   `./.veritygate/ledger.db` and never writes to the home directory.
4. The optional LLM judge receives the draft text. Operators must opt in and
   are responsible for the provider's data handling.
5. The web server binds to loopback by default and has no authentication; it
   is an observability surface for a trusted local operator, not a public
   multi-tenant service.

## Design decisions

| Decision | Rationale |
|---|---|
| Rules first, LLM judge optional | Deterministic, offline, testable; an LLM cannot be the only line of defence |
| One claim per sentence | Spans stay exact and the UI can highlight without fuzzy matching |
| Forecast confidence capped per pattern | Encodes an evidence ceiling, not a vibe; monotonic and auditable |
| Rewrite instead of silent deletion | Preserves the author's stance while making uncertainty explicit |
| Global event chain instead of per-prediction rows | Simple to verify, simple to export, no hidden mutation path |
| Partial credit 0.5 | Standard forecasting convention; stated explicitly so scores are reproducible |
| Derived read projections | Keeps event-log auditing simple while making single-record reads and filters index-level |
| External anchor files | Turns the local hash chain into a publishable, offline-verifiable commitment without a service dependency |
| Vanilla frontend | No supply chain, no build step, no CDN; the dashboard works offline |
