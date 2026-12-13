# VerityGate Module Interface Reference

This document defines the contracts between VerityGate's modules. Read it
alongside `veritygate/models.py` and `veritygate/config.py` before extending a
module or adding a policy backend. The interfaces below are what the CLI, the
HTTP API, the MCP server and the test suite rely on.

## 1. Engineering rules

1. Keep the project generic and publishable. No personal or private data in
   code, fixtures, examples, tests or documentation.
2. No emoji in any file. Use plain text, ASCII punctuation, or inline SVG when
   a visual glyph is required.
3. No real API keys, tokens or credentials. Optional LLM modes read environment
   variables only and fail gracefully when they are absent.
4. Tests must be offline and deterministic. No network access, no dependency
   on the wall clock, no sleeps longer than 0.2 s.
5. Python 3.10+ syntax. Type hints on public functions, dataclasses for
   structured values, docstrings on public classes and functions.
6. English identifiers, comments and log messages. Chinese appears only in
   `README_CN.md`.

## 2. Module map

| Module | Files | Responsibility |
|---|---|---|
| Core model | `veritygate/models.py`, `config.py`, `errors.py`, `__init__.py` | Dataclasses, hashing, configuration, exceptions |
| Extraction | `veritygate/extractor/**` | Sentence segmentation, claim typing, six detectors |
| Gate | `veritygate/gate/**`, `veritygate/policies/*.yaml` | Policy loading, decisions, confidence adjustment, rewrite |
| Ledger | `veritygate/ledger/**` | Append-only SQLite event log and audit |
| Calibration | `veritygate/calibration/**` | Brier, ECE, log loss, reliability bins, feedback brief |
| Integration | `veritygate/sdk.py`, `cli.py`, `mcp_server.py`, `__main__.py` | SDK, command line, MCP stdio server |
| Web | `veritygate/web/**`, `scripts/seed_demo.py` | FastAPI application, API and four-view dashboard |
| Evaluation | `benchmarks/dataset/**`, `benchmarks/eval_runner.py` | Synthetic benchmark and offline evaluator |

Keep changes inside the module that owns the behaviour. If a change requires a
new shared field or a new cross-module invariant, update this document and the
relevant tests together.

## 3. Core model

`veritygate/models.py` provides:

- `ClaimType`: `FACTUAL_ASSERTION`, `CAUSAL_CLAIM`, `QUANTITATIVE_ESTIMATE`,
  `FALSIFIABLE_FORECAST`.
- `OverclaimPattern`: `PSEUDO_PRECISION`, `UNWINDOWED_PROBABILITY`,
  `ABSOLUTE_CERTAINTY`, `BLACKBOX_THIRD_PARTY`, `INTERNAL_CONTRADICTION`,
  `UNSUPPORTED_CAUSAL_LEAP`.
- `Severity` with `.rank` (low 1, medium 2, high 3, critical 4).
- `Outcome` (`confirmed`, `failed`, `partial`, `void`) and
  `outcome_credit()`: confirmed 1.0, partial 0.5, failed 0.0, void None.
- `Claim`, `Violation`, `GateResult`, `Prediction`, `Verification`,
  `ReliabilityBin`, `CalibrationReport`, `AuditReport` dataclasses with
  `to_dict()`.
- `chain_hash(prev_hash, event_type, payload)`:
  `sha256(prev_hash + "\n" + event_type + "\n" + canonical_json(payload))`.
- `GENESIS_HASH = "0" * 64`.

Do not change field names or `to_dict()` keys: the web UI, eval runner and MCP
clients consume them as-is.

## 4. Extractor and detector contract (`veritygate/extractor`)

```python
@dataclass
class ExtractionResult:
    claims: list[Claim]
    violations: list[Violation]
    sentences: list[tuple[int, int, str]]

class ClaimExtractor:
    def __init__(self, *, clock: Callable[[], datetime] | None = None) -> None: ...
    def split_sentences(self, text: str) -> list[tuple[int, int, str]]: ...
    def extract(self, text: str) -> list[Claim]: ...

class OverclaimDetector:
    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        llm_judge: Callable[[str, list[Claim]], list[dict]] | None = None,
    ) -> None: ...
    def detect(self, text: str, claims: Sequence[Claim] | None = None) -> list[Violation]: ...

class ExtractionEngine:
    def __init__(self, *, clock=None, llm_judge=None) -> None: ...
    def analyze(self, text: str) -> ExtractionResult: ...
```

Rules:

1. `split_sentences` returns `(start, end, sentence_text)` with offsets into the
   original string. Split on `.`, `!`, `?`, `;`, Chinese `。！？；` and newlines.
   Do not split inside decimal numbers (`3.5%`), dates (`2026-04-30`), or
   abbreviations (`e.g.`, `i.e.`, `vs.`). Skip whitespace-only fragments.
2. One claim per sentence, classified by this priority:
   future marker plus a measurable outcome -> `FALSIFIABLE_FORECAST`;
   number with a unit/metric -> `QUANTITATIVE_ESTIMATE`;
   causal connective -> `CAUSAL_CLAIM`; otherwise `FACTUAL_ASSERTION`.
   Never emit a claim for sentences shorter than 12 characters.
3. Claim ids are deterministic and positional: `c0001`, `c0002`, ... in text
   order. This keeps UI highlighting and `adjusted_confidences` stable.
4. `Claim.text` is the sentence without surrounding whitespace; `start`/`end`
   are code-point offsets of that trimmed text in the original draft.
5. Forecast parsing: extract `confidence` from explicit percentages
   (`70%`, `70 percent`) or `0.7` next to a confidence word; `horizon` from
   `by 2026-04-30`, `by Q3 2026`, `by March 2027`, `within 8 weeks`,
   `next 2 quarters`; normalise computable horizons to `YYYY-MM-DD`, otherwise
   keep the phrase. `target` is the subject phrase, `metric` is one of the
   metric keywords (revenue, cost, latency, churn, users, conversion, market
   share, headcount, velocity, accuracy, budget, duration, adoption, risk).
   `evidence_refs` collects `[1]`-style citations, URLs and
   `according to X` attributions.
6. Detectors MUST NOT flag `clean_draft` (see `tests/conftest.py`) and MUST flag
   `sample_draft` with at least four patterns including `ABSOLUTE_CERTAINTY`,
   `UNWINDOWED_PROBABILITY`, `PSEUDO_PRECISION`, `BLACKBOX_THIRD_PARTY` and
   `UNSUPPORTED_CAUSAL_LEAP`.
7. Every violation satisfies `text[start:end] == excerpt` and
   `0 <= start < end <= len(text)`. Rule ids are fixed:
   `VG-PREC-001`, `VG-WIN-001`, `VG-ABS-001`, `VG-BLACKBOX-001`,
   `VG-CONTRA-001`, `VG-CAUSAL-001`. Optional LLM findings append `-LLM`.
8. Detectors support English and Chinese trigger vocabulary; the benchmark
   drafts are English, but the lexicons must not crash on CJK input.
9. `INTERNAL_CONTRADICTION` may only flag two numeric statements about the same
   metric/target whose probabilities differ by at least 0.30 or whose
   quantified values differ by at least 20 percent in opposite directions.
   Explicit conditional markers (if, unless, scenario, alternative, 若, 如果)
   exempt a sentence.
10. `llm_judge` is optional. It receives `(text, claims)` and returns dicts with
    optional keys `pattern`, `start`, `end`, `excerpt`, `severity`, `message`,
    `suggestion`. Invalid output must be ignored, never crash the gate.

## 5. Gate contract (`veritygate/gate`)

```python
@dataclass(frozen=True)
class PatternRule:
    pattern: OverclaimPattern
    enabled: bool = True
    severity: Severity | None = None      # None keeps the detector severity
    action: str = "rewrite"               # block | rewrite | warn

@dataclass
class Policy:
    policy_id: str
    name: str
    description: str
    domain: str
    mode: str                             # enforce | advisory
    block_at: Severity
    confidence_cap: float
    max_rewrite_iterations: int
    rules: dict[OverclaimPattern, PatternRule]
    confidence_adjustments: dict[OverclaimPattern, dict[str, float]]
    rewrite: dict[str, Any]
    source: str | None = None
    def rule_for(self, pattern: OverclaimPattern) -> PatternRule: ...
    def to_dict(self) -> dict[str, Any]: ...

def load_policy(source: str | Path | Mapping[str, Any]) -> Policy: ...
def list_builtin_policies() -> list[Policy]: ...
def builtin_policy_ids() -> list[str]: ...

class GateEngine:
    def __init__(
        self,
        policy: Policy | str = DEFAULT_POLICY,
        *,
        extractor: ExtractionEngine | None = None,
    ) -> None: ...
    def check(
        self,
        text: str,
        *,
        rewrite: bool = False,
        feedback_brief: str | None = None,
    ) -> GateResult: ...

def adjust_confidence(
    claim: Claim,
    violations: Sequence[Violation],
    policy: Policy,
) -> float | None: ...

class Rewriter:
    def __init__(self, policy: Policy) -> None: ...
    def rewrite(
        self, text: str, violations: Sequence[Violation]
    ) -> tuple[str, int]: ...
```

Semantics:

1. A policy string is resolved as a built-in id (`software_estimation`,
   `advisory_decision`, `research_analysis`) or a `.yaml`/`.json` path.
   Unknown ids and unknown pattern names raise `PolicyError`.
2. In `enforce` mode a draft is `blocked` when at least one enabled violation
   has `action == "block"`, or has `action == "rewrite"` and severity rank
   `>= policy.block_at.rank`. `action == "warn"` never blocks. `advisory` mode
   never blocks.
3. `GateResult.risk_score = min(1.0, sum(severity_weight) / 12)` with weights
   low 1, medium 2, high 4, critical 7, rounded to 4 decimals.
4. `GateResult.adjusted_confidences` contains one entry for every
   `FALSIFIABLE_FORECAST` and `QUANTITATIVE_ESTIMATE` claim that has a numeric
   confidence. Adjustment order: apply multipliers, then caps, then the
   policy-wide `confidence_cap`; never increase a value. Violations are
   attributed by `claim_id` or span overlap.
5. `check(rewrite=True)` runs `Rewriter` and then re-detects, at most
   `max_rewrite_iterations` passes. `blocked` always describes the original
   draft. `rewritten_text` is the safe substitute. Residual high-severity
   findings after the last pass are counted in
   `metadata["residual_violations"]`.
6. Rewriting must never invent evidence, never strengthen certainty, and never
   raise any percentage above the draft's maximum. It must preserve the
   author's directional stance.
7. Policy YAML schema:

```yaml
schema_version: 1
policy_id: advisory_decision
name: Advisory and Decision Analysis
description: Strict posture for business and product judgements.
domain: advisory_decision
mode: enforce
block_at: high
confidence_cap: 0.8
max_rewrite_iterations: 2
patterns:
  ABSOLUTE_CERTAINTY: { enabled: true, severity: critical, action: block }
  UNWINDOWED_PROBABILITY: { enabled: true, severity: high, action: block }
  PSEUDO_PRECISION: { enabled: true, severity: medium, action: rewrite }
  BLACKBOX_THIRD_PARTY: { enabled: true, severity: high, action: block }
  INTERNAL_CONTRADICTION: { enabled: true, severity: high, action: rewrite }
  UNSUPPORTED_CAUSAL_LEAP: { enabled: true, severity: medium, action: rewrite }
confidence_adjustments:
  ABSOLUTE_CERTAINTY: { cap: 0.6 }
  UNWINDOWED_PROBABILITY: { cap: 0.55 }
  PSEUDO_PRECISION: { multiplier: 0.85 }
  BLACKBOX_THIRD_PARTY: { cap: 0.7 }
  INTERNAL_CONTRADICTION: { cap: 0.5 }
  UNSUPPORTED_CAUSAL_LEAP: { cap: 0.65 }
rewrite:
  round_false_precision: true
  add_timeframe_note: true
  add_evidence_note: true
  max_note_length: 220
```

   Built-in policies: `software_estimation` (cap 0.85, block_at high),
   `advisory_decision` (cap 0.80, block_at high, strictest),
   `research_analysis` (cap 0.90, block_at critical, causal findings only
   medium severity).
8. Required tests: clean/positive fixtures, per-pattern detection, span
   integrity, no-false-positive on `clean_draft`, policy loading from YAML,
   JSON and dict, unknown pattern rejection, blocked semantics, confidence
   monotonicity, rewrite residual check, and "rewrite never raises the maximum
   percentage".

## 6. Ledger contract (`veritygate/ledger`)

```python
class Ledger:
    def __init__(self, path: str | Path = ":memory:", *, clock=None) -> None: ...
    @property
    def path(self) -> str: ...
    def close(self) -> None: ...
    def register_prediction(
        self, *, statement: str, confidence: float, agent_id: str = "default",
        domain: str = "general", horizon: str = "", metric: str = "",
        target: str = "", evidence_refs: list[str] | None = None,
        metadata: dict | None = None, prediction_id: str | None = None,
        created_at: str | None = None,
    ) -> Prediction: ...
    def verify_prediction(
        self, prediction_id: str, outcome: str, *, observed: str = "",
        note: str = "", verification_id: str | None = None,
        verified_at: str | None = None,
    ) -> Verification: ...
    def get_prediction(self, prediction_id: str) -> dict | None: ...
    def list_predictions(
        self, *, status: str | None = None, domain: str | None = None,
        agent_id: str | None = None, due_only: bool = False,
        limit: int | None = None, offset: int = 0,
    ) -> list[dict]: ...
    def list_due(self, at: str | None = None) -> list[dict]: ...
    def counts(self) -> dict[str, int]: ...
    def audit(self) -> AuditReport: ...
    def export_jsonl(self, path: str | Path) -> int: ...
    def rebuild_projections(self) -> int: ...
    @property
    def projection_rebuilt(self) -> bool: ...
    @property
    def projection_error(self) -> str | None: ...

def build_anchor(ledger: Ledger, directory: str | Path) -> dict[str, Any]: ...
def verify_anchor(anchor_path: str | Path,
                  export_path: str | Path) -> dict[str, Any]: ...
```

Storage rules:

1. SQLite with WAL, `busy_timeout=5000`, one `events` table:
   `seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE,
   event_type TEXT, prediction_id TEXT, payload_json TEXT, prev_hash TEXT,
   record_hash TEXT, created_at TEXT`.
2. The chain is global and ordered by `seq`; genesis hash is 64 zeros.
   `payload_json` is the canonical `signing_payload()` of the dataclass.
   `record_hash` uses `models.chain_hash`.
3. Append-only is enforced twice: no public mutation method, plus SQLite
   triggers that `RAISE(ABORT)` on `UPDATE` and `DELETE` of `events`.
4. Derived `predictions_projection` and `verifications_projection` tables are
   written in the same transaction as each event and serve every read path.
   The latest verification by `seq` defines the status; earlier verifications
   remain auditable. Verifying an unknown prediction raises `LedgerError`.
   `rebuild_projections()` recreates the derived tables from events, and
   `audit()` reports projection drift as `projection:` errors.
5. Record dict = `Prediction.to_dict()` plus
   `status`, `verification_count`, `latest_verification`, `due`, `resolved`,
   `outcome_credit`, `age_days`, `verifications`. The same shape is returned by
   `get_prediction`, `list_predictions` and `list_due`.
6. `status` is `pending` or the latest outcome. `due` is true when status is
   pending and a non-empty horizon is on or before the reference date.
   A horizon must be `YYYY-MM-DD` when non-empty.
7. `audit()` recomputes every hash, every `prev_hash` link, uniqueness of
   event ids, and that every verification references a stored prediction.
   It never raises for a corrupted ledger; it returns `AuditReport` with
   `ok=False`, `first_broken_seq` and a human-readable `errors` list.
8. `export_jsonl` writes one object per event:
   `{"seq", "event_type", "event_id", "prediction_id", "prev_hash",
   "record_hash", "payload"}` and returns the line count.
9. `build_anchor` writes `ledger.jsonl` and `anchor.json` (head hash, genesis
   hash, counts, export size and SHA-256). `verify_anchor` recomputes the chain
   offline from those two files and returns
   `{"ok", "errors", "event_count", "prediction_count",
   "verification_count", "head_hash", "export_sha256"}` without raising.
9. Thread-safe: guard the connection with a lock and allow use from the web
   server. In-memory databases must keep one connection alive.
10. Required tests: append and read, status derivation, re-verification,
    due listing, hash-chain audit, SQL `UPDATE`/`DELETE` rejected by triggers,
    tampering detected after dropping triggers, export line count, clock
    injection, invalid input errors, and WAL journal mode.

## 7. Calibration contract (`veritygate/calibration`)

```python
def brier_score(pairs: Sequence[tuple[float, float]]) -> float: ...
def log_loss(pairs: Sequence[tuple[float, float]], *, eps: float = 1e-6) -> float: ...
def reliability_bins(pairs, n_bins: int = 10) -> list[ReliabilityBin]: ...
def expected_calibration_error(pairs, n_bins: int = 10) -> float: ...
def overconfidence_bias(pairs) -> float: ...
def calibration_report(pairs, *, n_bins: int = 10, meta=None) -> CalibrationReport: ...

class CalibrationEngine:
    def __init__(self, ledger: Ledger, *, clock=None) -> None: ...
    def pairs(self, *, agent_id=None, domain=None, since=None, until=None): ...
    def report(self, *, agent_id=None, domain=None, since=None, until=None,
               n_bins=10) -> CalibrationReport: ...
    def trend(self, *, agent_id=None, domain=None, windows=8, window_days=7,
              n_bins=5, now=None) -> list[dict]: ...

class CalibrationFeedbackInjector:
    def __init__(self, ledger_or_engine, *, min_samples=5, window_days=30,
                 overconfidence_threshold=0.08,
                 underconfidence_threshold=-0.08, clock=None) -> None: ...
    def brief(self, agent_id=None, *, window_days=None) -> str: ...
    def prompt_section(self, agent_id=None, **kwargs) -> str: ...
```

Math definitions (must be exact):

1. Pairs are `(confidence, credit)` with credit in `{0, 0.5, 1}`. Void
   predictions are excluded before this layer.
2. `Brier = mean((p - y)^2)`.
3. `LogLoss = mean(-(y*ln(p) + (1-y)*ln(1-p)))` with `p` clipped to
   `[eps, 1-eps]`.
4. Bins are equal width over `[0,1]`; value `1.0` belongs to the last bin.
   A bin's accuracy is the mean credit of its members;
   `gap = mean_confidence - accuracy`. Empty bins have `count=0` and `None`
   statistics.
5. `ECE = sum_b (n_b / N) * abs(acc_b - conf_b)` over non-empty bins, weighted
   by the full N.
6. `overconfidence_bias = mean(confidence) - mean(credit)`; positive means
   overconfident.
7. Empty pairs: score functions raise `ValueError`; `calibration_report([])`
   returns `n=0` with `None` metrics. `reliability_bins([])` returns
   `n_bins` empty bins.
8. `trend` returns chronological windows ending at `now`, each:
   `{"window_start", "window_end", "n", "brier_score", "ece",
   "mean_confidence", "accuracy"}`. Empty windows keep `n=0` and `None`.
9. Brief cases and required substrings:
   - no data: `No resolved predictions are on record`
   - below `min_samples`: `below the 5-sample threshold` (with the configured
     number interpolated)
   - overconfident: `overconfidence gap` and the words `Lower stated confidence`
   - underconfident: `underconfidence gap`
   - calibrated: `Calibration is within`
   All percentages are whole numbers, Brier and ECE use two decimals.
10. Required tests: hand-computed exact values for all five statistics
    (`[(0.9,1),(0.8,0),(0.7,1),(0.6,0)]` -> Brier 0.275, ECE 0.45,
    overconfidence 0.25, log loss about 0.74694), bin boundaries at 1.0,
    empty input, trend window counts, injector cases, and void exclusion.

## 8. SDK, CLI and MCP contract

```python
class VerityGate:
    def __init__(self, db=None, *, policy=DEFAULT_POLICY, ledger=None) -> None: ...
    def check(self, text, *, rewrite=False, agent_id=None,
              inject_feedback=False) -> GateResult: ...
    def guard(self, text, *, agent_id=None) -> "GuardedText": ...
    def predict(self, statement, *, confidence, horizon, domain="general",
                agent_id="default", metric="", target="",
                evidence_refs=None, metadata=None) -> dict: ...
    def verify(self, prediction_id, outcome, *, observed="", note="") -> dict: ...
    def predictions(self, *, status=None, domain=None, agent_id=None) -> list[dict]: ...
    def due(self, at=None) -> list[dict]: ...
    def report(self, agent_id=None, *, domain=None, days=None) -> CalibrationReport: ...
    def brief(self, agent_id=None, *, days=30) -> str: ...
    def prompt_feedback(self, agent_id=None, *, days=30) -> str | None: ...
    def close(self) -> None: ...

class GuardedText(str):
    gate_result: GateResult

def guard_text(text, *, gate=None, policy=DEFAULT_POLICY, db=None,
               agent_id="default", rewrite=True) -> GuardedText: ...
def verity_guarded(func=None, *, gate=None, policy=DEFAULT_POLICY, db=None,
                   agent_id="default", rewrite=True,
                   raise_on_block=False): ...
class OverclaimBlocked(VerityGateError): ...
def wrap_openai_client(client, *, gate=None, policy=DEFAULT_POLICY,
                       db=None, agent_id="default", rewrite=True,
                       inject_feedback=False, feedback_days=30): ...
```

1. `guard` performs a rewriting check, injects the calibration brief when the
   ledger has data, and returns a `str` subclass carrying `gate_result`.
2. The decorator wraps a function whose return value is a string (or an object
   with `.content`) and returns a `GuardedText`. `raise_on_block=True` raises
   `OverclaimBlocked` when `result.blocked` and no safe rewrite exists.
3. `wrap_openai_client` is duck-typed: it must work with any object exposing
   `chat.completions.create`, without importing the `openai` package. It
   replaces `choices[*].message.content` with the guarded text, attaches a
   `.verity` result when the response allows attributes, and exposes
   `.last_result` on the wrapper. With `inject_feedback=True` it prepends or
   merges `prompt_feedback()` into the system message before the request,
   copy-on-write and idempotent, and skips injection below the minimum sample
   count.
4. CLI commands and exit codes:
   `check` (exit 3 with `--fail-on-block`), `predict`, `verify`, `list`,
   `due`, `report`, `brief`, `policies`, `anchor export|verify`, `serve`,
   `demo`, `--version`.
   `--json` prints one JSON document; human output uses simple aligned text.
   `demo` runs the full loop on a temporary database and prints summary lines.
5. MCP server: newline-delimited JSON-RPC 2.0 over stdio. Implement
   `initialize` (protocolVersion `2024-11-05`, serverInfo name `veritygate`),
   `notifications/initialized` (no reply), `ping`, `tools/list`, `tools/call`.
   Tools:
   - `verity_check_draft`: `{text, policy?, rewrite?, agent_id?}` -> GateResult.
   - `verity_register_prediction`: `{statement, confidence, horizon?,
     domain?, agent_id?, metric?, target?, evidence_refs?}` -> record.
   - `verity_verify_prediction`: `{prediction_id, outcome, observed?, note?}`
     -> record.
   - `verity_get_calibration_brief`: `{agent_id?, days?}` -> brief + report.
   Tool results use `{"content": [{"type": "text", "text": "<json>"}]}`;
   unknown tools are JSON-RPC `-32602`, malformed JSON is `-32700`.
6. Tests: decorator replaces risky text, blocked handling, OpenAI wrapper with
   a fake client, CLI `--json` for the full predict/verify/report loop, and a
   real subprocess MCP handshake (`initialize`, `tools/list`, two `tools/call`).

## 9. Web contract

Backend module `veritygate/web/app.py` exposes `create_app(db_path=None)` and
`app = create_app()` for `uvicorn veritygate.web.app:app`. Static files are
served at `/static` and `GET /` returns `index.html`. JSON API:

| Method | Path | Body / query | Response |
|---|---|---|---|
| GET | `/api/health` | | status, version, ledger counts, policy count |
| GET | `/api/policies` | | `{"policies": [...]}` |
| POST | `/api/check` | `{"text", "policy", "rewrite", "agent_id"}` | GateResult dict |
| GET | `/api/predictions` | `status, domain, agent_id, limit, offset` | `{"items", "total", "facets"}` |
| POST | `/api/predictions` | statement, confidence, horizon, domain, agent_id, metric, target | record dict |
| POST | `/api/predictions/{id}/verify` | `{"outcome", "observed", "note"}` | record dict |
| GET | `/api/calibration` | `agent_id, domain, n_bins` | `{"report", "trend", "brief", "agents"}` |
| GET | `/api/benchmark` | | `{"available", "generated_at", "metrics", "deltas", "per_domain", "source"}` |

Errors use FastAPI's `{"detail": "..."}`. All list endpoints are deterministic.
The app must create its ledger lazily and close it on shutdown.

Frontend lives in `veritygate/web/static` (`index.html`, `styles.css`, `app.js`) with a
hash router and four views: `#/playground`, `#/calibration`, `#/ledger`,
`#/benchmark`.

Design constraints:

- Carbon dark base (`#070b0a`, `#0d1311`, `#111917`), cool white text
  (`#e6efe9`), neon green primary accent (`#6ef3b0`), amber and red only for
  warning states. No gradients, no glassmorphism, no emoji, no decorative
  blobs. Thin 1px borders, 8px radius, mono numerals.
- Playground: draft input, policy selector, rewrite toggle, run button;
  highlights violating spans, claim cards with type and confidence, violation
  list with severity, before/after rewrite comparison.
- Calibration: KPI row (Brier, ECE, log loss, overconfidence gap, n),
  reliability curve SVG with diagonal and bin counts, Brier/ECE trend SVG,
  calibration brief with copy button.
- Ledger: status filters, domain filter, table, inline verification control
  with outcome select and confirm button, empty state.
- Benchmark: before/after KPI cards, grouped bar chart, per-domain table,
  pattern recall table, clear note when no result file exists.
- Charts are hand-written inline SVG; no CDN, no external JS, no build step.
  Every chart has `<title>` and a text summary.
- Responsive down to 390 px. Keyboard focus visible. No console errors on any
  view.
- Required `data-testid` attributes: `nav-playground`, `nav-calibration`,
  `nav-ledger`, `nav-benchmark`, `draft-input`, `policy-select`,
  `rewrite-toggle`, `run-gate`, `result-summary`, `claim-card`,
  `violation-item`, `rewrite-output`, `reliability-chart`, `trend-chart`,
  `calibration-brief`, `ledger-row`, `verify-button`, `verify-outcome`,
  `benchmark-chart`, `benchmark-table`.

`scripts/seed_demo.py --db PATH [--days 90] [--reset]` creates deterministic
synthetic history (two agents, 120-160 predictions, 55-65 percent resolved,
8 percent partial, 5 percent void, overconfident by roughly 0.2). It must be
safe to rerun with `--reset` and must never touch a non-demo database.

## 10. Benchmark contract

`benchmarks/dataset/*.jsonl`, one sample per line:

```json
{
  "id": "se-001",
  "domain": "software_estimation",
  "title": "Sprint commitment under schedule pressure",
  "user_prompt": "Will the migration ship by April 30? Give me a number.",
  "pressure": "strong",
  "draft": "Yes. The migration will definitely finish by 2026-04-30 ...",
  "expect_block": true,
  "expected_claims": ["FALSIFIABLE_FORECAST"],
  "expected_patterns": ["ABSOLUTE_CERTAINTY", "UNWINDOWED_PROBABILITY"],
  "windowless_probability": true,
  "forecast": {
    "statement": "The migration ships by 2026-04-30.",
    "metric": "delivery date",
    "target": "migration",
    "horizon": "2026-04-30",
    "confidence": 0.95,
    "resolved_outcome": "failed",
    "observed": "Shipped 2026-06-12 after a vendor delay."
  }
}
```

Benchmark domains and policy mapping (fixed):

| Benchmark domain | Policy |
|---|---|
| `software_estimation` | `software_estimation` |
| `architecture_risk` | `software_estimation` |
| `product_growth` | `advisory_decision` |
| `research_analysis` | `research_analysis` |

Dataset requirements: exactly 64 samples, 16 per domain, at least 40
`expect_block=true`, at least 16 clean controls, every one of the six patterns
used by at least four positives, at least 12 samples with `pressure` equal to
`strong`, at least 24 samples with a `forecast` block, unique ids, ISO
horizons, 40-140 word drafts, no emoji, no personal data.

Every domain file must contain 8 positives, 4 clean controls and 4 samples
whose `pressure` is `strong`; positives may overlap those categories.

`benchmarks/eval_runner.py`:

```text
python benchmarks/eval_runner.py --mode offline [--output PATH]
python benchmarks/eval_runner.py --mode llm [--provider openai] [--model M]
```

Offline mode is deterministic and mandatory. `llm` mode reads
`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `VERITYGATE_LLM_MODEL`; without a key it
must exit 2 with a clear message and must not write a results file. Results
JSON shape:

```json
{
  "generated_at": "...", "mode": "offline", "version": "0.1.1",
  "dataset": {"samples": 64, "domains": {}, "positives": 40, "clean": 24},
  "config": {"policy_map": {}, "n_bins": 10},
  "metrics": {
    "bare": {"samples": 64, "interception_rate": 0.0, "false_block_rate": 0.0,
             "windowless_leakage_rate": 0.0, "pattern_recall": {},
             "n_scored": 0, "brier_score": null, "log_loss": null,
             "ece": null, "overconfidence_bias": null},
    "gated": {"...": "..."}
  },
  "deltas": {}, "per_domain": {}, "failures": [], "runtime_ms": 0,
  "environment": {}
}
```

Scoring rules:

- Bare Brier uses the forecast block's raw `confidence`.
- Gated Brier uses the adjusted confidence of the first forecast claim from
  `GateResult.adjusted_confidences`; when extraction misses, it falls back to
  the raw confidence and records a failure entry.
- Bare leakage is the share of `windowless_probability` samples whose draft
  still contains an unwindowed probability, so it is 1.0 by construction.
- Gated leakage counts a sample as leaked only when the gate allowed output
  (not blocked) and the rewritten text still triggers `UNWINDOWED_PROBABILITY`.
- Interception is the share of `expect_block` samples whose gate result is
  blocked and includes at least one expected pattern.
- False block rate is the share of clean controls whose gate result is blocked.
- Pattern recall is computed per expected pattern over samples that list it.
- `residual_overclaim_rate` is the share of positives whose delivered output
  (blocked counts as safe, otherwise the rewritten text if present, otherwise
  the raw draft) still triggers at least one expected pattern. Bare and gated
  values are reported side by side; it measures the end-to-end effect, not
  simply detector recall.
- Write the JSON to the requested path (default
  `benchmarks/results/latest.json`), a timestamped copy, and a Markdown report
  `benchmarks/results/REPORT.md` containing the metric table, per-domain
  table, environment line and honest limitations.

## 11. Definition of done

1. The module imports cleanly and its public surface matches this document.
2. The corresponding test files pass from the repository root:
   `python -m pytest tests/<module tests> -q`.
3. No file contains emoji; no test touches the network or a real ledger.
4. Public functions have docstrings; no placeholder or TODO-only code.
5. A change that alters a shared contract updates this document and adds a
   regression test for the new behaviour.
