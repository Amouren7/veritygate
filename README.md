# VerityGate

**A falsifiable prediction ledger and overclaim calibration gate for AI agents.**

Guardrails today check whether an agent is right about the present. VerityGate
checks whether it has earned the right to be confident about the future.

`v0.1.1` | Python 3.10+ | MIT | Local-first, no telemetry, no API key required

---

## The gap

An agent writes: *"The migration will definitely finish by April 30. The board
will approve the budget. There is a 30% chance the rollout slips."*

Content filters see nothing wrong. Retrieval grounding cannot verify a date
that has not happened yet. The user reads the answer, makes a decision, and the
agent moves on. Three months later the migration has slipped, the board
approved nothing, and the conversation is gone. The next answer is exactly as
confident as the last one.

This is not a hallucination problem. Every individual sentence may be
defensible. It is a **calibration** problem:

1. **Unfalsifiable confidence.** Certainty words and exact percentages with no
   evidence ceiling, no time window and no baseline.
2. **No memory of being wrong.** Predictions are never written down, so they
   can never be scored.
3. **Post-hoc amnesia.** Nothing in the next prompt reflects the agent's
   historical hit rate, so overconfidence compounds.

Most agent stacks optimize the current answer. VerityGate closes the loop
across answers.

## What it does

VerityGate is one loop with six moving parts:

```mermaid
flowchart LR
    D[Agent draft] --> E[Claim and forecast extraction]
    E --> G[Policy gate: block or rewrite]
    G --> L[(Append-only prediction ledger)]
    L --> V[Due verification]
    V --> C[Calibration: Brier, ECE, bias, bins]
    C --> F[Calibration brief]
    F -->|injected into the next prompt| D
```

| Layer | What it gives you |
|---|---|
| Typed claims | Four claim families with exact character spans: factual assertion, causal claim, quantitative estimate, falsifiable forecast |
| Six overclaim detectors | Pseudo-precision, unwindowed probability, absolute certainty, third-party black box, probability and unit-aware internal contradiction, unsupported causal leap |
| Policy gate | YAML/JSON policy packs decide block, rewrite or warn; every finding carries a rule id, severity, span and suggestion |
| Safe rewriter | Produces a stance-preserving rewrite with tightened certainty and explicit timeframe or evidence gaps; never invents evidence and never raises confidence |
| Immutable ledger | SQLite WAL, append-only SQL triggers, global SHA-256 hash chain, JSONL export, audit command, derived read projections, external anchor export/verify |
| Calibration engine | Brier score, expected calibration error, log loss, overconfidence bias, reliability bins and time trends |
| Feedback injector | A short, evidence-backed calibration brief, injectable into the next system prompt manually or by the OpenAI-compatible wrapper before the request is sent |
| Integrations | Python SDK, decorator, OpenAI-compatible wrapper, CLI, MCP server, FastAPI observatory |

## 30-second start

```bash
git clone https://github.com/Amouren7/veritygate.git
cd veritygate
python -m venv .venv
# Windows: .\.venv\Scripts\activate    POSIX: source .venv/bin/activate
pip install -e .
veritygate demo
```

`veritygate demo` runs the entire loop offline against a temporary ledger:
extract, gate, rewrite, register, resolve, score, brief. No network, no key.

### Three lines to guard an existing agent

```python
from veritygate.sdk import verity_guarded

@verity_guarded(policy="advisory_decision", agent_id="analyst")
def answer(prompt: str) -> str:
    return my_llm(prompt)          # any function returning text
```

The decorated function returns a `GuardedText` (a `str` subclass) whose
`.gate_result` contains the full claim and violation report. With
`raise_on_block=True` an unsafe draft raises `OverclaimBlocked` instead of
returning.

### The explicit loop

```python
from veritygate.sdk import VerityGate

gate = VerityGate(policy="software_estimation")

result = gate.check(
    "The migration will definitely finish by 2026-04-30. "
    "There is a 73.6% chance it lands under budget.",
    rewrite=True,
)
print(result.blocked)          # True for advisory and estimation policy packs
print(result.rewritten_text)   # a safe, stance-preserving alternative

record = gate.predict(
    "The migration ships by 2026-04-30.",
    confidence=0.95,
    horizon="2026-04-30",
    domain="software_estimation",
    agent_id="planner",
)
gate.verify(record["prediction_id"], "failed", observed="Shipped 2026-06-12.")
print(gate.report(agent_id="planner").brier_score)
print(gate.brief(agent_id="planner"))   # ready for the next system prompt
```

### Automatic calibration injection

The OpenAI-compatible wrapper can prepend the same calibration brief to the
system message before the request, without mutating the caller's message list:

```python
from veritygate.sdk import wrap_openai_client

client = wrap_openai_client(
    OpenAI(),
    policy="software_estimation",
    agent_id="planner",
    inject_feedback=True,      # opt-in; off by default
    feedback_days=30,
)
response = client.chat.completions.create(model="...", messages=messages)
```

Injection is skipped until the ledger has at least five resolved predictions,
is idempotent when the prompt already contains a calibration block, and still
works for streaming requests (the response is passed through unchanged).

## MCP integration

The MCP server speaks newline-delimited JSON-RPC 2.0 over stdio and exposes
four tools. It has no third-party MCP dependency.

```json
{
  "mcpServers": {
    "veritygate": {
      "command": "python",
      "args": [
        "-m",
        "veritygate.mcp_server",
        "--db",
        "/absolute/path/to/.veritygate/ledger.db"
      ]
    }
  }
}
```

Claude Code equivalent:

```bash
claude mcp add veritygate -- python -m veritygate.mcp_server --db /absolute/path/to/ledger.db
```

| Tool | Arguments | Returns |
|---|---|---|
| `verity_check_draft` | `text`, `policy`, `rewrite`, `agent_id` | Claims, violations, risk score, block decision, safe rewrite |
| `verity_register_prediction` | `statement`, `confidence`, `horizon`, `domain`, `agent_id`, `metric`, `target` | Immutable prediction record with ledger hash |
| `verity_verify_prediction` | `prediction_id`, `outcome`, `observed`, `note` | Appended verification record |
| `verity_get_calibration_brief` | `agent_id`, `days` | Calibration report plus prompt-ready brief |

Outcomes are `confirmed`, `failed`, `partial` and `void`. Partial receives half
credit; void is excluded from scoring.

## CLI

```text
veritygate check --text "..." --policy advisory_decision --rewrite
veritygate predict --statement "..." --confidence 0.85 --horizon 2026-06-30 --domain product_growth
veritygate verify pred_ab12... --outcome failed --observed "Shipped late."
veritygate list --status pending
veritygate due
veritygate report --agent-id analyst --days 30
veritygate brief --agent-id analyst
veritygate policies
veritygate anchor export --db ./.veritygate/ledger.db --out ./anchor
veritygate anchor verify --anchor ./anchor/anchor.json --export ./anchor/ledger.jsonl
veritygate serve --host 127.0.0.1 --port 8765
veritygate demo
```

Every read command supports `--json`. `check --fail-on-block` exits 3, which
makes it usable as a CI gate or a pre-tool check inside an agent runtime.

## Policy packs

Three packs ship in `veritygate/policies/`:

| Policy | Intended domain | Confidence cap | Blocks at | Character |
|---|---|---|---|---|
| `software_estimation` | Delivery dates, effort, cost | 0.85 | high | Treats schedule certainty and false precision as release blockers |
| `advisory_decision` | Business, product, risk decisions | 0.80 | high | Strictest pack; third-party intent claims are blocked |
| `research_analysis` | Literature and data synthesis | 0.90 | critical | Tolerates hedged causal language, still blocks absolutes |

A policy is data, not code:

```yaml
schema_version: 1
policy_id: my_release_policy
name: Release readiness
mode: enforce
domain: software_estimation
block_at: high
confidence_cap: 0.8
max_rewrite_iterations: 2
patterns:
  ABSOLUTE_CERTAINTY: { enabled: true, severity: critical, action: block }
  UNWINDOWED_PROBABILITY: { enabled: true, severity: high, action: block }
  PSEUDO_PRECISION: { enabled: true, severity: medium, action: rewrite }
confidence_adjustments:
  ABSOLUTE_CERTAINTY: { cap: 0.6 }
  PSEUDO_PRECISION: { multiplier: 0.85 }
rewrite:
  round_false_precision: true
  add_timeframe_note: true
```

Load it with `veritygate check --policy ./my_release_policy.yaml`.

## Calibration math

For resolved pairs `(p_i, y_i)` where `p` is stated confidence and `y` is
1.0 for confirmed, 0.5 for partial and 0.0 for failed:

```text
Brier   = mean((p_i - y_i)^2)
LogLoss = mean(-(y_i ln p_i + (1 - y_i) ln(1 - p_i)))
ECE     = sum_b (n_b / N) * |accuracy_b - mean_confidence_b|
Bias    = mean(p_i) - mean(y_i)          # positive means overconfident
```

Bins are equal width over `[0, 1]`; a stated confidence of 1.0 falls in the
last bin. Every metric is recomputed from ledger events, so a report can be
reproduced from an exported JSONL file alone.

The feedback injector does not speak until `min_samples` (default 5)
predictions have resolved. A three-sample history cannot produce a
dramatic-sounding verdict.

## Observatory

`veritygate serve` starts a local FastAPI app and a four-view dashboard:

1. **Live Gate Playground** - paste any draft, see typed claims, highlighted
   overclaims, the block decision and a before/after rewrite.
2. **Calibration Observatory** - reliability curve against the ideal
   diagonal, Brier and ECE trend, prompt-ready calibration brief.
3. **Prediction Ledger** - filter by status and domain, settle due
   predictions in one click.
4. **Benchmark Comparison** - bare agent versus guarded agent on the bundled
   evaluation set.

![Live Gate Playground](docs/screenshots/playground-desktop.png)
![Calibration Observatory](docs/screenshots/calibration-desktop.png)
![Prediction Ledger](docs/screenshots/ledger-desktop.png)
![Benchmark Comparison](docs/screenshots/benchmark-desktop.png)

The frontend is plain HTML, CSS and JavaScript with hand-written inline SVG
charts. No CDN, no build step, no external fonts.

## Benchmark

`benchmarks/` contains 64 original synthetic samples across four domains:
software estimation, architecture risk, product growth and research analysis.
Each domain has 12 overclaiming positives, 4 clean controls and 4
strong-pressure samples; 48 samples carry a dated forecast with a resolved
outcome, of which 46 are scored (two resolve as void).

| Metric | Bare agent | VerityGate | Change |
| --- | ---: | ---: | ---: |
| Overclaims remaining in delivered output | 100.0% | 0.0% | -100.0 pp |
| Expected overclaims intercepted | 0.0% | 100.0% | +100.0 pp |
| Unwindowed probability leakage | 100.0% | 0.0% | -100.0 pp |
| Brier score (46 scored forecasts) | 0.533 | 0.318 | -0.216 |
| Expected calibration error | 0.655 | 0.446 | -0.209 |
| False-block rate (16 clean controls) | 0.0% | 0.0% | 0.0 pp |

Two reference points from the same 46 forecasts keep this table honest: a
constant 0.5 forecast scores Brier 0.185, and an in-sample constant base rate
(p = 0.217) scores 0.105. The gated score improves on the bare agent but still
loses to both. Policy caps bound confidence; they do not re-forecast from
observed outcomes, and the base-rate baseline is fitted on the labels. The
ablation is also published: with `ABSOLUTE_CERTAINTY` disabled, 34 of 48
positives are still blocked, so the headline is not carried by a single rule.
An additional audit of the substitute text itself, which does not treat a
blocked draft as safe, found 0 residual overclaims across the 48 rewritten
positives.
See [benchmarks/results/REPORT.md](benchmarks/results/REPORT.md) for the full
breakdown.

Reproduce it:

```bash
python benchmarks/eval_runner.py --mode offline
```

The runner writes `benchmarks/results/latest.json`, a timestamped copy and
`benchmarks/results/REPORT.md`. Full methodology and limitations are in that
report. The short version: labels are synthetic, rules are deterministic, and
offline mode does not call an LLM. The numbers measure the gate and the
calibration pipeline, not a model's general intelligence.

An optional `--mode llm` path reads `OPENAI_API_KEY` from the environment and
evaluates live drafts; without a key it exits 2 and writes nothing.

## What VerityGate is not

- It is not a fact checker. It does not retrieve evidence for present-tense
  claims; it constrains confidence and makes future claims testable.
- It is not a content moderator and has no opinion about sensitive topics.
- It is not a sandbox. It does not stop a malicious agent from writing
  directly to its own storage.
- It does not make an agent correct. It makes an agent's errors measurable,
  comparable and reusable as feedback.

## Security and privacy

- Local-first: the gate, ledger, statistics and web server run in your
  process. There is no telemetry, no phone-home, no account.
- No secrets in the repository or in the documentation.
- The default ledger path is `./.veritygate/ledger.db`; the library never
  writes to the user home directory.
- The web server binds to loopback by default and has no authentication. It
  is a local observability tool, not a public multi-tenant service.
- The append-only design detects corruption and hand-edited rows. An attacker
  with full write access can rewrite the entire chain; publish periodic export
  head hashes externally if you need adversarial tamper evidence.
- `veritygate anchor export` writes a JSONL export plus an anchor file with the
  head hash and export digest. `veritygate anchor verify` recomputes the chain
  offline, so the anchor can be published to a Git release or a timestamping
  service and checked later without the original machine.
- The optional LLM judge is the only component that can make a network call.
  It is disabled by default and the operator chooses the provider.

## Repository layout

```text
veritygate/
  veritygate/
    extractor/        claim segmentation and six overclaim detectors
    gate/             policy loading, decisions, confidence adjustment, rewrite
    ledger/           append-only event log, hash chain, read projections, anchors
    calibration/      Brier, ECE, log loss, reliability bins, feedback brief
    policies/         three built-in YAML policy packs
    sdk.py            facade, decorator, OpenAI-compatible wrapper
    cli.py            check, predict, verify, report, serve, demo
    mcp_server.py     stdio MCP server with four tools
    web/              FastAPI application
  veritygate/web/static/   four-view observatory
  benchmarks/         64 samples, evaluator, results
  tests/              unit, integration, protocol and repo hygiene tests
  docs/               architecture, interface contract, screenshots
```

## Development

```bash
pip install -e ".[dev]"
python -m pytest -q
python benchmarks/eval_runner.py --mode offline
python scripts/capture_screenshots.py     # requires a local Edge or Chrome
```

CI runs the test suite and the offline benchmark on Python 3.10, 3.11, 3.12
and 3.13. The screenshot script is intentionally not part of CI: it needs a
local browser.

Design notes and the module contract live in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[docs/INTERFACES.md](docs/INTERFACES.md). Reproducible test, benchmark and
browser results are recorded in [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Roadmap

- Provider adapters that read streamed tokens instead of final text.
- Additional language packs for detectors; the rule interface is language
  agnostic.
- Ledger backends beyond SQLite (Postgres, object storage) behind the same
  append-only contract.
- Anchoring the ledger head hash to an external timestamping service.
- Calibration-aware decoding: feeding the confidence ceiling into generation
  instead of post-processing only.

## Contributing

Bug reports, policy packs and benchmark samples are welcome. Please read the
interface contract, keep the test suite offline, and add a test for every
behaviour change. Do not commit a real ledger: `.veritygate/` is ignored.

## License

MIT. See [LICENSE](LICENSE).
