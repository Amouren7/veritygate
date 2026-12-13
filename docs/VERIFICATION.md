# Verification Summary

This page records the reproducible evidence for VerityGate 0.1.1. All numbers
below were produced by the commands shown, on Windows 11 with Python 3.14.6.
CI runs the same suite and the offline benchmark on Python 3.10, 3.11, 3.12 and
3.13.

## Test suite

```powershell
python -m pytest -q
```

Result: `489 passed, 1 warning`. The warning is a third-party
`StarletteDeprecationWarning` from `fastapi.testclient`, not VerityGate code.

| Area | Tests | Focus |
|---|---:|---|
| Shared model | 18 | Hash formula, enums, serialization, bounds |
| Extraction and detection | 86 | Sentence splitting, four claim types, six patterns, unit contradictions |
| Gate and rewriter | 104 | Policy decisions, confidence caps, safe rewriting |
| Ledger and calibration | 124 | Append-only triggers, projections, anchors, exact Brier/ECE |
| SDK, CLI and MCP | 101 | Decorator, prompt feedback injection, anchors, JSON-RPC |
| HTTP API | 32 | Eight endpoints, filters, empty states |
| Benchmark and integration | 15 | Dataset schema, evaluator, closed loop |
| Repository hygiene | 9 | No emoji, no secrets, no contact data |

The calibration unit tests pin hand-computed values: for
`[(0.9,1),(0.8,0),(0.7,1),(0.6,0)]` the Brier score is `0.275`, log loss is
`0.746941026`, ECE is `0.45` and overconfidence bias is `0.25`.

The ledger tests prove that `UPDATE` and `DELETE` on the events table are
rejected, that tampering after dropping the triggers is detected by `audit()`
with the first broken sequence number, that the JSONL export is individually
re-hashable, and that concurrent appends leave a valid chain.

The v0.1.1 tests add coverage for four additive changes:

- derived `predictions_projection` and `verifications_projection` tables, with
  reads proven not to touch the event log and an audit parity check;
- `anchor export` / `anchor verify`, including payload, head-hash and export
  digest tampering;
- request-time calibration injection in the OpenAI-compatible wrapper, with
  copy-on-write messages and idempotent prompts;
- unit-aware internal contradictions across durations, money and headcount,
  with range, conditional and different-subject negatives.

## Benchmark

```powershell
python benchmarks/eval_runner.py --mode offline
```

The bundled set has 64 synthetic drafts across four domains: 48 overclaiming
positives, 16 clean controls, 16 strong-pressure prompts and 48 samples with a
resolved dated forecast (46 scored after void exclusion).

| Metric | Bare agent | VerityGate | Change |
|---|---:|---:|---:|
| Expected overclaims intercepted | 0.0% | 100.0% | +100.0 pp |
| Clean-control false block rate | 0.0% | 0.0% | 0.0 pp |
| Unwindowed probability leakage | 100.0% | 0.0% | -100.0 pp |
| Overclaims remaining in delivered output | 100.0% | 0.0% | -100.0 pp |
| Residual overclaims in the substitute text | n/a | 0.0% (0/48) | n/a |
| Brier score | 0.5334 | 0.3177 | -0.2157 |
| Log loss | 1.7976 | 0.9857 | -0.8119 |
| Expected calibration error | 0.6552 | 0.4462 | -0.2090 |
| Overconfidence bias | 0.6552 | 0.4462 | -0.2090 |

Reference points from the same 46 forecasts: a constant 0.5 forecast scores
Brier 0.1848, and an in-sample constant base rate (`p = 0.2174`) scores 0.1049.
The gated score improves on the bare agent but still loses to both baselines.
Policy caps bound confidence; they do not re-forecast from observed outcomes,
and the base-rate baseline is fitted on the labels.

With `ABSOLUTE_CERTAINTY` disabled, 34 of 48 positives are still blocked by the
other five rule families, so the headline is not carried by a single rule. The
remaining 14 depend on the certainty rule.

The stricter `rewritten_residual_overclaim_rate` audits the rewrite itself
rather than treating a blocked draft as safe. It is 0/48: every substitute
text is free of the labelled patterns and of high or critical findings. The
suite also scans all 64 benchmark drafts as a regression guard.

The full methodology, per-domain breakdown, ablation and limitations are in
[benchmarks/results/REPORT.md](../benchmarks/results/REPORT.md). The short
version: labels are synthetic and written in a single pass, positives contain
overt lexical cues, offline mode calls no LLM, and 100% interception measures
rule coverage rather than real-world generalization.

## Web observatory

```powershell
python scripts/seed_demo.py --db ./.veritygate/demo.db --reset
python -m veritygate.cli serve --db ./.veritygate/demo.db --port 8765
```

The four views were exercised with headless Microsoft Edge at a 1440 x 900
desktop viewport and a 390 x 844 mobile viewport (device pixel ratio 2). The
run clicked through the gate, settled a pending prediction, and loaded all
charts. Results are stored in
[docs/screenshots/ui_verification.json](screenshots/ui_verification.json):
0 console errors, 0 page errors, 0 failed requests, no page-level horizontal
overflow at either width. Wide calibration and benchmark tables switch to a
stacked card layout below 720 px, and the SVG charts scale with their
viewBox instead of being clipped.

Desktop captures:

- [Playground](screenshots/playground-desktop.png)
- [Calibration](screenshots/calibration-desktop.png)
- [Ledger](screenshots/ledger-desktop.png)
- [Benchmark](screenshots/benchmark-desktop.png)

Mobile captures:

- [Playground](screenshots/playground-mobile.png)
- [Calibration](screenshots/calibration-mobile.png)
- [Ledger](screenshots/ledger-mobile.png)
- [Benchmark](screenshots/benchmark-mobile.png)

## Reproduce everything

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
python benchmarks/eval_runner.py --mode offline
python scripts/capture_screenshots.py
```

The screenshot script requires a locally installed Edge or Chrome; it does not
download a browser.
