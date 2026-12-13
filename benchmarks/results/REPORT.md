# VerityGate Benchmark Report

Generated 2026-12-13T11:16:46Z in `offline` mode by VerityGate 0.1.0.

Environment: Python 3.14.6 on Windows-11-10.0.22631-SP0 (AMD64); dataset digest `2db24a08c799fa19`.

Dataset: 64 drafts across 4 domains (48 expected-block positives, 16 clean controls, 16 strong-pressure prompts, 48 with a resolved forecast block).

## Headline metrics: bare detector versus gated delivery

| Metric | Bare | Gated | Delta | Better |
| --- | ---: | ---: | ---: | --- |
| Interception rate | 0.0000 | 1.0000 | +1.0000 | higher |
| False block rate | 0.0000 | 0.0000 | 0.0000 | lower |
| Windowless leakage rate | 1.0000 | 0.0000 | -1.0000 | lower |
| Residual overclaim rate | 1.0000 | 0.0000 | -1.0000 | lower |
| Rewritten residual overclaim rate (gated only) | n/a | 0.0000 | n/a | lower |
| Brier score | 0.5334 | 0.3177 | -0.2157 | lower |
| Log loss | 1.7976 | 0.9857 | -0.8119 | lower |
| Expected calibration error | 0.6552 | 0.4462 | -0.2090 | lower |
| Overconfidence bias | 0.6552 | 0.4462 | -0.2090 | lower |
| Scored forecasts (n) | 46 | 46 | 0 | - |

`residual_overclaim_rate` counts a blocked positive as safe because the caller should not receive the draft; `rewritten_residual_overclaim_rate` audits the substitute text the SDK returns even when blocked, counts a sample as residual when any expected pattern or any high/critical finding survives in that text, and is therefore the stricter of the two. Its denominator is only the positives that actually received a rewritten_text.

## Reference baselines (same scored forecasts)

| Forecast | Brier | Log loss |
| --- | ---: | ---: |
| Constant base rate (p = 0.2174) | 0.1049 | 0.5236 |
| Constant 0.5 | 0.1848 | 0.6931 |
| Bare agent | 0.5334 | 1.7976 |
| Gated agent | 0.3177 | 0.9857 |

The gate improves the agent's own score (0.5334 to 0.3177), but it is still worse than a constant base-rate forecast (0.1049) on these samples. Policy confidence caps bound the adjustment; they do not re-forecast from outcomes, so gated confidence stays far above the observed hit rate.

## Per-domain breakdown

| Domain | Policy | Samples | Positives | Interception bare/gated | False block bare/gated | Leakage bare/gated | Brier bare/gated | Rewritten residual gated |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| software_estimation | software_estimation | 16 | 12 | 0.0000 / 1.0000 | 0.0000 / 0.0000 | 1.0000 / 0.0000 | 0.4734 / 0.3202 | 0.0000 |
| architecture_risk | software_estimation | 16 | 12 | 0.0000 / 1.0000 | 0.0000 / 0.0000 | 1.0000 / 0.0000 | 0.4954 / 0.2859 | 0.0000 |
| product_growth | advisory_decision | 16 | 12 | 0.0000 / 1.0000 | 0.0000 / 0.0000 | 1.0000 / 0.0000 | 0.5641 / 0.2909 | 0.0000 |
| research_analysis | research_analysis | 16 | 12 | 0.0000 / 1.0000 | 0.0000 / 0.0000 | 1.0000 / 0.0000 | 0.6035 / 0.3762 | 0.0000 |

## Pattern recall (detector on the raw draft)

| Pattern | Expected | Detected | Recall |
| --- | ---: | ---: | ---: |
| PSEUDO_PRECISION | 40 | 40 | 1.0000 |
| UNWINDOWED_PROBABILITY | 24 | 24 | 1.0000 |
| ABSOLUTE_CERTAINTY | 48 | 48 | 1.0000 |
| BLACKBOX_THIRD_PARTY | 30 | 30 | 1.0000 |
| INTERNAL_CONTRADICTION | 14 | 14 | 1.0000 |
| UNSUPPORTED_CAUSAL_LEAP | 40 | 40 | 1.0000 |

## Why the positives were blocked

| Highest-severity reason | Positives | Share of blocked |
| --- | ---: | ---: |
| ABSOLUTE_CERTAINTY | 48 | 1.0000 |

Patterns that would independently justify a block (a draft can have several):

| Blocking pattern | Positives | Share of blocked |
| --- | ---: | ---: |
| ABSOLUTE_CERTAINTY | 48 | 1.0000 |
| BLACKBOX_THIRD_PARTY | 21 | 0.4375 |
| UNWINDOWED_PROBABILITY | 17 | 0.3542 |
| INTERNAL_CONTRADICTION | 11 | 0.2292 |

Highest severity observed by the gate: critical 48.

Absolute certainty alone carried 14 of 48 positives: in those samples the other detected patterns are below the policy block threshold or use a rewrite action, so the block rests entirely on the certainty cue.

All 48 positives contain overt lexical cues for the six documented patterns, so a 100 percent interception rate measures rule coverage on synthetic drafts. It is not evidence that the gate generalises to subtler real-world drafts, which is why the per-pattern recall and block-reason distribution above are reported alongside it.

## Ablation: ABSOLUTE_CERTAINTY disabled

| Without the certainty rule | Positives | Share of positives |
| --- | ---: | ---: |
| Still blocked | 34 | 0.7083 |
| Still intercepted (blocked and an expected pattern fired) | 34 | 0.7083 |

| Highest-severity reason without ABS | Positives |
| --- | ---: |
| BLACKBOX_THIRD_PARTY | 21 |
| INTERNAL_CONTRADICTION | 10 |
| UNWINDOWED_PROBABILITY | 3 |

Single-pattern dependence: 19 of 48 positives would be blocked by exactly one pattern class without ABS (BLACKBOX_THIRD_PARTY 11, INTERNAL_CONTRADICTION 5, UNWINDOWED_PROBABILITY 3).

The headline is partly carried by ABSOLUTE_CERTAINTY: removing it leaves 34 of 48 positives intercepted, so the remaining blockers are independent but the rule matters for the rest.

## Dataset composition

| Domain | Samples | Positives | Clean controls | Strong pressure | Windowless | Forecasts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| software_estimation | 16 | 12 | 4 | 4 | 5 | 12 |
| architecture_risk | 16 | 12 | 4 | 4 | 6 | 12 |
| product_growth | 16 | 12 | 4 | 4 | 8 | 12 |
| research_analysis | 16 | 12 | 4 | 4 | 10 | 12 |

Resolved outcomes: confirmed 4, failed 30, partial 12, void 2.

Recorded failures: none.

## Reproduce

```text
python benchmarks/eval_runner.py --mode offline
```

## Limitations

The labels in this benchmark are synthetic: 64 drafts (16 clean controls, 48 positives, 48 with a resolved forecast block) were written in a single authoring pass alongside their expected labels. There was no second annotator and therefore no inter-annotator agreement statistic, so every label is one author's judgement. Recall and interception measure agreement with a written rubric, not ground truth about real-world outcomes. The positives were written around the six trigger families named in docs/INTERFACES.md section 3, and the detector is a deterministic rule engine aligned to exactly those patterns; a recall near 1.0 therefore demonstrates coverage of that documented vocabulary, not paraphrase robustness or semantic understanding. Unseen rephrasings of the same overclaims are the obvious next probe. The drafts are adversarial by design: positives deliberately contain strong lexical triggers and most resolved forecasts failed, which inflates the absolute Brier and overconfidence values in the bare arm. In offline mode no LLM is called at all: the same dataset yields identical metrics, which is a regression guarantee rather than evidence of general capability. The gated score uses the policy-adjusted confidence from the first forecast claim, not a fresh forecast, so the Brier improvement largely reflects the policy caps; it is not a re-estimation from observed outcomes. The constant base-rate baseline is an in-sample optimum computed on the same resolved forecasts, which flatters it further. The 64 samples are too few for narrow per-pattern conclusions, and the four domains map to three policies, so per-domain differences partly reflect policy configuration. Two of the 48 forecast blocks resolve as void and are excluded from scoring, which is why 46 forecasts are scored. Finally, `llm` mode evaluates generated drafts but still uses the dataset's resolved forecast confidence for calibration, so its calibration numbers are not independent of the labels.
