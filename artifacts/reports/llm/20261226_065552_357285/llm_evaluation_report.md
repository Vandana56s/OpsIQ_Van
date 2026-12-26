# OpsIQ — LLM Evaluation Report

Generated: 2026-12-26T06:55:52.356907+00:00

## Model Configuration

- Model: qwen2.5:3b
- Inference: Ollama
- Deployment: Local

## Automated Tests

- Passed: True
- Summary: 344 passed in 12.82s

## Original Baseline

- Pass rate: 91.67%
- Average latency: 965.05 ms

## Development Benchmark

| Metric | Value |
|---|---|
| Baseline pass rate | 91.67% |
| Improved pass rate | 100.0% |
| Change | 8.33 pp |
| Improvements | 1 |
| Regressions | 0 |

## Unseen Benchmark

| Metric | Value |
|---|---|
| Baseline pass rate | 70.83% |
| Improved pass rate | 79.17% |
| Change | 8.34 pp |
| Improvements | 4 |
| Regressions | 2 |

## Grounded Response Reliability

| Metric | Normal | Simulated outage |
|---|---|---|
| pass_rate_pct | 100.0 | 91.67 |
| mean_evidence_coverage_pct | 100.0 | 88.89 |
| evidence_integrity_pct | 100.0 | 100.0 |
| unsupported_rejection_pct | 100.0 | 100.0 |
| supported_fallback_rate_pct | 0.0 | 100.0 |
| average_latency_ms | 3462.84 | 545.49 |
| error_cases | 0 | 0 |

## Engineering Decisions

- Use deterministic Python and SQL for numerical calculations.
- Use the LLM for interpretation and evidence selection.
- Validate structured outputs using Pydantic.
- Reject unknown evidence references.
- Limit inference to two attempts.
- Use deterministic fallbacks when inference fails.
- Distinguish historical observations from forecasts and recommendations.

## Limitations

- Small manually constructed benchmarks.
- Exact-match evaluation can reject mathematically equivalent answers.
- LLMs can make arithmetic errors.
- Evidence integrity does not independently establish analytical correctness.
- Keyword-based intent rules have limited generalization.
- Historical demonstration dataset.
- Production-level reliability has not been established.

## Missing Reports

None.