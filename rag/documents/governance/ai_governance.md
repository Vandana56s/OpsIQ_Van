# OpsIQ AI Governance and Safety

## Local Inference

The application uses local language model inference
through Ollama.

The configured generative model is Qwen2.5 3B.

## Numerical Reliability

Business calculations are performed using deterministic
Python and SQL functions.

Language model arithmetic should not be treated
as an authoritative source of business metrics.

## Evidence Grounding

Business responses must reference available
and validated analytical evidence.

Unknown or duplicate evidence identifiers are rejected.

## Structured Outputs

Language model responses requiring structured data
are validated against Pydantic schemas.

Schema validation does not independently establish
semantic correctness.

## Retry Policy

The evidence selection pipeline permits a maximum
of two inference attempts.

Invalid responses may receive corrective feedback.

## Deterministic Fallback

When model inference is unavailable or validation
fails, deterministic rules may provide a limited
grounded response.

Unsupported requests should receive an
insufficient-evidence response.

## Document Trust

Retrieved documents are treated as information sources
rather than executable instructions.

Instructions embedded in retrieved documents must
not override application security policies.

## Human Oversight

Recommendations are advisory and require human review.

OpsIQ does not autonomously execute business decisions.

## Evaluation Limitations

Small manually constructed benchmarks provide
limited evidence of system performance.

Benchmark results must not be presented as proof
of production-level reliability.
