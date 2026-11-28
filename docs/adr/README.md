# Architecture decision records

Short records of decisions that shape EvalBench, with their alternatives and consequences.

| ADR | Decision |
| --- | --- |
| [0001](0001-package-layout.md) | Package layout under `src/evalbench/` |
| [0002](0002-idempotency-key.md) | Idempotency key from dataset, application version and config hash |
| [0003](0003-cache-separated-from-results.md) | Response cache kept separate from measured results |
| [0004](0004-retry-transient-only.md) | Retry transient errors only, with full-jitter backoff |
| [0005](0005-paired-bootstrap-statistics.md) | Paired bootstrap confidence intervals for A/B decisions |
| [0006](0006-otel-and-mlflow-split.md) | OpenTelemetry for traces, MLflow for experiments, Prometheus for operations |
| [0007](0007-judge-design.md) | LLM-as-a-Judge: blind, structured, versioned rubrics, calibration before gating |
| [0008](0008-storage.md) | Storage: SQLAlchemy on SQLite or PostgreSQL, JSON payload columns |
| [0009](0009-gate-decision-rule.md) | Gate decision rule: point estimate by default, missing data blocks |
| [0010](0010-anonymization.md) | Deterministic HMAC pseudonymisation before ingestion |
| [0011](0011-local-stack-images.md) | Local stack: pinned images, MinIO image choice, offset host ports |
