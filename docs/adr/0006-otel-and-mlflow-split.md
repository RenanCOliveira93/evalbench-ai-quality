# ADR 0006: OpenTelemetry for traces, MLflow for experiments, Prometheus for operations

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Three different questions need answers:

- What happened inside one case?
- Which configuration produced which numbers, and where are the artifacts?
- Is the evaluation system healthy right now, and did a gate block?

## Decision

- **OpenTelemetry traces:** one trace per case, with spans for the application, retrieval,
  rerank, LLM calls, parsing, judges, agent steps and tools. GenAI semantic-convention
  attributes plus `evalbench.*` (cost, cache hit, attempts, component), exported via OTLP to a
  collector (redaction) and then Jaeger. The same span records are stored with case results,
  so reports link to trace ids.
- **MLflow:** one run per evaluation run and one per comparison. Params are the config
  fingerprint, metrics include CI bounds, tags carry run key, dataset hash, gate and commit,
  and artifacts hold per-case JSONL, the summary, the dataset manifest and the reports.
  Backend: Postgres plus MinIO (S3).
- **Prometheus:** counters and gauges from the API and the worker (cases, latency histogram,
  cost, tokens, retries, cache hits, quality, gate status, regressions), alert rules and a
  provisioned Grafana dashboard.

## Alternatives considered

- **MLflow tracing only.** It ties per-span debugging to the experiment store, and loses the
  standard OTel ecosystem.
- **Metrics in traces only.** It is hard to alert on, and there is no long-lived experiment
  history.

## Consequences

The three tools are linked by identifiers (`run_key`, `trace_id`, `report_id`, MLflow run id)
instead of duplicated data. Every one of them is optional at runtime: with none configured,
EvalBench still produces reports.
