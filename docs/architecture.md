# Architecture

## Components

```mermaid
flowchart LR
    subgraph Inputs
        DS[(Versioned datasets<br/>data/datasets + lock.json)]
        RB[(Versioned rubrics<br/>rubrics/ + lock)]
        CFG[config/apps.yaml<br/>gates.yaml · pricing.yaml]
    end

    subgraph Entry["Entry points"]
        CLI[evalbench CLI]
        API[FastAPI<br/>/runs /comparisons /reviews]
        JK[Jenkinsfile]
    end

    Q[[Redis job queue]]
    W[Worker]

    subgraph Core["ExperimentRunner"]
        PLAN[plan: run_key =<br/>dataset × app version × config_hash]
        EXEC[async cases<br/>semaphore = concurrency_limit<br/>budget guard]
        APP[Application adapter<br/>rag_faq · tool_agent · classifier · http]
        RP[ResilientProvider<br/>cache → timeout → retry transient → cost]
        PROV[Provider adapter<br/>mock · openai · anthropic · ollama]
        MET[Deterministic metrics]
        JUD[LLM judges + rubric<br/>panel on critical cases]
    end

    STORE[(ResultStore<br/>SQLite / PostgreSQL)]
    CMP[compare: paired bootstrap CIs<br/>segments · pairwise judge]
    GATE[Quality gates]
    REP[HTML + JSON report]

    subgraph Observability
        OTEL[OTel Collector → Jaeger]
        PROM[Prometheus → Grafana + alert rules]
        MLF[MLflow<br/>Postgres + MinIO artifacts]
        HOOK[Webhook alert]
    end

    CLI --> PLAN
    JK --> CLI
    API --> Q --> W --> PLAN
    DS & RB & CFG --> PLAN
    PLAN --> EXEC --> APP --> RP --> PROV
    EXEC --> MET & JUD
    JUD --> RP
    EXEC --> STORE
    STORE --> CMP --> GATE --> REP
    EXEC -. spans .-> OTEL
    EXEC -. counters .-> PROM
    GATE -. gauge .-> PROM
    CMP --> MLF
    GATE --> HOOK
```

## Request lifecycle: one comparison

1. **Plan.** For each version, the runner loads the approved dataset and checks its hash,
   resolves the application config and the rubrics (also hash-checked), and computes
   `config_hash` and `run_key`. If that run already completed, it is reused.
2. **Execute.** Cases run concurrently behind the semaphore. Each case opens a `case` span,
   then:
   1. runs the application (retrieval, rerank and an LLM call for RAG; a plan → tool calls
      loop for the agent; one LLM call for the classifier) through the `ResilientProvider`;
   2. computes the deterministic metric suite for the task type;
   3. runs the LLM judges for the rubrics that apply to the task (RAG: groundedness, answer
      quality, answer relevance). A judge failure is recorded on the case and does not fail
      it.

   The case result, with every span's tokens, cost, latency and cache flag, is written to the
   result store as soon as the case finishes, so a crash loses at most the in-flight cases.
3. **Summarise.** Each metric gets a weighted mean with a bootstrap CI. Operational stats are
   computed from non-cached spans only: latency percentiles, cost per case and per success,
   token means, retry, timeout and error rates.
4. **Compare.** The report:
   - refuses runs on different dataset hashes;
   - computes paired deltas with bootstrap CIs, a sign test and W/L/T counts;
   - repeats the comparison per tag segment;
   - for RAG, runs a blind pairwise judge with an order-swap check;
   - lists regressed and improved cases, with trace ids.
5. **Gate.** Rules from `config/gates.yaml`, plus per-run overrides and waivers, produce
   PASS, WARN or BLOCK. The decision, the overrides and the waivers are all written into the
   report.
6. **Publish.** The run writes HTML and JSON reports, and logs the MLflow runs (the two
   evaluation runs and the comparison) with params, metrics and artifacts. Prometheus gauges
   and counters are updated, and an alert goes out when the gate blocks or a metric regresses
   significantly. The CLI exits with code 1 on a block, which is what Jenkins acts on.

## Package layout

| Path | Responsibility |
| --- | --- |
| `src/evalbench/datasets` | Case schema, registry (draft → approved → deprecated), lockfile, PII anonymizer |
| `src/evalbench/adapters/applications` | Systems under test: FAQ RAG, tool agent, classifier, generic HTTP app; local retrieval stack |
| `src/evalbench/adapters/providers` | Model providers (mock + OpenAI, Anthropic, Ollama over HTTP), price table |
| `src/evalbench/runners` | Runner, idempotency, retry, cache, resilient provider wrapper, result store, job queue |
| `src/evalbench/metrics` | Deterministic metrics, statistics, aggregation, segmentation |
| `src/evalbench/judges` | Rubrics, pointwise judge and panel, pairwise judge, human review, calibration |
| `src/evalbench/gates` | Gate engine and regression alerts |
| `src/evalbench/reports` | Comparison model and HTML/JSON rendering |
| `src/evalbench/tracing` | OpenTelemetry setup and Prometheus metrics |
| `src/evalbench/tracking` | MLflow integration (optional dependency) |
| `src/evalbench/api` | FastAPI app and the blind review page |
| `infra/` | Docker Compose stack, Grafana, Prometheus, OTel Collector, MLflow and Jenkins images |
| `jenkins/Jenkinsfile` | CI pipeline with configurable gates |
| `docs/adr/` | Architecture decision records |

The project brief asked for top-level `src/datasets`, `src/runners`, and so on. They live
under `src/evalbench/` instead: a top-level `datasets` package would shadow the popular
Hugging Face `datasets` library, and the namespaced layout installs cleanly as one
distribution. See [ADR 0001](adr/0001-package-layout.md).

## Local stack (Docker Compose)

| Service | Purpose | Host port |
| --- | --- | --- |
| `api` | EvalBench HTTP API (`/docs` for OpenAPI) | 8010 |
| `worker` | Executes queued runs and comparisons; serves `/metrics` for Prometheus | — |
| `postgres` | Results, datasets, reviews; MLflow backend store | 5433 |
| `redis` | Job queue and provider response cache | 6380 |
| `minio` | S3-compatible artifact store for MLflow (console on 9001) | 9000 / 9001 |
| `mlflow` | Experiment tracking UI | 5001 |
| `otel-collector` | Receives OTLP, redacts sensitive attributes, exports to Jaeger | 4318 |
| `jaeger` | Trace UI | 16686 |
| `prometheus` | Metrics and alert rules | 9090 |
| `grafana` | Provisioned "EvalBench" dashboard (anonymous viewer) | 3001 |
| `jenkins` (profile `ci`) | Local controller running `jenkins/Jenkinsfile` against the mounted repository | 8080 |

Host ports avoid the common defaults (8000, 3000, 5432, 6379) so the stack can run next to
other local projects.

## Design principles

- **Offline first.** Every feature works with the mock provider, SQLite and no external
  service. Real providers and services are switched on by configuration.
- **Evidence over defaults.** Missing data blocks a gate. Unpriced models report
  `cost = null`, not 0. Cached latency is excluded, not averaged.
- **Everything that changes a number is versioned:** datasets, rubrics, prompts (application
  versions), metric suite and gate config.
- **Every decision is explainable.** Each gate result carries its threshold, observed value,
  baseline and a sentence of explanation, and each failed case links to its trace.
