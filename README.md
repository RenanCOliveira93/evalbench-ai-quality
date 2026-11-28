# EvalBench

**Evaluation and observability platform for RAG systems, tool-using agents and classifiers.**
EvalBench runs versioned gold datasets against two versions of an application, scores them with
deterministic metrics and LLM-as-a-Judge, compares them with paired confidence intervals, and
turns the result into a quality gate that CI can enforce. Every case is traced, every run is
tracked, and every decision is explained.

Everything runs locally **without API keys**: a deterministic mock provider stands in for real
models, and real providers (OpenAI, Anthropic, Ollama) are switched on by configuration.

![Grafana dashboard: quality gate status per candidate, task success by version, latency, cost, tokens](docs/images/grafana-dashboard.png)

## What it does

| Area | Capabilities |
| --- | --- |
| **Datasets** | Versioned gold sets (`name@1.2.0`), immutable after approval (content hash plus a Git-reviewed lockfile), dev / validation / test splits, tags, weights, PII pseudonymisation |
| **Execution** | Adapters for applications (RAG, agent, classifier, any HTTP app) and providers. Async runs with a concurrency limit and budget guard. Idempotency key = dataset version × application version × config hash. Retries only on transient errors. Response cache kept separate from measured results. Redis job queue. |
| **Scoring** | Deterministic metrics (retrieval, fact recall, citations, forbidden claims, tool use, policy violations, accuracy). LLM-as-a-Judge with versioned rubrics, structured verdicts (score, rationale, evidence, uncertainty), judge panels on critical cases. Blind pairwise judge with order-swap bias check. |
| **Comparison** | Paired A/B with bootstrap CIs, sign test, win/loss/tie, segmentation by tags, regressed-case drill-down with trace links |
| **Gates** | Declarative rules (max drop, floors, ceilings, relative cost increase), explicit decision modes, missing data blocks, waivers with manual approval, zero-tolerance rules that can't be overridden |
| **Human review** | Blind review with sealed keys, two reviewers, adjudication, calibration (Cohen's kappa, position and verbosity bias) |
| **Observability** | OpenTelemetry traces with cost, tokens and latency per span (Jaeger). MLflow params, metrics and artifacts. Prometheus metrics plus alert rules. Provisioned Grafana dashboard. Webhook regression alerts. |
| **Delivery** | Jenkinsfile with lint, type check, tests, smoke and full evaluation, configurable gates, an HTML report, manual approval and canary/rollback stages. HTML and JSON reports. |

## Quickstart (offline, no keys)

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/RenanCOliveira93/evalbench-ai-quality.git
cd evalbench-ai-quality
make install        # uv sync: creates .venv with all extras and dev tools
make test           # 190+ unit tests, no network, no keys
make demo           # three A/B comparisons + one blocked regression -> reports/out/*.html
```

`make demo` prints, for each application, the paired deltas and the gate decision, and ends
with `Blocked candidates: rag_faq@C`. Open `reports/out/rag_faq_A_vs_C.html` to see why.

```text
rag_faq: A -> C
  task_success 0.513 -> 0.385 (delta -0.128 [-0.282, +0.000], not significant)
  regressed answer_relevance               0.789 -> 0.684
  improved  precision_at_k                 0.292 -> 0.676
  gate: BLOCK
    [block] task_success_no_regression: task_success changed by -0.1282 (point); tolerated regression is 0.0200
```

Other entry points:

```bash
uv run evalbench --help                                   # all commands
uv run evalbench compare tool_agent --candidate B         # one comparison (exit code 1 on BLOCK)
uv run evalbench compare rag_faq --candidate B --threshold latency_p95_budget=3000
uv run evalbench serve                                    # API on :8000, OpenAPI at /docs
```

## Full local stack

```bash
make up             # API, worker, Postgres, Redis, MinIO, MLflow, OTel Collector, Jaeger, Prometheus, Grafana
curl -X POST localhost:8010/comparisons -H 'content-type: application/json' \
     -d '{"application": "rag_faq", "candidate_version": "C"}'
curl localhost:8010/comparisons/<job_id>                  # JSON report when done
open http://localhost:8010/comparisons/<job_id>/report.html
```

| UI | URL |
| --- | --- |
| EvalBench API (OpenAPI) | <http://localhost:8010/docs> |
| Grafana dashboard | <http://localhost:3001> (anonymous viewer) |
| Jaeger traces | <http://localhost:16686> |
| MLflow | <http://localhost:5001> |
| Prometheus (+ alerts) | <http://localhost:9090/alerts> |
| MinIO console | <http://localhost:9001> |
| Jenkins (`make jenkins-up`) | <http://localhost:8080> |

The credentials in `infra/docker-compose.yml` are local development defaults. See the
[threat model](docs/threat-model.md).

## Screenshots

**One RAG case as a trace.** Retrieval, rerank, generation and three judges, with GenAI token
attributes, cost, cache flag and attempts on the LLM span:

![Jaeger trace of a RAG case](docs/images/jaeger-trace-rag.png)

**MLflow comparison run.** Paired deltas as metrics, gate decision and dataset hash as tags,
reports as artifacts:

![MLflow comparison run](docs/images/mlflow-comparison-run.png)

**A/B report.** Self-contained HTML (also published by Jenkins):

![A/B report of a blocked candidate](docs/images/report-blocked.png)

More: [MLflow runs list](docs/images/mlflow-runs.png),
[MLflow artifacts](docs/images/mlflow-artifacts.png),
[agent trace with tool calls](docs/images/jaeger-trace-agent.png),
[passing report](docs/images/report-pass.png),
[Jenkins job](docs/images/jenkins-job.png),
[report published in Jenkins](docs/images/jenkins-report.png).

## A regression blocked in Jenkins

`rag_faq@C` is a cost-cutting candidate (2 passages, compressed context). It retrieves *more
precisely* but answers worse. The pipeline runs everything, publishes the report, and stops at
the gate before canary deployment:

![Jenkins stage graph: quality gate decision failed, deployment stages skipped](docs/images/jenkins-blocked-stages.png)

The full console log is in [`docs/examples/jenkins-blocked-build.log`](docs/examples/jenkins-blocked-build.log).
To reproduce: `make up && make jenkins-up`, then run **evalbench-quality-gate** with
`CANDIDATE_VERSION=C`. Every threshold is a build parameter, and a cost waiver adds a manual
approval step.

## Reproducible benchmark (mock mode)

`make benchmark` runs everything on fresh databases with a fixed seed, **twice**, and fails if
any number differs. Results are in [`docs/benchmark-results.json`](docs/benchmark-results.json),
with the analysis in [`docs/benchmark.md`](docs/benchmark.md).

| Comparison | task_success | Δ [95% CI] | Gate |
| --- | --- | --- | --- |
| `rag_faq` A → B (hybrid + rerank) | 0.513 → 0.590 | +0.077 [+0.000, +0.179] inconclusive | PASS |
| `tool_agent` A → B | 0.273 → 0.970 | +0.697 [+0.458, +0.857] | PASS |
| `classifier` A → B | 0.500 → 0.933 | +0.433 [+0.267, +0.600] | PASS |
| `rag_faq` A → C (cost cut) | 0.513 → 0.385 | −0.128 [−0.282, +0.000] | **BLOCK** |

> These numbers come from the **mock provider**. They demonstrate the evaluation machinery,
> not the quality of any real model.

## Using real providers

```bash
export EVALBENCH_PROVIDER=openai          # or anthropic | ollama
export EVALBENCH_MODEL=<model-name>
export EVALBENCH_OPENAI_API_KEY=...       # EVALBENCH_ANTHROPIC_API_KEY / EVALBENCH_OLLAMA_BASE_URL
export EVALBENCH_JUDGE_PROVIDER=openai EVALBENCH_JUDGE_MODEL=<judge-model>
# add the model's prices to config/pricing.yaml (unpriced models report cost = null and the cost gate blocks)
uv run evalbench compare rag_faq --candidate B
```

A live provider with a missing key or a `mock-*` model name fails at start-up instead of
silently falling back to the mock. Calibrate any real judge before letting it gate
([calibration](docs/calibration.md)).

## Configuration

Every knob is an `EVALBENCH_*` environment variable. The
[configuration reference](docs/configuration.md) explains, for each one (`top_k`,
`timeout_seconds`, `max_retries`, `concurrency_limit`, `judge_temperature`, `gate_threshold`,
`max_budget_usd`, `confidence_level`, `min_segment_size`, …), what it controls, its default,
why that default, how to change it, and which risk grows when you do.

## Documentation

| Read | For |
| --- | --- |
| [Concepts](docs/concepts.md) | The ideas behind each feature, explained step by step |
| [Architecture](docs/architecture.md) | Components, request lifecycle, local stack |
| [Configuration](docs/configuration.md) | Every variable: default, rationale, risk |
| [Metrics](docs/metrics.md) | Exact metric definitions and statistics |
| [Quality gates](docs/quality-gates.md) | Rules, thresholds, decision modes, blocked example |
| [Dataset contract](docs/dataset-contract.md) | How to write, version and approve gold cases |
| [Calibration](docs/calibration.md) | When an LLM judge may block a release |
| [Regression runbook](docs/runbook-regression.md) | What to do when a gate blocks |
| [Benchmark](docs/benchmark.md) | Reproducible results and how to read them |
| [Threat model](docs/threat-model.md) · [Limitations](docs/limitations.md) | What is protected, and what the numbers don't prove |
| [ADRs](docs/adr/README.md) | Decisions and their alternatives |

## Project layout

```text
src/evalbench/
  datasets/    schema, registry (draft -> approved), lockfile, PII anonymizer
  adapters/    applications (rag_faq, tool_agent, classifier, http) and providers (mock, openai, anthropic, ollama)
  runners/     runner, idempotency, retry, cache, result store, job queue
  metrics/     deterministic metrics, statistics, aggregation, segmentation
  judges/      rubrics, LLM judge and panel, pairwise judge, blind human review, calibration
  gates/       gate engine, regression alerts
  reports/     comparison model, HTML/JSON rendering
  tracing/     OpenTelemetry and Prometheus
  tracking/    MLflow
  api/         FastAPI app and blind review page
data/          fictional knowledge base and gold datasets (+ lock.json)
rubrics/       versioned judge rubrics (+ lock)
config/        application versions, gates, pricing
infra/         Docker Compose stack, Grafana, Prometheus, OTel Collector, MLflow, Jenkins
jenkins/       Jenkinsfile
tests/         unit (offline) and integration (opt-in, against the stack)
docs/          documentation, ADRs, screenshots, benchmark
```

The modules the specification lists as `src/datasets`, `src/runners`, … live under
`src/evalbench/` so they install as one package and don't shadow libraries such as Hugging Face
`datasets` ([ADR 0001](docs/adr/0001-package-layout.md)).

## Development

```bash
make lint typecheck verify test     # ruff, mypy --strict, dataset/rubric immutability, unit tests
make cov                            # coverage report
make up && make test-integration    # Postgres, Redis and MLflow integration tests
```

## Data

All data in this repository is **synthetic**. *Nexus Sight* is a fictional home-security
camera product, and its help-center articles, questions, orders and customers were written for
this project. It contains no data from real companies, customers or employers.

## License

[GNU General Public License v3.0](LICENSE).
