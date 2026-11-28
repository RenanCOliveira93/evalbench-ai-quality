# Reproducible benchmark

```bash
make benchmark              # = uv run python scripts/benchmark.py
uv run python scripts/benchmark.py --quick   # skip the concurrency sweep (~10 s)
```

No API keys, no network, no Docker. The script removes every `EVALBENCH_*` variable from its
environment, so it can't pick up a live provider or a shared database, and each part runs on a
fresh temporary SQLite database. Results go to
[`docs/benchmark-results.json`](benchmark-results.json).

> **Provider mode: MOCK.** These numbers validate the evaluation machinery (metrics,
> statistics, gates, retries, concurrency). They are not measurements of any real model.

## 1. Quality and gates: reproducibility check

The four reference comparisons are executed **twice**, in two independent fresh databases, with
seed 42 and 2000 bootstrap resamples. The script exits non-zero if any number, interval or gate
decision differs between the two executions. Result: **identical** (`"reproducible": true`).

| Comparison | n | task_success A → B | Δ [95% CI] | Verdict | Gate |
| --- | --- | --- | --- | --- | --- |
| `rag_faq` A → B | 30 | 0.513 → 0.590 | +0.077 [+0.000, +0.179] | inconclusive | PASS |
| `tool_agent` A → B | 20 | 0.273 → 0.970 | +0.697 [+0.458, +0.857] | improved | PASS |
| `classifier` A → B | 30 | 0.500 → 0.933 | +0.433 [+0.267, +0.600] | improved | PASS |
| `rag_faq` A → C | 30 | 0.513 → 0.385 | −0.128 [−0.282, +0.000] | inconclusive | **BLOCK** (`task_success_no_regression`) |

The agent's `task_success` is a case-weighted mean, which is why 20 cases produce values like
0.273 and 0.970.

What to read from it:

- **rag_faq B** (hybrid retrieval with reranking) is better on the point estimate, and the blind
  pairwise judge prefers it in 71% of decisive pairs. The paired interval still touches zero
  at n = 30, so the report calls it *inconclusive*, not *improved*. It passes because nothing
  regressed beyond tolerance.
- **rag_faq C** is the cost-cutting candidate. `precision_at_k` improves (0.29 → 0.68) because
  fewer passages are retrieved, but `fact_recall` (0.53 → 0.39) and `answer_relevance`
  (significant regression) fall. The gate blocks on the user-facing metric.
- **tool_agent B** eliminates policy violations (0.27 → 0.00) and fixes escalation (0.39 → 1.00).
- **classifier B** improves accuracy by 43 pp with an interval far from zero.

## 2. Concurrency (machine-dependent)

One full `rag_faq@A` run (30 cases, cache disabled), with the mock sleeping its simulated
latency, at different `concurrency_limit` values. Measured on macOS arm64 with Python 3.12:

| `concurrency_limit` | Wall time | Throughput | Case p95 latency |
| --- | --- | --- | --- |
| 1 | 25.2 s | 1.2 cases/s | 208 ms |
| 4 | 6.8 s | 4.4 cases/s | 207 ms |
| 8 (default) | 3.4 s | 8.8 cases/s | 207 ms |
| 16 | 1.7 s | 17.3 cases/s | 205 ms |

Per-case latency stays flat while throughput scales, because the work is I/O-bound waiting.
The scaling is near-linear **only because the mock has no rate limits**. Against a real
provider, throughput flattens and `retry_rate` climbs once requests per minute hit the
account's limit. That is the risk described under `concurrency_limit` in
[configuration](configuration.md).

## 3. Retries under injected transient faults

`classifier@B` (30 cases) with `mock_transient_failure_rate=0.2`: a deterministic subset of
requests fails its first attempt with a rate-limit error.

| `max_retries` | Succeeded | Failed | Total attempts | `retry_rate` |
| --- | --- | --- | --- | --- |
| 0 | 27 / 30 | 3 (`rate_limited`) | 30 | 0.00 |
| 1 | 30 / 30 | 0 | 33 | 0.10 |
| 3 (default) | 30 / 30 | 0 | 33 | 0.10 |

With no retries, transient errors become failed cases, and failed cases count as task
failures, so quality looks worse than it is. One retry is enough for single-attempt blips.
The default of 3 covers longer bursts and costs nothing extra when they don't happen. The
cost of retries is visible: 10% more provider calls.

## Reproducing on your machine

Parts 1 and 3 must match exactly on any platform, because they are deterministic. Part 2's
wall times will differ, but the shape should not. The JSON records the git commit, Python
version, platform and timestamp of the run that produced it.
