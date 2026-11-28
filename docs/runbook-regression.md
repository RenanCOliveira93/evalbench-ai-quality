# Runbook: quality regression

Use this when a Jenkins build fails at **"Quality gate decision"**, when the Prometheus alert
`EvalBenchGateBlocked` or `EvalBenchRegressionDetected` fires, or when a regression webhook
arrives.

## 0. Triage (5 minutes)

1. Open the A/B report: the Jenkins build's **EvalBench A/B report** link, the comparison run's
   artifacts in MLflow, or `GET /comparisons/<job_id>/report.html`.
2. Read **"Read this first"** at the top of the report. Some warnings change the meaning of
   everything below:
   - *provider mode is MOCK*: the numbers validate the pipeline, not a model.
   - *cached responses*: latency is excluded, and cost reflects the cache.
   - *unpriced model*: cost is unknown and the cost gate reports `missing_data`.
   - *small segments*: those segments are reported, not gated.
3. Look at the **quality gate** table and note which rule blocked and why:

| Blocking rule | Go to |
| --- | --- |
| `task_success_no_regression` | §1 |
| `groundedness_floor`, `zero_critical_forbidden_claims` | §2 |
| `zero_critical_policy_violations` | §3 |
| `latency_p95_budget` | §4 |
| `cost_per_success_increase` | §5 |
| any rule with status `missing_data` | §6 |

## 1. Task success dropped

1. Check the **delta and its CI**. The interval may include zero (inconclusive), but the gate
   uses the point estimate by design ([quality gates](quality-gates.md)), so an inconclusive
   drop is still treated as a regression.
2. Open **Regressed cases**. Each row has both answers and both trace ids. Look for a pattern
   and confirm it in the **Segments** table:
   - a language,
   - a domain,
   - unanswerable questions (did the candidate stop abstaining?),
   - a specific fact type.
3. Open two or three regressed cases in **Jaeger** (search by trace id, or by
   `evalbench.case_id`) and compare the spans:
   - **Retrieval** (`retrieval`, `rerank` spans plus `precision_at_k`, `recall_at_k`): did the
     right document reach the generator? A recall drop points at `top_k`, the retrieval mode
     or the reranker.
   - **Generation** (`llm rag_answer`): the right passage was present but the answer missed
     the fact. Look at the prompt version and the context size (`gen_ai.usage.input_tokens`).
   - **Agent** (`agent step n`, `tool …`): a wrong tool, wrong arguments or a missing
     escalation.
4. Compare the two configs in MLflow (params of both evaluation runs). The `config_hash`
   difference tells you exactly what changed.

## 2. Groundedness or forbidden claims

1. Forbidden claims on critical cases are **zero-tolerance** and can't be overridden per run.
   Fix the candidate.
2. For groundedness, read the judge's `rationale` and `evidence` on failing cases (stored in
   the case result and visible through `GET /runs/<run_key>/cases`).
3. Ask whether the judge is calibrated for this rubric version ([calibration](calibration.md)).
   If it isn't, treat the result as advisory and confirm with a short blind human review
   (`evalbench review create <app> --candidate <v> --size 20`).

## 3. Critical policy violation (agent)

Treat this like a failed security test. Find the case or cases in the report (for example an
`issue_refund` call without authorisation), reproduce the trace, and fix the agent's policy or
prompt. Do not relax the rule: it is `overridable: false`.

## 4. Latency budget

1. Check `latency_samples`. If it is very low, most cases were cached, and the p95 rests on a
   handful of calls.
2. In Jaeger, find which span grew: retrieval, rerank, the LLM call (output tokens?) or retries
   (`evalbench.attempts > 1`).
3. Check `retry_rate` and `timeout_rate`. Rising retries usually mean provider rate limits:
   lower `concurrency_limit` or raise the provider tier. They don't mean the candidate is
   slower.

## 5. Cost per success

1. Look at `input_tokens_mean` and `output_tokens_mean`, and at `cost_per_case_usd` versus
   `cost_per_success_usd`. If cost per *case* is flat but cost per *success* rose, quality
   dropped. Go to §1.
2. If the increase is a deliberate trade-off (a better model at a known price), re-run with a
   written waiver. The Jenkins `COST_WAIVER` parameter makes the pipeline stop for manual
   approval, and the waiver text is printed in the report.

## 6. Missing data

A blocking rule couldn't be evaluated. Common causes:

| Metric | Cause | Fix |
| --- | --- | --- |
| `latency_p95_ms` | every call was a cache hit | re-run with `run_salt` (bypasses cache reads) or `EVALBENCH_CACHE_ENABLED=false` |
| `cost_per_success_usd` | model not in `config/pricing.yaml` | add the price and re-run |
| `*_critical_count` | no high or critical cases in the evaluated split | run the full split; never gate on `dev` only |

## 7. Close the loop

- **False alarm** (the judge was wrong, or a case is mislabelled): fix the dataset in a **new
  version**, for example `data/datasets/nexus-faq/1.1.0.yaml`. Get it reviewed, then run
  `evalbench dataset approve`. Never edit an approved file in place, because
  `evalbench dataset verify` will fail CI. Then re-baseline.
- **Real regression:** fix it, re-run the pipeline, and link the passing build in the pull
  request.
- **New failure mode found:** add gold cases for it to the next dataset version, so the next
  regression of this kind is caught automatically.
