# Concepts

This page explains the ideas EvalBench is built on, in the order a release decision uses
them. Each section answers four questions: what the idea is, why it matters, how EvalBench
implements it, and the usual way it goes wrong.

---

## 1. Evaluation is not testing

A unit test asks *"is this output exactly right?"* and passes or fails. An LLM system gives a
*distribution* of outputs: a correct answer can be phrased a hundred ways, and a wrong answer
can look fluent. Evaluation therefore asks *"how often is this system good enough, on what,
and is the new version better or worse than the current one?"*. The answer is a set of rates
with uncertainty, not a green tick.

**In EvalBench:** both kinds exist side by side. `pytest` tests check the machinery: hashing,
retries, statistics, gates. Evaluation runs measure the applications. A release is gated on
the second, but only after the first passes.

**Pitfall:** treating one good-looking run as proof. Without a fixed dataset, a baseline and
an interval, "it looks better" is an anecdote.

---

## 2. Gold datasets, splits and versions

A **gold case** is one input plus what a good answer must contain (`expected_facts`), what it
must never say (`forbidden_claims`), which sources it may cite, which tools an agent must call,
or the correct label. Cases carry **tags** (language, difficulty, domain, risk) so results can
be sliced later, and a **weight** for importance.

**Splits:**

- `dev` is used freely while building prompts. It gets overfitted, and that is expected.
- `validation` is used to choose between candidates.
- `test` is looked at only to decide a release.

A team that tunes prompts on the test split has no test split left.

**Versions are immutable after approval.** If the dataset could change between the baseline
run and the candidate run, a delta could be caused by the data instead of the system.
EvalBench identifies datasets as `name@MAJOR.MINOR.PATCH` and hashes their canonical content.
Approval freezes that hash, and approval requires every case to be reviewed and free of
residual PII. Any later edit must go to a new version. The approved hashes also live in
`data/datasets/lock.json`, which is reviewed in Git, and CI verifies them on every build.

**Pitfall:** "just fixing a typo" in an approved dataset. Every comparison made before the fix
silently becomes incomparable with every comparison made after it.

See [dataset contract](dataset-contract.md).

---

## 3. Adapters: one interface, many systems

EvalBench needs to evaluate a RAG assistant, a tool-using agent, a classifier, and anything
reachable over HTTP, against mock or real model providers, without the runner knowing which.
An **adapter** turns "run this case" into a standard `AppOutput`: answer, citations, retrieved
passages, tool calls, label and escalation flag. A **provider adapter** turns "complete this
prompt" into a standard response with tokens, cost and latency.

**In EvalBench:** `adapters/applications` (`rag_faq`, `tool_agent`, `classifier`, `http_app`)
and `adapters/providers` (`mock`, `openai`, `anthropic`, `ollama`). The provider is chosen by
configuration, and the default is the deterministic mock, so nothing needs a key.

**Pitfall:** letting evaluation code reach into application internals. When the application is
refactored, the evaluation breaks or, worse, keeps measuring the old behaviour.

---

## 4. Idempotency: never pay twice for the same run

Jenkins retries a stage, someone double-clicks "run" in the API, or a worker crashes halfway.
Without protection, each of these re-runs and re-bills the whole evaluation and may store
duplicate results.

**In EvalBench:** a run's identity is computed from what determines *what is measured*:

```text
config_hash = sha256(app config, provider/model, temperature, judge setup, rubric versions,
                     metric suite version, case filters, run_salt)
run_key     = sha256(dataset_ref, dataset_hash, application, application_version, config_hash)
```

Submitting the same `run_key` again returns the stored run (`reused: true`). A crashed run
resumes and skips the cases already stored. Operational knobs such as concurrency, timeout,
retries and budget are deliberately *not* part of the hash. To repeat a measurement on
purpose (repeated trials), set `run_salt`. A salted run also bypasses cache reads, so it
re-queries the provider.

**Pitfall:** hashing everything, including the timestamp. Every run then looks new, and
idempotency is gone.

See [ADR 0002](adr/0002-idempotency-key.md).

---

## 5. Async execution with a concurrency limit

Most of an evaluation's time is spent waiting for model APIs. Running cases one by one wastes
it, while running all of them at once triggers rate limits.

**In EvalBench:** cases run as asyncio tasks behind a semaphore of size `concurrency_limit`
(default 8). A budget guard stops scheduling new cases once `max_budget_usd` is spent. Long
runs can go through a Redis job queue (`POST /runs` or `POST /comparisons` → worker), so the
API answers `202 Accepted` immediately.

**Pitfall:** raising concurrency until throughput looks great against a mock, then meeting
real rate limits. The [benchmark](benchmark.md) shows near-linear scaling *because* the mock
has no rate limits.

---

## 6. Retry only transient errors

Some errors go away if you wait (429 rate limit, 503 overload, timeouts) and some never do
(400 bad request, 401 bad key, an output that can't be parsed). Retrying the second kind
multiplies cost and latency and turns a clear error into a slow, confusing one.

**In EvalBench:** errors are typed. `TransientError` covers rate limit, timeout and provider
unavailable. `PermanentError` covers auth, invalid request and output parse. Only transient
errors are retried, up to `max_retries`, with exponential backoff and full jitter, and a
server `Retry-After` header always wins. Each attempt has its own `timeout_seconds`. Attempts
and error types are recorded per case, so `retry_rate` and `timeout_rate` show up in reports
and Prometheus.

**Pitfall:** `except Exception: retry()`. It hides bugs and burns budget.

---

## 7. Keep the cache separate from real results

Caching identical temperature-0 calls saves real money when re-running an unchanged baseline.
But a cached response took 0 ms and cost $0, and averaging those zeros into latency and cost
makes the system look faster and cheaper than it is.

**In EvalBench:** every response knows whether it was cached. Cached calls cost `$0` but keep
`list_cost_usd` (what it would have cost). Fully cached cases are excluded from latency
percentiles, and the report shows `cache_hit_rate` and warns when it is high. If every case
was cached there is no latency evidence, so the latency gate reports `missing_data` and blocks.

**Pitfall:** a dashboard that shows p95 latency improving by 80% because the cache warmed up.

See [ADR 0003](adr/0003-cache-separated-from-results.md).

---

## 8. Deterministic metrics

A **deterministic metric** is a pure function of (case, output): the same inputs always give
the same number, with no model involved. It is cheap, explainable, and the backbone of gates.

Examples:

- **RAG:** `precision_at_k`, `recall_at_k`, `mrr`, `ndcg_at_k` (did retrieval find the right
  documents?), `fact_recall` (are the expected facts in the answer?), `citation_correctness`
  (are the cited sources allowed?), `forbidden_claim`, `abstained`.
- **Agents:** `tool_selection_accuracy`, `argument_correctness`, `escalation_correct`,
  `policy_violation`, `loop_detected`.
- **Classifiers:** `accuracy` plus a confusion matrix and per-class precision, recall and F1.

`None` means *not applicable*, not zero. Retrieval precision for an unanswerable question is
undefined, so it is excluded from the mean instead of dragging it down.

**Pitfall:** deterministic metrics are blind to meaning. A correct paraphrase can miss a
substring match, and a forbidden claim can be negated ("employees *cannot* view…"). EvalBench
matches forbidden claims as whole phrases for exactly that reason.

See [metrics](metrics.md).

---

## 9. LLM-as-a-Judge and versioned rubrics

Some qualities have no formula: "is every claim supported by the context?" or "does this
actually answer the question?". An **LLM judge** scores them against a written **rubric**.

**In EvalBench:**

- The judge receives the rubric, the question, the answer and, depending on the rubric, the
  retrieved context and the reference. It never sees which application or version produced
  the answer.
- It must return JSON: `score`, `rationale`, `evidence` (quotes), `uncertainty`. EvalBench adds
  `passed` (score ≥ the rubric threshold), `rubric_version` and the judge model.
- Malformed output gets one repair attempt, then becomes a recorded `OutputParseError`, never a
  silent default score.
- The temperature is 0. High and critical cases can use a panel of judges (median score,
  spread reported as disagreement).
- Rubrics are versioned files (`rubrics/groundedness/1.0.0.yaml`, …) pinned by
  `rubrics/rubrics.lock.json`. Editing a rubric without bumping its version fails CI, and the
  rubric version is part of the run's config hash. Changing the ruler means a new run.

**Pitfall:** trusting the judge because it sounds confident. A judge is an instrument that
must be calibrated (next section). It also tends to reward long answers, and in pairwise mode
to prefer one position.

---

## 10. Calibration: how far to trust the judge

A judge score is evidence, not ground truth. **Calibration** measures agreement between the
judge and careful humans on the same items.

**In EvalBench:**

- **Human ceiling:** Cohen's kappa between two reviewers. A judge can't be expected to beat
  human–human agreement.
- **Judge–human kappa** on pass/fail or on the pairwise winner, plus Spearman correlation of
  scores.
- **Position bias:** the share of pairwise verdicts that flip when the two answers are
  swapped.
- **Verbosity bias:** whether the judge rewards length more than humans do.

Policy: a judged metric may drive a **blocking** gate only with kappa ≥ 0.6 on at least 30
adjudicated items and position bias ≤ 10%. Otherwise it is advisory.

See [calibration](calibration.md).

---

## 11. Blind human review

Humans are the reference for calibration, and humans are easily anchored. A reviewer who
knows "B is the new version" or "the judge gave 4/5" stops judging independently.

**In EvalBench:** a review item has a `blind_item` (question, reference facts, and one answer
or two answers labelled "Response 1/2" in random order) and a `sealed_key` (case, versions,
judge verdict) that stays hidden until the batch is finished. Two reviewers label
independently. Disagreements go to adjudication, and only then is the key revealed for
calibration. Sampling puts critical-risk cases first. Reviewers can use the built-in `/review`
page or work offline with JSONL export and import.

---

## 12. Paired A/B comparison with confidence intervals

Comparing two averages computed on *different* question sets mixes "B is better" with "B got
easier questions". **Pairing** runs A and B on the *same* cases and looks at per-case
differences `d_i = B_i − A_i`. Case difficulty cancels out, and intervals get much narrower.

**Confidence interval:** EvalBench resamples cases with replacement 2000 times (bootstrap),
recomputes the mean difference each time and takes the 2.5th and 97.5th percentiles. There is
no normality assumption, it works for rates, scores and latencies, and it is seeded, so it is
reproducible.

**Reading it:**

- `Δ +0.077 [+0.000, +0.179]` means the interval touches zero, so the improvement is
  **inconclusive** on 30 cases.
- `Δ +0.697 [+0.458, +0.857]` means it excludes zero, so the improvement is **significant**.

For binary metrics there is also an exact sign test (McNemar) on discordant pairs, plus
win/loss/tie counts.

**Pitfall:** demanding significance from 30 cases for a 3-point effect. Wide intervals on small
datasets are the honest answer, not a bug. Either collect more cases or accept the decision
rule explicitly (next section).

See [ADR 0005](adr/0005-paired-bootstrap-statistics.md).

---

## 13. Segmentation by tags

An average can improve while one group gets worse: better in English and worse in Portuguese,
better on easy questions and worse on critical ones.

**In EvalBench:** every comparison is also computed per tag value (`language`, `difficulty`,
`domain`, `risk`), with its own paired interval. Segments smaller than `min_segment_size`
(default 5) are shown but not gated, because one case would swing them by 20 pp or more.
Critical risk gets its own zero-tolerance rules instead, so small size is not an excuse.

---

## 14. Quality gates

A **gate** turns a comparison into PASS, WARN or BLOCK with reasons. Rules are declared in
`config/gates.yaml`. For example:

- `task_success` may not drop more than 2 pp
- groundedness ≥ 0.90
- zero critical policy violations
- p95 latency ≤ 4 s
- cost per successful task may not rise more than 15%

The decision rule is explicit per rule:

- `point` compares the point estimate.
- `strict` blocks if the bad-side bound of the confidence interval crosses the threshold.
- `lenient` blocks only if the whole interval does.

Missing evidence blocks. Waivers exist only for rules marked `waivable` and need a written
reason plus manual approval in Jenkins. Zero-tolerance rules reject per-run overrides
altogether.

The bundled example: candidate C's task_success delta is −0.128 with CI [−0.282, +0.000].
Statistically that is *inconclusive*, and the `point` rule still blocks it. Requiring
statistical proof of harm before blocking would let most real regressions through on small
datasets.

See [quality gates](quality-gates.md).

---

## 15. Tracing, cost, tokens and latency per span

A single bad answer is debugged by looking at what happened inside it: what was retrieved,
what the prompt was, what each step cost and how long it took.

**In EvalBench:** every case is an OpenTelemetry trace. Its spans are `case`, `application`,
`retrieval`, `rerank`, `llm rag_answer`, `parse citations`, `judge groundedness`,
`llm judge_pointwise`, and for agents `agent step n` and `tool …`. LLM spans follow the GenAI
semantic conventions (`gen_ai.request.model`, `gen_ai.usage.input_tokens`, …) and add
`evalbench.cost_usd`, `evalbench.cache_hit`, `evalbench.attempts` and `evalbench.component`
(application or judge, so evaluation cost never inflates the product's cost). The same span
records are stored with the case result, so reports link failed cases to trace ids. They are
exported via OTLP to Jaeger.

---

## 16. Experiment tracking with MLflow

Traces answer "what happened inside this case?". Experiment tracking answers "which
configuration produced which numbers, and where are the files?".

**In EvalBench:** one MLflow run per evaluation run and one per comparison.

- **params:** the config fingerprint: dataset, version, `top_k`, retrieval mode, prompt, model,
  judge, rubric versions, `config_hash`.
- **metrics:** every quality metric with its CI bounds, plus operational metrics.
- **tags:** `run_key`, dataset hash, gate decision, git commit.
- **artifacts:** per-case JSONL, the summary, the dataset manifest, and the HTML/JSON report.

See [ADR 0006](adr/0006-otel-and-mlflow-split.md).

---

## 17. Regression alerts

A blocked gate in CI stops a release. A regression found in a scheduled run against
production also has to reach a human.

**In EvalBench:** each comparison sets `evalbench_gate_passed` and increments
`evalbench_regressions_total` (one count per failing blocking rule) in Prometheus. Alert rules
page on a blocked gate and open a ticket for each failing rule. The alert manager also fires
on any *significant* metric regression, even when the gate passes. It logs the alert and, if
configured, posts it to a webhook (Slack-compatible JSON) with its reasons and report id. The [runbook](runbook-regression.md) says what to do
next.

---

## 18. Anonymised data

The most realistic evaluation cases come from production logs, which are also the most
dangerous ones.

**In EvalBench:** before text enters a dataset, emails, card numbers (Luhn-checked), CPF/CNPJ,
IPs, phone numbers and secrets are replaced by stable HMAC pseudonyms such as
`<EMAIL_3f9a1c2e>`. The same value always gives the same token, so cross-references survive,
and the mapping can't be reversed without the salt. Approval refuses datasets with residual
PII. Regexes are a floor, not a guarantee, so names and free-form addresses still need human
review ([threat model](threat-model.md)). All bundled data is synthetic: a fictional product
called *Nexus Sight*.
