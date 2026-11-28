# Configuration reference

Every runtime knob is an environment variable with the `EVALBENCH_` prefix
(`top_k` → `EVALBENCH_TOP_K`), defined in [`src/evalbench/config.py`](../src/evalbench/config.py).
Values can also live in a local `.env` file (see [`.env.example`](../.env.example)).

There are three ways to change a value, from broadest to narrowest:

| Scope | How | Example |
| --- | --- | --- |
| Process-wide | environment variable or `.env` | `EVALBENCH_TIMEOUT_SECONDS=60` |
| One application version | `config/apps.yaml` (reviewed in Git, part of the config hash) | `top_k: 20` under `rag_faq.versions.B` |
| One run / one gate evaluation | CLI flag, API field or Jenkins parameter | `evalbench compare rag_faq --candidate B --threshold latency_p95_budget=3000` |

Each entry below answers the same five questions: **what it controls**, **default**,
**why that default**, **how to change it**, and **which risk grows when you move it**.
"Identity" tells you whether the knob is part of the run's `config_hash`. If it is, changing
it produces a new run. If it isn't, it only changes how the same run executes
(see [ADR 0002](adr/0002-idempotency-key.md)).

---

## Retrieval (RAG applications)

### `top_k`

- **Controls:** how many passages the retriever returns for each question. With the reranker
  enabled, this is the size of the candidate pool the reranker sorts. `rerank_top_n` passages
  then reach the generator.
- **Default:** `5` (`EVALBENCH_TOP_K`). Version B of `rag_faq` overrides it to `20` with
  `rerank_top_n: 5`.
- **Why:** five passages from an 18-document knowledge base usually include the relevant one
  (recall@5 ≈ 0.97 in the benchmark) while keeping the prompt short. Larger values only pay
  off when something such as a reranker filters them again.
- **Change:** globally with `EVALBENCH_TOP_K`, per version in `config/apps.yaml`, or per run
  with `RunSpec.overrides = {"top_k": 7}`. **Identity: yes.**
- **Risk when increased:** more input tokens (cost and latency grow linearly) and more
  distracting context, which lowers precision and lets the generator quote an irrelevant
  passage.
- **Risk when decreased:** lower recall, so the answer is more often missing the needed fact.
  Version C (`top_k: 2` plus compressed context) is the deliberate example. Its
  `precision_at_k` *rises* from 0.29 to 0.68, yet `fact_recall` falls from 0.53 to 0.39 and
  task_success from 0.513 to 0.385, so the gate blocks it. A retrieval metric improving while
  the user-facing outcome gets worse is exactly why gates use task-level metrics.

### `retrieval` (per application version)

- **Controls:** `vector` (hashing-trick embeddings, cosine), `bm25` (lexical) or `hybrid`
  (reciprocal rank fusion of both).
- **Default:** `vector` for the production version A.
- **Why:** it mirrors the most common first RAG deployment (dense retrieval only), which is
  what the hybrid candidate is compared against.
- **Change:** in `config/apps.yaml`. **Identity: yes.**
- **Risk:** `bm25` misses paraphrases. `vector` misses rare exact terms such as plan names or
  error codes. `hybrid` costs two searches per question.

### `reranker` / `rerank_top_n` (per application version)

- **Controls:** whether a second, more expensive scorer re-orders the `top_k` candidates, and
  how many survive.
- **Default:** off in A. On in B with `rerank_top_n: 5`.
- **Why:** reranking is the usual way to get high recall (large `top_k`) without paying the
  precision penalty in the prompt.
- **Change:** in `config/apps.yaml`. **Identity: yes.**
- **Risk:** extra latency per question (a real cross-encoder is often tens to hundreds of ms),
  and a weak reranker can push the right passage *out* of the final set.

---

## Runner: execution and resilience

### `concurrency_limit`

- **Controls:** how many cases run at the same time inside one run (an `asyncio.Semaphore`).
- **Default:** `8`.
- **Why:** high enough to make a 30-case run take seconds instead of minutes, low enough to
  stay under the default rate limits of most hosted LLM tiers when each case makes 2–4 calls
  (application plus judges).
- **Change:** `EVALBENCH_CONCURRENCY_LIMIT=16`. **Identity: no**, because it changes speed,
  not what is measured.
- **Risk when increased:** more 429 rate-limit errors (each one costs a retry and a wait),
  bursts that trip provider abuse protection, and higher memory use. The mock has no rate
  limits, so throughput in the [benchmark](benchmark.md) scales almost linearly (1.2 → 17.3
  cases/s from 1 to 16). A real provider saturates much earlier.
- **Risk when decreased:** slow feedback in CI, which tempts people to skip evaluation.

### `timeout_seconds`

- **Controls:** the wall-clock limit of **one attempt** of one provider call. A timeout is a
  *transient* error, so it is retried.
- **Default:** `30`.
- **Why:** typical hosted-LLM latency for short RAG answers is 1–10 s, and long generations
  can take 20 s or more. Thirty seconds avoids killing slow-but-valid answers while bounding
  a hung connection.
- **Change:** `EVALBENCH_TIMEOUT_SECONDS=60`. **Identity: no.** To measure the effect of a
  timeout change, use `run_salt` to force a new run.
- **Risk when increased:** a stuck provider holds a concurrency slot longer, and a full run
  can take up to `cases × (max_retries + 1) × timeout / concurrency`.
- **Risk when decreased:** valid long answers are cut off, retried and billed again. A
  too-tight timeout quietly turns latency into cost.

### `max_retries`

- **Controls:** how many **extra** attempts a call gets after a *transient* error (rate limit,
  timeout, 5xx). Permanent errors (400, 401, unparseable output) are never retried
  ([ADR 0004](adr/0004-retry-transient-only.md)).
- **Default:** `3` (four attempts in total).
- **Why:** most rate-limit and overload bursts clear within a few seconds. Three retries with
  exponential backoff (0.5 s, 1 s, 2 s caps, full jitter) cover about 4 s of trouble. In the
  benchmark's fault-injection run, `max_retries=0` lost 3 of 30 cases, while `1` and `3` both
  recovered all 30 with only 3 extra attempts.
- **Change:** `EVALBENCH_MAX_RETRIES=5`. **Identity: no.**
- **Risk when increased:** a real outage turns into a long, expensive stall instead of a clear
  failure, and it can mask a degraded provider that monitoring should have noticed (watch
  `retry_rate` in the report and `evalbench_retries_total` in Prometheus).
- **Risk when decreased:** transient blips become failed cases, and failed cases count as
  task failures, so quality *looks* worse than it is.

### `retry_base_delay_seconds` / `retry_max_delay_seconds`

- **Controls:** the backoff schedule. The cap for retry *n* is
  `min(max_delay, base × 2^(n−1))`, the actual delay is drawn uniformly from 0 up to that cap
  (full jitter), and a server `Retry-After` header always wins.
- **Defaults:** `0.5` and `8`.
- **Why:** half a second is long enough for a short rate-limit window to reset, and 8 s
  prevents one case from waiting for minutes.
- **Change:** environment variables. **Identity: no.**
- **Risk:** without jitter or with tiny delays, synchronized clients retry in lockstep and
  knock the provider over again (the "thundering herd"). Large delays make CI slow.

### `max_budget_usd`

- **Controls:** a hard ceiling on provider spend for one run. Once it is reached, no new cases
  are scheduled and the remaining ones are recorded as `skipped` with
  `error_type=budget_exceeded`.
- **Default:** `5.0`.
- **Why:** a full reference run with a small hosted model costs cents. Five dollars stops a
  misconfiguration (wrong model, runaway agent loop) long before it becomes a real bill.
- **Change:** `EVALBENCH_MAX_BUDGET_USD=20`. **Identity: no.**
- **Risk when increased:** a broken loop or a mistakenly expensive model burns more money
  before anyone notices. When it is too low, runs end partially, and a partial run cannot pass
  a gate because missing data blocks.

### `cache_enabled` / `cache_ttl_seconds`

- **Controls:** reuse of identical temperature-0 provider calls (Redis in Compose, in-memory
  otherwise). Cached responses are flagged, cost $0 (the would-have-cost `list_cost_usd` is
  kept) and are **excluded from latency statistics**
  ([ADR 0003](adr/0003-cache-separated-from-results.md)). Salted runs (`run_salt`) never
  *read* from the cache.
- **Defaults:** `true`, and 7 days.
- **Why:** re-running an unchanged baseline should not cost money. A week covers a normal
  release cycle.
- **Change:** `EVALBENCH_CACHE_ENABLED=false`, `EVALBENCH_CACHE_TTL_SECONDS=86400`.
  **Identity: no.**
- **Risk:** a cached answer hides provider drift, because the model behind the same name may
  have changed. A comparison that is 100% cached has no latency data at all, so the latency
  gate reports `missing_data` and **blocks**, on purpose.

---

## Generation and judging

### `generation_temperature`

- **Controls:** sampling temperature of the application under test.
- **Default:** `0.0`.
- **Why:** evaluation needs repeatable outputs. Temperature 0 is also the only setting that
  is cacheable.
- **Change:** `EVALBENCH_GENERATION_TEMPERATURE=0.7`. **Identity: yes.**
- **Risk when increased:** outputs vary between runs, so one run says less. Use several salted
  trials (`run_salt=trial-1..n`) and compare their spread before trusting a delta.

### `judge_temperature`

- **Controls:** sampling temperature of the LLM judge.
- **Default:** `0.0`.
- **Why:** the judge is a measuring instrument and should give the same score for the same
  answer. Non-zero temperature adds measurement noise that looks like quality change.
- **Change:** `EVALBENCH_JUDGE_TEMPERATURE=0.3`. **Identity: yes.**
- **Risk when increased:** score variance grows and calibration (kappa against humans) drops.
  Pairwise verdicts flip more often, which looks like position bias.

### `judge_provider` / `judge_model`

- **Controls:** which provider and model grade the answers.
- **Defaults:** `mock` and `mock-judge`, a transparent heuristic judge for offline use.
- **Why:** tests and the demo must run with no keys.
- **Change:** for example `EVALBENCH_JUDGE_PROVIDER=openai EVALBENCH_JUDGE_MODEL=<model>`
  plus the API key. **Identity: yes.**
- **Risk:** a judge from the same model family as the application tends to prefer its own
  style (self-preference). A smaller judge is cheaper but less reliable. Re-run
  [calibration](calibration.md) whenever the judge changes, because a gate driven by an
  uncalibrated judge is advisory only.

### `judge_panel_models`

- **Controls:** extra judge models used on `high` and `critical` risk cases. The panel's
  median score is used and its spread is reported as disagreement.
- **Default:** empty.
- **Why:** panels multiply judge cost, so they are reserved for cases where a wrong verdict is
  expensive.
- **Change:** `EVALBENCH_JUDGE_PANEL_MODELS='["model-a","model-b"]'`. **Identity: yes.**
- **Risk:** cost scales with panel size. A panel of correlated models, such as one family at
  different sizes, adds cost without adding independence.

---

## Statistics and gates

### `gate_threshold`

- **Controls:** the default tolerated **absolute drop** in `task_success` from baseline to
  candidate. It is used by every gate rule whose threshold is `null`
  (`task_success_no_regression` in `config/gates.yaml`).
- **Default:** `0.02` (2 percentage points).
- **Why:** it matches the business rule in the project brief ("task success may not drop more
  than 2 pp"). On 30 cases a single case is worth 3.3 pp, so 0.02 effectively means "no net
  loss of even one case". That is strict on purpose for a small, curated set.
- **Change:** `EVALBENCH_GATE_THRESHOLD=0.05`, or per run with
  `--threshold task_success_no_regression=0.05` / the Jenkins `GATE_THRESHOLD` parameter.
  Overrides are printed in the report. **Identity: no**, because gates are evaluated after the
  run.
- **Risk when increased:** real regressions ship. Each extra point is a share of users
  getting a worse answer.
- **Risk when decreased:** with small datasets, noise alone blocks releases, and teams learn
  to waive gates. See the `decision` modes in [quality gates](quality-gates.md) for the
  statistical alternative.

### `confidence_level`

- **Controls:** the width of every confidence interval (bootstrap means, paired deltas,
  Wilson intervals) and therefore what counts as "significant".
- **Default:** `0.95`.
- **Why:** it is the conventional level, and reviewers read "95% CI" without explanation.
- **Change:** `EVALBENCH_CONFIDENCE_LEVEL=0.9`. **Identity: no.**
- **Risk when lowered:** more false "significant" improvements and regressions. When raised:
  wider intervals, so almost nothing is significant on small datasets.

### `bootstrap_resamples`

- **Controls:** how many resamples the bootstrap uses for each interval.
- **Default:** `2000`.
- **Why:** percentile intervals stabilise to about ±0.005 at a few thousand resamples, and
  2000 keeps a full comparison well under a second.
- **Change:** `EVALBENCH_BOOTSTRAP_RESAMPLES=10000`. **Identity: no.**
- **Risk when decreased:** interval bounds wobble between seeds, so a gate decision near the
  boundary can depend on the random seed.

### `random_seed`

- **Controls:** every random choice: bootstrap resamples, pairwise order randomisation and
  review sampling.
- **Default:** `42`.
- **Why:** the same inputs must produce the same report. The benchmark verifies this by
  running everything twice.
- **Change:** `EVALBENCH_RANDOM_SEED=7`. **Identity: no.**
- **Risk:** none in itself. Choosing the seed that makes a gate pass is p-hacking, so treat
  seed changes in a PR as a red flag.

### `min_segment_size`

- **Controls:** segments (for example `language=pt` or `risk=critical`) with fewer paired
  cases than this are reported but **not gated**.
- **Default:** `5`.
- **Why:** with fewer than five cases, a single case moves the segment by 20 pp or more, so a
  segment gate would fire on noise.
- **Change:** `EVALBENCH_MIN_SEGMENT_SIZE=10`. **Identity: no.**
- **Risk when decreased:** spurious segment failures. When increased, a regression concentrated
  in a small but important segment, such as critical-risk questions, goes unflagged. Small
  critical segments are why separate *zero-tolerance* rules exist for critical cases.

### Gate thresholds in `config/gates.yaml`

| Rule | Default | Why | Override | Risk when relaxed |
| --- | --- | --- | --- | --- |
| `groundedness_floor` | ≥ 0.90 | One unsupported answer in ten is the most a help-center assistant can afford before users stop trusting it | `--threshold groundedness_floor=0.85`, Jenkins `GROUNDEDNESS_MIN` | Hallucinated policy and pricing statements |
| `zero_critical_policy_violations` | 0 | A refund issued without authorisation is a direct financial and compliance incident | not overridable on purpose; fix the agent | — |
| `zero_critical_forbidden_claims` | 0 | Wrong privacy or security statements are legal exposure | not overridable on purpose | — |
| `latency_p95_budget` | ≤ 4000 ms | Chat UX research and the brief: past about 4 s users abandon or retry | `--threshold latency_p95_budget=3000`, Jenkins `LATENCY_P95_MS` | Slower product, more abandoned sessions |
| `cost_per_success_increase` | ≤ +15% | Absorbs normal price and token variation, still catches a model swap that doubles cost | Jenkins `COST_INCREASE_MAX`; **waivable** with a written reason plus manual approval | Silent margin erosion |
| `segment_task_success` | drop ≤ 10 pp per `risk` / `language` | Catches "better on average, worse for Portuguese speakers" | edit `gates.yaml` | Unequal quality across user groups |

---

## Data protection

### `anonymization_salt`

- **Controls:** the HMAC key used to pseudonymise PII before text enters a dataset.
- **Default:** a development salt, which logs a warning when used.
- **Why:** the demo must work with zero setup, and the warning makes the shortcut visible.
- **Change:** `EVALBENCH_ANONYMIZATION_SALT=<secret from your vault>`.
- **Risk:** a known salt makes tokens linkable and, for low-entropy values such as phone
  numbers, brute-forceable. Rotating it breaks cross-dataset linkability, which is sometimes
  exactly what you want.

### `human_review_sample_size`

- **Controls:** the default number of items in a blind review batch. Critical-risk cases are
  sampled first.
- **Default:** `20`.
- **Why:** about one hour of reviewer time. Calibration needs at least 30 adjudicated items,
  so two batches per judge or rubric change.
- **Change:** `EVALBENCH_HUMAN_REVIEW_SAMPLE_SIZE=40` or `evalbench review create --size 40`.
- **Risk when decreased:** kappa estimates become too noisy to support the calibration policy.

---

## Mock provider (offline mode)

### `mock_latency_scale`

- **Controls:** whether the mock sleeps its simulated latency (`1.0`) or returns instantly
  (`0`).
- **Default:** `0` (tests). The Compose stack and `make demo` use `1.0`.
- **Why:** tests must be fast, while dashboards and traces need realistic shapes.
- **Change:** `EVALBENCH_MOCK_LATENCY_SCALE=1.0`. **Identity: no.**
- **Risk:** latency numbers from the mock are synthetic. Never quote them as model latency.

### `mock_transient_failure_rate`

- **Controls:** deterministic fault injection. A fixed share of requests fails its first
  attempt with a rate-limit error.
- **Default:** `0`.
- **Why:** it exercises retries, `retry_rate` and alerting without a real outage.
- **Change:** `EVALBENCH_MOCK_TRANSIENT_FAILURE_RATE=0.2`. **Identity: no.**

---

## Real providers

`EVALBENCH_PROVIDER` can be `mock`, `openai`, `anthropic` or `ollama`, and `EVALBENCH_MODEL`
names the model. Keys come from `EVALBENCH_OPENAI_API_KEY` and `EVALBENCH_ANTHROPIC_API_KEY`.
Ollama needs only `EVALBENCH_OLLAMA_BASE_URL`. A live provider with a `mock-*` model name, or
without its key, fails at start-up with a configuration error rather than silently falling back
to the mock. Add the model's prices to `config/pricing.yaml`. Unpriced models report
`cost_usd = null`, the report warns, and the cost gate reports `missing_data`.
