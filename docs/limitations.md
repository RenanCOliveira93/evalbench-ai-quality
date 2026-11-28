# Limitations

What EvalBench does **not** prove, and where its numbers should not be stretched.

## The bundled numbers come from a mock

- Every number in this repository's screenshots, reports and
  [benchmark](benchmark-results.json) comes from the **deterministic mock provider** and the
  **mock judge**. They show that the pipeline measures, compares, gates, traces and alerts
  correctly. They say **nothing** about any real model's quality, latency or cost.
- The mock is built to have *transparent, known* behaviours: version A's overlap-based RAG,
  version B's IDF-weighted RAG, version C's compressed context, a flawed vs a policy-compliant
  agent, and lexicon classifiers. This makes regressions predictable for demos and tests, and
  makes improvements look cleaner than real systems ever are.
- Simulated latency has no rate limits or queueing, so the concurrency benchmark scales almost
  linearly, which a real provider will not.

## Small datasets

- 30, 20 and 30 cases are enough to exercise the statistics, not to detect small effects. With
  30 paired binary cases, a 95% interval on a delta is typically ±10–20 pp wide. The rag_faq
  A→B improvement (+7.7 pp) is honestly reported as *inconclusive*.
- Segment-level results are mostly below `min_segment_size` and are therefore reported, not
  gated.
- A production evaluation set for a release decision usually needs hundreds of cases per
  application, stratified by risk.

## Metric validity

- Fact matching is lexical (normalised, light stemming). Correct paraphrases with different
  wording can score as misses, and synonyms are not understood.
- Forbidden claims are matched as phrases. A rephrased wrong claim slips through unless the
  dataset lists that phrasing too.
- The local retrieval stack (hashing-trick vectors, BM25, a heuristic reranker) stands in for
  real embeddings and a cross-encoder. Absolute retrieval scores are not representative.
- LLM-judge metrics are only as good as their calibration, and the bundled judge is
  uncalibrated ([calibration](calibration.md)).

## Statistics

- Bootstrap intervals assume cases are exchangeable samples of the traffic you care about.
  A curated set, over-weighted toward hard and critical cases on purpose, is not a random
  sample of production, so intervals describe *this set*, not production.
- Many metrics are compared at once with no multiple-comparison correction. Some "significant"
  movements among 15+ metrics will be noise. Gates rely on a small number of pre-declared
  rules for this reason.
- Repeated trials (`run_salt`) at temperature 0 against the mock are identical by
  construction. Run-to-run variance only appears with real providers or non-zero temperature.

## Platform scope

- The API has no authentication or multi-tenancy, and it is meant for a single team on a
  private network ([threat model](threat-model.md)).
- Canary deployment and production monitoring in the Jenkinsfile are **simulated** stages
  (`echo`). They mark where a real rollout and a rollback check would plug in.
- The Redis queue processes jobs with at-least-once semantics, without a dead-letter queue or
  a visibility timeout. A worker crash mid-job leaves the job's status as `running`.
  Resubmitting is safe because runs are idempotent and resume stored cases.
- Prometheus counters live in the process that produced them (worker and API) and reset on
  restart, so dashboards show recent activity, not history. MLflow holds the history.
- The OpenAI, Anthropic and Ollama adapters are tested against recorded HTTP behaviour
  (mocked transports), not live endpoints in CI. Live use needs the key, a priced model in
  `config/pricing.yaml` and a calibration pass for any judge.

## Developer environment notes

- The stack was developed with Podman on macOS (Apple silicon). Container builds may need
  `--dns 1.1.1.1` when the VM's resolver is unreliable, and the Jenkins image caps `uv`
  download concurrency for the same reason. Docker Desktop works the same way with
  `docker compose`.
