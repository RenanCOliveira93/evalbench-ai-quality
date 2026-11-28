# ADR 0002: Idempotency key from dataset, application version and config hash

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Evaluations cost money and time. CI retries, double submissions and worker crashes must not
re-run or duplicate a paid run. The brief requires an idempotency key built from
`dataset_version`, `application_version` and `config_hash`.

## Decision

```text
config_hash = sha256(canonical_json({
    app config (retrieval mode, top_k, reranker, prompt version, model override, ...),
    provider, model, generation temperature,
    judge provider/model/temperature/panel, rubric ids@versions,
    metric suite version, split/tag filters, run_salt
}))
run_key = sha256(canonical_json([dataset_ref, dataset_hash, application, application_version, config_hash]))
```

- Canonical JSON uses sorted keys and compact separators, so key order and formatting never
  change a hash.
- `run_key` is the primary key of the `runs` table. A completed run is returned as
  `reused: true`. A partially stored run resumes and skips stored cases.
- **Excluded on purpose:** `concurrency_limit`, `timeout_seconds`, `max_retries`, backoff,
  budget and cache settings. They change *how* a run executes, not *what* it measures.
- `run_salt` forces a distinct run (repeated trials, or measuring the effect of an
  operational knob). Salted runs also bypass cache reads.

## Alternatives considered

- **A random UUID per submission.** No deduplication.
- **Hashing the whole settings object.** Every operational tweak invalidates results, and
  secrets could leak into the hash input.
- **Only dataset and version names.** Silent reuse after a rubric, model or prompt change,
  which is the worst failure: wrong numbers that look valid.

## Consequences

- Repeating `evalbench compare` costs nothing if nothing that matters changed.
- Anything that affects measurement must be added to the fingerprint. The metric suite and
  rubric versions exist so that definition changes are visible here.
