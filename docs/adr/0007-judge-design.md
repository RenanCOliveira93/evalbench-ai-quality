# ADR 0007: LLM-as-a-Judge: blind, structured, versioned rubrics, calibration before gating

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Some qualities (groundedness, relevance, overall answer quality) need semantic judgement.
LLM judges are cheap and fast, but biased (position, verbosity, self-preference) and
sometimes malformed.

## Decision

- The judge sees the rubric, the question, the answer and, per rubric, the context and/or the
  reference. It never sees the application or version names.
- It must output JSON with `score, rationale, evidence, uncertainty`. EvalBench derives
  `passed` from the rubric's threshold and stores `rubric_version` and the judge model.
  Malformed output gets one repair attempt, then becomes a recorded `OutputParseError`.
- Temperature is 0. High and critical cases can be scored by a panel (median score,
  disagreement reported).
- Rubrics are versioned files pinned by a lockfile verified in CI. Their versions are part of
  the run's config hash.
- Pairwise judging randomizes the order with a seed and judges both orders. Disagreement
  becomes a tie, and the inconsistency rate is reported as position bias.
- Judge cost is labelled `component=judge` and kept out of the product's cost.
- A judged metric may block only after calibration passes the policy in
  [calibration](../calibration.md).

## Consequences

Judged metrics are explainable (rationale and evidence per case) and auditable (rubric
version, judge model). Until calibrated, they are advisory.
