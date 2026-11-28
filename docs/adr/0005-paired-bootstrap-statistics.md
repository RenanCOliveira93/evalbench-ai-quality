# ADR 0005: Paired bootstrap confidence intervals for A/B decisions

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

A/B comparisons on 20–30 gold cases must say whether a difference is likely real. The data
mixes binary rates, bounded scores and skewed latencies, and SciPy is not a dependency.

## Decision

- Compare versions on the **same cases** and analyse per-case differences `B_i − A_i`.
- **95% percentile bootstrap** of the weighted mean difference: 2000 resamples, seeded.
- Add an exact sign test (McNemar for binary metrics) on discordant pairs, plus W/L/T counts.
- Use a Wilson interval for single proportions, such as the pairwise win rate.
- Wording: *improved* or *regressed* when the CI excludes 0, *inconclusive* otherwise.
- Gates use explicit decision modes (point, strict, lenient) instead of significance alone;
  see [quality gates](../quality-gates.md).

## Alternatives considered

- **Unpaired t-test or z-test.** It ignores pairing (wider intervals) and assumes normality.
- **Bayesian models.** More expressive, but harder to explain in a CI log and to audit.
- **Gating on p < 0.05.** Small datasets would let most regressions through.

## Consequences

Intervals are honest and often wide. Reports explain that wide means "collect more cases",
not "no effect". The whole computation is deterministic for a given seed, which the benchmark
verifies.
