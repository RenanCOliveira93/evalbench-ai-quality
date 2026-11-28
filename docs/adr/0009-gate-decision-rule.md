# ADR 0009: Gate decision rule: point estimate by default, missing data blocks

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Gates must stop regressions on small datasets without blocking every release on noise. The
brief's example gates mix relative and absolute rules: task success may drop at most 2 pp,
groundedness must be ≥ 0.90, zero critical violations, p95 < 4 s, and cost per task may rise
at most 15%.

## Decision

- Rules are declarative (`config/gates.yaml`), typed (`max_drop`, `min_value`, `max_value`,
  `max_relative_increase`) and carry an explicit `decision` mode: `point` (the default),
  `strict` or `lenient`.
- **Missing data blocks.** A gate never passes on evidence it didn't see.
- Per-run threshold overrides are allowed and recorded. Zero-tolerance rules are
  `overridable: false`.
- Waivers apply only to `waivable` rules (cost) and require a written reason. Jenkins turns a
  waiver into a manual approval step.
- Segment rules evaluate per tag and skip segments below `min_segment_size`.

## Alternatives considered

- **Significance-only gating** (block only if the CI excludes 0 in the bad direction). On 30
  cases most real regressions go undetected. The bundled candidate C would ship.
- **Strict everywhere.** Noise blocks releases, and teams learn to bypass gates.

## Consequences

Gate behaviour is explainable per rule, and every relaxation leaves a trace in the report,
the Jenkins build and MLflow tags.
