# ADR 0001: Package layout under `src/evalbench/`

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

The project brief lists top-level folders: `src/datasets`, `src/runners`, `src/adapters`,
`src/metrics`, `src/judges`, `src/tracing`, `src/reports` and `src/api`. Taken literally, each
one would be a separate top-level import package (`import datasets`, `import metrics`, …).

## Decision

Keep exactly those subpackages, nested under one distribution package:
`src/evalbench/{datasets,runners,adapters,metrics,judges,tracing,reports,api}`. Two
supporting subpackages, `gates` and `tracking`, plus the modules `jobs`, `workflows` and
`services`, make cross-cutting concerns explicit.

## Alternatives considered

- **Literal top-level packages.** Rejected:
  - A top-level `datasets` package shadows the Hugging Face `datasets` library, a likely
    dependency of anyone extending EvalBench with public benchmarks.
  - Names like `metrics` and `api` collide easily with other projects in the same
    environment.
  - Hatch/pip editable installs can't map a bare `src/` to a namespaced package without
    custom hooks.
- **Flat `evalbench/` without `src/`.** Rejected: the `src` layout prevents tests from
  accidentally importing the working tree instead of the installed package.

## Consequences

- The structure the brief asks for is preserved one level down, and every import is
  unambiguous (`from evalbench.metrics import stats`).
- Documentation calls out the mapping (README, [architecture](../architecture.md)).
