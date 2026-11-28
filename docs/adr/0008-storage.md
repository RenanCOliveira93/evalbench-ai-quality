# ADR 0008: Storage: SQLAlchemy on SQLite or PostgreSQL, JSON payload columns

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Tests and the offline demo must not need a database server, while the Compose stack should
use a production-grade store. Results contain nested structures (metrics, spans, judgments)
that evolve.

## Decision

- One SQLAlchemy model set: `datasets`, `runs`, `case_results`, `human_reviews`. SQLite is the
  default (`.evalbench/evalbench.db`), and PostgreSQL is used via `EVALBENCH_DATABASE_URL`
  (psycopg 3).
- The relational columns are what we query and constrain on (`run_key` PK,
  `UNIQUE(run_key, case_id)`, status, dataset name and version). Immutable records are JSON
  columns.
- Case results are written as each case finishes. The unique constraint makes resume and
  duplicate writes safe.
- Large artifacts (reports, JSONL) go to the filesystem and to MLflow's artifact store
  (MinIO), not to the database.

## Alternatives considered

- **A document store.** One more service, and weaker constraints for idempotency.
- **Fully normalised metric tables.** Rigid when metric suites change. Aggregations happen in
  Python anyway.

## Consequences

Schema migrations are minimal. JSON payload changes are versioned by the metric suite version.
Moving to Alembic migrations is the next step when the schema needs changes in place.
