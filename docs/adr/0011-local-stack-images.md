# ADR 0011: Local stack: pinned images, MinIO image choice, offset host ports

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

The Compose stack must start reproducibly on a laptop (Docker or Podman, x86 or arm64) next to
other projects.

## Decision

- Every image is pinned to a version tag:
  - `postgres:16-alpine`, `redis:7.4-alpine`
  - Jaeger 1.62, OTel Collector contrib 0.115.1, Prometheus 3.1, Grafana 11.4
  - MLflow 3.18 (extended with `psycopg2-binary` and `boto3`)
  - Jenkins 2.568.3 LTS with a pinned `plugins.txt`
- **MinIO:** `bitnamilegacy/minio:2025.7.23`. Upstream MinIO stopped publishing
  freely pullable images on the usual registries, and the Bitnami legacy repository provides a
  pinned, multi-arch build with bucket bootstrap (`MINIO_DEFAULT_BUCKETS`).
- **Host ports** are offset from common defaults (API 8010, Grafana 3001, Postgres 5433,
  Redis 6380) to avoid collisions with other local stacks.
- Health checks gate the start-up order: Postgres, MinIO and Redis, then MLflow, then the
  API, then the worker. The MLflow experiment is resolved lazily, so services start while
  MLflow boots.
- Jenkins runs only under the `ci` profile.

## Consequences

- The MinIO image is a third-party build. Replace it with an internal mirror or another
  S3-compatible store (SeaweedFS, Garage, cloud S3) by changing one service. MLflow only needs
  an S3 endpoint.
- Pinned versions must be bumped deliberately, and the CI pipeline is the place to validate a
  bump.
