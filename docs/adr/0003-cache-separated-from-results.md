# ADR 0003: Response cache kept separate from measured results

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Caching temperature-0 provider calls saves money when baselines are re-run. But cached
responses have ~0 ms latency and $0 cost, and mixing them into statistics makes candidates
look faster and cheaper than they are.

## Decision

- Only temperature-0 requests are cached. The key is a hash of the provider plus the
  whole request: model, messages, parameters and metadata.
- Each response carries `cached: bool`. Cached calls record `cost_usd = 0` and keep
  `list_cost_usd` (the uncached price).
- Case latency is excluded from percentiles when **all** of the case's application calls were
  cached. `latency_samples` reports how many cases contributed.
- Reports show `cache_hit_rate` and warn about it. When every case is cached, latency is
  missing, so the latency gate reports `missing_data` and **blocks**.
- Salted runs (`run_salt`) never read from the cache, so repeated trials re-query providers.
- The cache backend is Redis in Compose and in-memory otherwise. It is never the result store.

## Alternatives considered

- **No cache.** Correct, but every re-run of an unchanged baseline is paid in full.
- **Cache with no flagging.** Fast and cheap, and silently wrong.

## Consequences

Operators must sometimes re-run with `run_salt` or with the cache disabled to obtain latency
evidence. That friction is intentional.
