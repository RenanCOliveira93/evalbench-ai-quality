# ADR 0004: Retry transient errors only, with full-jitter backoff

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Provider calls fail for two kinds of reasons. Some go away (429, 503, timeouts). Some never do
(400, 401, a malformed or unparseable output). The brief requires retrying only transient
errors.

## Decision

- **Typed errors:** `TransientError` (`RateLimitError`, `TimeoutExceededError`,
  `ProviderUnavailableError`) and `PermanentError` (`AuthenticationError`,
  `InvalidRequestError`, `OutputParseError`). HTTP adapters map status codes to them: 408,
  409, 425, 429, 500, 502, 503, 504 and 529 are transient, and everything else is permanent.
- `call_with_retry` applies a per-attempt `timeout_seconds` and retries **only**
  `TransientError`, up to `max_retries`.
- **Delay:** `uniform(0, min(max_delay, base × 2^(n−1)))` (full jitter). A server
  `Retry-After` header wins, capped at `max_delay`.
- Attempts, waited time and error types are recorded on the span and the case.
  `retry_rate`, `timeout_rate` and `error_rate` appear in reports and Prometheus.

## Alternatives considered

- **Retry everything.** It multiplies cost on bugs and bad keys, and hides real failures.
- **Fixed delays.** Synchronized clients retry in lockstep (thundering herd).
- **Retries inside each adapter.** That duplicates logic, and tests become provider-specific.

## Consequences

A failed case is either a real application failure or an exhausted transient budget, and the
error type says which.
