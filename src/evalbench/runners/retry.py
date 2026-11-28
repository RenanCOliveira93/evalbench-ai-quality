"""Retry with exponential backoff and full jitter -- for transient errors only.

Why only transient: a 429 or a 503 often succeeds a second later; a 400 (bad request), a 401
(wrong key) or an unparseable output fails identically every time. Retrying those multiplies
cost and latency and turns a clear error into a slow, confusing one.

Delay before attempt ``n`` (n = 1 for the first retry)::

    cap   = min(max_delay, base_delay * 2 ** (n - 1))
    delay = uniform(0, cap)          # "full jitter"
    delay = max(delay, retry_after)  # a server-provided Retry-After always wins

Full jitter spreads synchronized clients apart so they do not retry in lockstep and knock the
provider over again (the "thundering herd").
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from evalbench.errors import TimeoutExceededError, TransientError


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 3
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 8.0
    timeout_seconds: float | None = 30.0
    rng: random.Random = field(default_factory=random.Random, compare=False)

    def delay_for(self, retry_number: int, retry_after: float | None = None) -> float:
        cap = min(self.max_delay_seconds, self.base_delay_seconds * 2 ** (retry_number - 1))
        delay = self.rng.uniform(0, cap)
        if retry_after is not None:
            delay = max(delay, min(retry_after, self.max_delay_seconds))
        return delay


@dataclass
class RetryOutcome:
    attempts: int = 0
    waited_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)


async def call_with_retry[T](
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    outcome: RetryOutcome | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Run ``fn`` with a per-attempt timeout, retrying :class:`TransientError` only."""
    outcome = outcome if outcome is not None else RetryOutcome()
    while True:
        outcome.attempts += 1
        try:
            if policy.timeout_seconds is None:
                return await fn()
            try:
                async with asyncio.timeout(policy.timeout_seconds):
                    return await fn()
            except TimeoutError as exc:
                raise TimeoutExceededError(
                    f"attempt {outcome.attempts} exceeded timeout_seconds={policy.timeout_seconds}"
                ) from exc
        except TransientError as exc:
            outcome.errors.append(exc.error_type)
            if outcome.attempts > policy.max_retries:
                raise
            delay = policy.delay_for(outcome.attempts, exc.retry_after_seconds)
            outcome.waited_seconds += delay
            await sleep(delay)
