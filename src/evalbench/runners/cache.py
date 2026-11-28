"""Response cache -- an optimization, never a measurement.

The *result store* holds what happened when a case really ran (output, latency, cost,
errors). The *response cache* holds provider responses keyed by the exact request so that a
re-run, a resumed run or a judge re-scoring does not pay twice.

Keeping them apart matters because a cache hit has ~0 ms latency and $0 cost. If cached calls
were mixed into results unflagged, a candidate re-run from cache would look 100x faster and
free, and the latency/cost gates would wave it through. So:

* every cached response is marked ``cached=True`` and its span ``evalbench.cache_hit=true``;
* ``cost_usd`` is 0 for a hit while ``list_cost_usd`` keeps the uncached price;
* operational metrics (latency percentiles, cost per case) are computed from non-cached
  calls, and the report shows the cache hit rate next to them;
* only deterministic requests (temperature 0) are cached: caching a sampled answer would
  freeze one random draw and hide variance.
"""

from __future__ import annotations

import time
from typing import Protocol

from evalbench.adapters.providers.base import CompletionResponse


class ResponseCache(Protocol):
    async def get(self, key: str) -> CompletionResponse | None: ...
    async def set(self, key: str, value: CompletionResponse, ttl_seconds: int) -> None: ...


class NullCache:
    async def get(self, key: str) -> CompletionResponse | None:
        return None

    async def set(self, key: str, value: CompletionResponse, ttl_seconds: int) -> None:
        return None


class InMemoryCache:
    def __init__(self, max_items: int = 50_000) -> None:
        self._data: dict[str, tuple[float, str]] = {}
        self._max_items = max_items
        self.hits = 0
        self.misses = 0

    async def get(self, key: str) -> CompletionResponse | None:
        item = self._data.get(key)
        if item is None or (item[0] and item[0] < time.time()):
            self._data.pop(key, None)
            self.misses += 1
            return None
        self.hits += 1
        return CompletionResponse.model_validate_json(item[1])

    async def set(self, key: str, value: CompletionResponse, ttl_seconds: int) -> None:
        if len(self._data) >= self._max_items:
            self._data.pop(next(iter(self._data)))
        expires = time.time() + ttl_seconds if ttl_seconds else 0.0
        self._data[key] = (expires, value.model_dump_json())


class RedisCache:
    """Shared cache for API workers and CI agents (``EVALBENCH_REDIS_URL``)."""

    def __init__(self, url: str, prefix: str = "evalbench:resp:") -> None:
        from redis import asyncio as aioredis  # noqa: PLC0415 - optional dependency

        self._redis = aioredis.from_url(url)
        self._prefix = prefix

    async def get(self, key: str) -> CompletionResponse | None:
        raw = await self._redis.get(self._prefix + key)
        return None if raw is None else CompletionResponse.model_validate_json(raw)

    async def set(self, key: str, value: CompletionResponse, ttl_seconds: int) -> None:
        await self._redis.set(self._prefix + key, value.model_dump_json(), ex=ttl_seconds or None)
