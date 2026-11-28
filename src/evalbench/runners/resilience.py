"""Wraps any :class:`ModelProvider` with cache, timeout, retry, cost and an ``llm`` span."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from evalbench.adapters.providers.base import CompletionRequest, CompletionResponse, ModelProvider
from evalbench.adapters.providers.pricing import PriceTable
from evalbench.runners.cache import NullCache, ResponseCache
from evalbench.runners.retry import RetryOutcome, RetryPolicy, call_with_retry
from evalbench.tracing import otel

_BYPASS_CACHE_READS: ContextVar[bool] = ContextVar("evalbench_bypass_cache_reads", default=False)


@contextmanager
def bypass_cache_reads(enabled: bool = True) -> Iterator[None]:
    """Within this context, never *serve* cached responses (fresh responses are still stored).

    Used for repeated trials (``run_salt``): a trial that replays yesterday's cached answers
    measures nothing new -- no latency, no variance, no provider behaviour. Asyncio tasks
    created inside the context inherit the flag.
    """
    token = _BYPASS_CACHE_READS.set(enabled)
    try:
        yield
    finally:
        _BYPASS_CACHE_READS.reset(token)


class ResilientProvider:
    def __init__(
        self,
        inner: ModelProvider,
        *,
        policy: RetryPolicy,
        prices: PriceTable,
        cache: ResponseCache | None = None,
        cache_ttl_seconds: int = 0,
        component: str = "application",
    ) -> None:
        self.inner = inner
        self.name = inner.name
        self.policy = policy
        self.prices = prices
        self.cache: ResponseCache = cache or NullCache()
        self.cache_ttl_seconds = cache_ttl_seconds
        self.component = component

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        operation = str(request.metadata.get("task", "chat"))
        cacheable = request.temperature == 0
        key = request.cache_key(self.inner.name)
        with otel.span(
            f"llm {operation}",
            "llm",
            **{
                otel.MODEL: request.model,
                otel.PROVIDER: self.inner.name,
                otel.OPERATION: operation,
                otel.PROMPT_VERSION: request.metadata.get("prompt_version"),
                otel.COMPONENT: self.component,
            },
        ) as s:
            started = time.perf_counter()
            read_cache = cacheable and not _BYPASS_CACHE_READS.get()
            cached = await self.cache.get(key) if read_cache else None
            if cached is not None:
                response = cached.model_copy(
                    update={
                        "cached": True,
                        "cost_usd": 0.0,
                        "latency_ms": (time.perf_counter() - started) * 1000,
                        "attempts": 0,
                    }
                )
            else:
                outcome = RetryOutcome()
                try:
                    raw = await call_with_retry(
                        lambda: self.inner.complete(request), self.policy, outcome=outcome
                    )
                finally:
                    otel.set_attributes(s, **{otel.ATTEMPTS: outcome.attempts})
                list_cost = self.prices.cost(raw.provider, raw.model, raw.usage)
                response = raw.model_copy(
                    update={
                        "cost_usd": list_cost,
                        "list_cost_usd": list_cost,
                        "latency_ms": (time.perf_counter() - started) * 1000,
                        "attempts": outcome.attempts,
                    }
                )
                if cacheable:
                    await self.cache.set(key, response, self.cache_ttl_seconds)
            otel.set_attributes(
                s,
                **{
                    otel.INPUT_TOKENS: response.usage.input_tokens,
                    otel.OUTPUT_TOKENS: response.usage.output_tokens,
                    otel.COST_USD: response.cost_usd,
                    otel.LIST_COST_USD: response.list_cost_usd,
                    otel.CACHE_HIT: response.cached,
                    otel.LATENCY_MS: round(response.latency_ms, 3),
                },
            )
            return response
