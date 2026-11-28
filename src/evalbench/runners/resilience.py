"""Wraps any :class:`ModelProvider` with cache, timeout, retry, cost and an ``llm`` span."""

from __future__ import annotations

import time

from evalbench.adapters.providers.base import CompletionRequest, CompletionResponse, ModelProvider
from evalbench.adapters.providers.pricing import PriceTable
from evalbench.runners.cache import NullCache, ResponseCache
from evalbench.runners.retry import RetryOutcome, RetryPolicy, call_with_retry
from evalbench.tracing import otel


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
            cached = await self.cache.get(key) if cacheable else None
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
