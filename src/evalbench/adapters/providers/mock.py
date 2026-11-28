"""Deterministic offline provider.

The mock does not pretend to be intelligent. For each ``metadata["task"]`` it runs a small,
transparent policy (extractive answering, lexicon classification, rule-based tool planning,
heuristic judging) so the whole platform -- retries, cache, traces, metrics, statistics,
gates, reports -- can be exercised without network access or API keys.

Determinism: the same request always produces the same text. Optional fault injection
(``transient_failure_rate``) fails a request's *first* attempts deterministically so retry
behaviour is testable, and simulated latency is spent with a real ``asyncio.sleep`` so
wall-clock measurements, timeouts and concurrency limits behave like the real thing.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections import defaultdict
from collections.abc import Callable

from evalbench.adapters.providers import mock_behaviors
from evalbench.adapters.providers.base import (
    CompletionRequest,
    CompletionResponse,
    Usage,
    estimate_tokens,
)
from evalbench.errors import InvalidRequestError, RateLimitError

Behavior = Callable[[CompletionRequest], str]

DEFAULT_BEHAVIORS: dict[str, Behavior] = {
    "rag_answer": mock_behaviors.rag_answer,
    "classify": mock_behaviors.classify,
    "agent_plan": mock_behaviors.agent_plan,
    "judge_pointwise": mock_behaviors.judge_pointwise,
    "judge_pairwise": mock_behaviors.judge_pairwise,
    "echo": lambda r: r.messages[-1].content,
}


class MockProvider:
    name = "mock"

    def __init__(
        self,
        *,
        behaviors: dict[str, Behavior] | None = None,
        base_latency_ms: float = 120.0,
        latency_ms_per_1k_tokens: float = 250.0,
        latency_scale: float = 0.0,
        transient_failure_rate: float = 0.0,
        failures_per_request: int = 1,
    ) -> None:
        self.behaviors = {**DEFAULT_BEHAVIORS, **(behaviors or {})}
        self.base_latency_ms = base_latency_ms
        self.latency_ms_per_1k_tokens = latency_ms_per_1k_tokens
        self.latency_scale = latency_scale
        self.transient_failure_rate = transient_failure_rate
        self.failures_per_request = failures_per_request
        self.calls = 0
        self._failures: dict[str, int] = defaultdict(int)

    def _should_fail(self, key: str) -> bool:
        if self.transient_failure_rate <= 0:
            return False
        bucket = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        if bucket >= self.transient_failure_rate:
            return False
        if self._failures[key] >= self.failures_per_request:
            return False
        self._failures[key] += 1
        return True

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.calls += 1
        task = str(request.metadata.get("task", "echo"))
        behavior = self.behaviors.get(task)
        if behavior is None:
            raise InvalidRequestError(f"mock provider has no behaviour for task {task!r}")
        key = request.cache_key(self.name)
        prompt = "\n".join(m.content for m in request.messages)
        input_tokens = estimate_tokens(prompt)
        # Larger "models" are slower, as in real life.
        size_factor = 2.5 if "large" in request.model else 1.0
        latency_ms = (
            self.base_latency_ms + self.latency_ms_per_1k_tokens * input_tokens / 1000
        ) * size_factor
        if self.latency_scale > 0:
            await asyncio.sleep(latency_ms * self.latency_scale / 1000)
        if self._should_fail(key):
            raise RateLimitError("mock: injected rate limit (HTTP 429)", retry_after_seconds=0.0)
        text = behavior(request)
        return CompletionResponse(
            text=text,
            model=request.model,
            provider=self.name,
            usage=Usage(input_tokens=input_tokens, output_tokens=estimate_tokens(text)),
            finish_reason="stop",
        )
