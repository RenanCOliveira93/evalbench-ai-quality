from __future__ import annotations

import asyncio
from collections.abc import Callable

from evalbench.adapters.providers.base import CompletionRequest, CompletionResponse, Usage
from evalbench.adapters.providers.mock import MockProvider


class CountingProvider:
    """Wraps the mock, records the maximum number of concurrent calls."""

    name = "mock"

    def __init__(self, delay: float = 0.01, inner: MockProvider | None = None) -> None:
        self.inner = inner or MockProvider()
        self.delay = delay
        self.in_flight = 0
        self.max_in_flight = 0
        self.calls = 0

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.calls += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            return await self.inner.complete(request)
        finally:
            self.in_flight -= 1


class ScriptedProvider:
    """Returns texts (or raises exceptions) from a script, in order."""

    def __init__(
        self, script: list[str | Exception | Callable[[CompletionRequest], str]], name: str = "mock"
    ) -> None:
        self.script = list(script)
        self.name = name
        self.calls = 0

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.calls += 1
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        text = item(request) if callable(item) else item
        return CompletionResponse(
            text=text, model=request.model, provider=self.name, usage=Usage(input_tokens=10, output_tokens=5)
        )
