"""Model provider contract.

Applications and judges talk to models only through :class:`ModelProvider`. Swapping the
mock for OpenAI, Anthropic or a local Ollama model is a configuration change; the code path
for prompt building, parsing, tracing, retries, caching and cost accounting stays identical.

``metadata`` carries structured hints (task name, question, passages). Real providers ignore
it and read the prompt; the mock provider uses it to behave deterministically.
"""

from __future__ import annotations

from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from evalbench.hashing import sha256_hex


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class CompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: float = 0.0
    max_tokens: int = 512
    json_output: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    def cache_key(self, provider: str) -> str:
        """Everything that can change the answer is part of the key; metadata is too (mock input)."""
        return sha256_hex({"provider": provider, **self.model_dump(mode="json")})


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class CompletionResponse(BaseModel):
    text: str
    model: str
    provider: str
    usage: Usage = Field(default_factory=Usage)
    finish_reason: str | None = None
    cost_usd: float | None = Field(None, description="Cost actually paid for this call (0 on cache hit).")
    list_cost_usd: float | None = Field(None, description="What the call costs uncached.")
    latency_ms: float = 0.0
    attempts: int = 1
    cached: bool = False


@runtime_checkable
class ModelProvider(Protocol):
    name: str

    async def complete(self, request: CompletionRequest) -> CompletionResponse: ...


def estimate_tokens(text: str) -> int:
    """Rough tokenizer-free estimate (~4 characters per token for English).

    Used only by the mock and as a fallback when a provider omits usage. Real providers report
    exact counts and those are what get recorded.
    """
    return max(1, round(len(text) / 4))
