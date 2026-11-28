"""Real providers over plain HTTP (OpenAI, Anthropic, Ollama).

We call the public REST APIs with ``httpx`` instead of vendor SDKs so the error taxonomy is
ours: every HTTP failure is mapped to :class:`TransientError` (retry) or
:class:`PermanentError` (fail fast). Tests drive these classes with
``httpx.MockTransport`` -- no key, no network.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from evalbench.adapters.providers.base import (
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
    Usage,
    estimate_tokens,
)
from evalbench.errors import (
    AuthenticationError,
    InvalidRequestError,
    PermanentError,
    ProviderUnavailableError,
    RateLimitError,
    TimeoutExceededError,
)

TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def raise_for_status(provider: str, response: httpx.Response) -> None:
    status = response.status_code
    if status < 400:
        return
    body = response.text[:300]
    message = f"{provider} HTTP {status}: {body}"
    if status == 429:
        raise RateLimitError(message, retry_after_seconds=_retry_after(response))
    if status in TRANSIENT_STATUS:
        raise ProviderUnavailableError(message, retry_after_seconds=_retry_after(response))
    if status in (401, 403):
        raise AuthenticationError(f"{provider} rejected the credentials (HTTP {status})")
    if status in (400, 404, 413, 422):
        raise InvalidRequestError(message)
    raise PermanentError(message)


class _HttpProvider:
    name = "http"

    def __init__(self, *, base_url: str, client: httpx.AsyncClient | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(600.0))

    async def _post(self, path: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        try:
            response = await self._client.post(f"{self.base_url}{path}", json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise TimeoutExceededError(f"{self.name}: {exc!r}") from exc
        except httpx.TransportError as exc:
            raise ProviderUnavailableError(f"{self.name}: {exc!r}") from exc
        raise_for_status(self.name, response)
        data: dict[str, Any] = response.json()
        return data

    async def aclose(self) -> None:
        await self._client.aclose()


def _split_system(messages: list[ChatMessage]) -> tuple[str | None, list[dict[str, str]]]:
    system = "\n\n".join(m.content for m in messages if m.role == "system") or None
    rest = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
    return system, rest


class OpenAIProvider(_HttpProvider):
    """Chat Completions API (``POST /chat/completions``). Works with compatible gateways too."""

    name = "openai"

    def __init__(self, *, api_key: str, base_url: str, client: httpx.AsyncClient | None = None) -> None:
        super().__init__(base_url=base_url, client=client)
        self._api_key = api_key

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.json_output:
            payload["response_format"] = {"type": "json_object"}
        started = time.perf_counter()
        data = await self._post("/chat/completions", payload, {"Authorization": f"Bearer {self._api_key}"})
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        return CompletionResponse(
            text=choice["message"].get("content") or "",
            model=data.get("model", request.model),
            provider=self.name,
            usage=Usage(
                input_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
            ),
            finish_reason=choice.get("finish_reason"),
            latency_ms=(time.perf_counter() - started) * 1000,
        )


class AnthropicProvider(_HttpProvider):
    """Messages API (``POST /messages``)."""

    name = "anthropic"
    api_version = "2023-06-01"

    def __init__(self, *, api_key: str, base_url: str, client: httpx.AsyncClient | None = None) -> None:
        super().__init__(base_url=base_url, client=client)
        self._api_key = api_key

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        system, messages = _split_system(request.messages)
        payload: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "messages": messages,
        }
        if system:
            payload["system"] = system
        started = time.perf_counter()
        data = await self._post(
            "/messages",
            payload,
            {"x-api-key": self._api_key, "anthropic-version": self.api_version},
        )
        text = "".join(
            block.get("text", "") for block in data.get("content", []) if block.get("type") == "text"
        )
        usage = data.get("usage") or {}
        return CompletionResponse(
            text=text,
            model=data.get("model", request.model),
            provider=self.name,
            usage=Usage(
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
            ),
            finish_reason=data.get("stop_reason"),
            latency_ms=(time.perf_counter() - started) * 1000,
        )


class OllamaProvider(_HttpProvider):
    """Local models through Ollama (``POST /api/chat``). Zero marginal cost, real latency."""

    name = "ollama"

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
            "stream": False,
            "options": {"temperature": request.temperature, "num_predict": request.max_tokens},
        }
        if request.json_output:
            payload["format"] = "json"
        started = time.perf_counter()
        data = await self._post("/api/chat", payload, {})
        text = (data.get("message") or {}).get("content", "")
        prompt = "\n".join(m.content for m in request.messages)
        return CompletionResponse(
            text=text,
            model=data.get("model", request.model),
            provider=self.name,
            usage=Usage(
                input_tokens=int(data.get("prompt_eval_count") or estimate_tokens(prompt)),
                output_tokens=int(data.get("eval_count") or estimate_tokens(text)),
            ),
            finish_reason=data.get("done_reason"),
            latency_ms=(time.perf_counter() - started) * 1000,
        )
