from __future__ import annotations

import asyncio
import random

import httpx
import pytest
from tests.helpers import ScriptedProvider

from evalbench.adapters.providers.base import ChatMessage, CompletionRequest
from evalbench.adapters.providers.factory import build_provider
from evalbench.adapters.providers.http_providers import AnthropicProvider, OllamaProvider, OpenAIProvider
from evalbench.adapters.providers.mock import MockProvider
from evalbench.adapters.providers.pricing import PriceTable
from evalbench.config import Settings
from evalbench.errors import (
    AuthenticationError,
    ConfigurationError,
    InvalidRequestError,
    OutputParseError,
    ProviderUnavailableError,
    RateLimitError,
    TimeoutExceededError,
)
from evalbench.runners.cache import InMemoryCache, NullCache
from evalbench.runners.resilience import ResilientProvider
from evalbench.runners.retry import RetryOutcome, RetryPolicy, call_with_retry


def req(temperature: float = 0.0, **meta: object) -> CompletionRequest:
    return CompletionRequest(
        model="mock-llm-small",
        temperature=temperature,
        messages=[ChatMessage(role="user", content="hi")],
        metadata={"task": "echo", **meta},
    )


async def no_sleep(_: float) -> None:
    return None


class TestRetry:
    async def test_retries_transient_then_succeeds(self) -> None:
        calls = {"n": 0}

        async def fn() -> str:
            calls["n"] += 1
            if calls["n"] < 3:
                raise RateLimitError("429")
            return "ok"

        outcome = RetryOutcome()
        assert await call_with_retry(fn, RetryPolicy(max_retries=3), outcome=outcome, sleep=no_sleep) == "ok"
        assert outcome.attempts == 3 and outcome.errors == ["rate_limited", "rate_limited"]

    async def test_permanent_error_is_not_retried(self) -> None:
        calls = {"n": 0}

        async def fn() -> str:
            calls["n"] += 1
            raise InvalidRequestError("400")

        with pytest.raises(InvalidRequestError):
            await call_with_retry(fn, RetryPolicy(max_retries=5), sleep=no_sleep)
        assert calls["n"] == 1

    async def test_gives_up_after_max_retries(self) -> None:
        outcome = RetryOutcome()

        async def fn() -> str:
            raise ProviderUnavailableError("503")

        with pytest.raises(ProviderUnavailableError):
            await call_with_retry(fn, RetryPolicy(max_retries=2), outcome=outcome, sleep=no_sleep)
        assert outcome.attempts == 3

    async def test_timeout_becomes_transient_and_is_retried(self) -> None:
        calls = {"n": 0}

        async def fn() -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                await asyncio.sleep(1)
            return "ok"

        policy = RetryPolicy(max_retries=1, timeout_seconds=0.02)
        assert await call_with_retry(fn, policy, sleep=no_sleep) == "ok"

    async def test_timeout_exhausted(self) -> None:
        async def fn() -> str:
            await asyncio.sleep(1)
            return "never"

        with pytest.raises(TimeoutExceededError):
            await call_with_retry(fn, RetryPolicy(max_retries=0, timeout_seconds=0.01), sleep=no_sleep)

    def test_backoff_is_capped_and_jittered(self) -> None:
        p = RetryPolicy(base_delay_seconds=1, max_delay_seconds=4, rng=random.Random(1))
        delays = [p.delay_for(n) for n in range(1, 8)]
        assert all(0 <= d <= 4 for d in delays)
        assert p.delay_for(1, retry_after=3) == 3  # Retry-After wins (within the cap)
        assert p.delay_for(1, retry_after=100) == 4


class TestResilientProvider:
    def _wrap(self, inner: object, cache: object | None = None) -> ResilientProvider:
        prices = PriceTable.load(__import__("pathlib").Path("config/pricing.yaml"))
        return ResilientProvider(
            inner,
            policy=RetryPolicy(max_retries=2, base_delay_seconds=0),
            prices=prices,
            cache=cache or InMemoryCache(),
            cache_ttl_seconds=60,
        )  # type: ignore[arg-type]

    async def test_cache_hit_is_flagged_and_free(self) -> None:
        p = self._wrap(MockProvider())
        first = await p.complete(req())
        second = await p.complete(req())
        assert not first.cached and first.cost_usd and first.cost_usd > 0
        assert second.cached and second.cost_usd == 0.0 and second.list_cost_usd == first.list_cost_usd
        assert second.attempts == 0

    async def test_sampled_requests_are_not_cached(self) -> None:
        inner = MockProvider()
        p = self._wrap(inner)
        await p.complete(req(temperature=0.7))
        second = await p.complete(req(temperature=0.7))
        assert not second.cached and inner.calls == 2

    async def test_retries_counted(self) -> None:
        inner = ScriptedProvider([RateLimitError("429"), "fine"])
        p = self._wrap(inner, NullCache())
        res = await p.complete(req())
        assert res.text == "fine" and res.attempts == 2

    async def test_unknown_model_has_no_cost(self) -> None:
        p = self._wrap(ScriptedProvider(["x"], name="openai"), NullCache())
        res = await p.complete(req())
        assert res.cost_usd is None

    async def test_mock_fault_injection_exercises_retry(self) -> None:
        inner = MockProvider(transient_failure_rate=1.0, failures_per_request=1)
        res = await self._wrap(inner, NullCache()).complete(req())
        assert res.attempts == 2


class TestMockProvider:
    async def test_deterministic(self) -> None:
        r = req(
            task="classify",
            text="I was charged twice",
            prompt_version="cls-v2",
            labels=["billing", "technical"],
        )
        a, b = await MockProvider().complete(r), await MockProvider().complete(r)
        assert a.text == b.text and '"billing"' in a.text

    async def test_unknown_task(self) -> None:
        with pytest.raises(InvalidRequestError):
            await MockProvider().complete(req(task="nope"))


def _transport(
    status: int, body: dict[str, object] | None = None, headers: dict[str, str] | None = None
) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body or {}, headers=headers)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class TestHttpProviders:
    async def test_openai_success(self) -> None:
        body = {
            "model": "m",
            "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 2},
        }
        p = OpenAIProvider(api_key="k", base_url="https://x/v1", client=_transport(200, body))
        res = await p.complete(req())
        assert res.text == "hello" and res.usage.input_tokens == 7 and res.provider == "openai"

    async def test_anthropic_success_and_system_split(self) -> None:
        seen: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen.update(__import__("json").loads(request.content))
            seen["headers"] = dict(request.headers)
            return httpx.Response(
                200,
                json={
                    "model": "c",
                    "content": [{"type": "text", "text": "hi"}],
                    "usage": {"input_tokens": 3, "output_tokens": 1},
                    "stop_reason": "end_turn",
                },
            )

        p = AnthropicProvider(
            api_key="k",
            base_url="https://x/v1",
            client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        r = CompletionRequest(
            model="c",
            messages=[ChatMessage(role="system", content="be brief"), ChatMessage(role="user", content="q")],
        )
        res = await p.complete(r)
        assert res.text == "hi" and seen["system"] == "be brief"
        assert seen["headers"]["anthropic-version"] == "2023-06-01"  # type: ignore[index]

    async def test_ollama_success(self) -> None:
        p = OllamaProvider(
            base_url="http://x",
            client=_transport(
                200, {"model": "l", "message": {"content": "yo"}, "prompt_eval_count": 4, "eval_count": 2}
            ),
        )
        res = await p.complete(req())
        assert res.text == "yo" and res.usage.output_tokens == 2

    @pytest.mark.parametrize(
        ("status", "exc"),
        [
            (429, RateLimitError),
            (503, ProviderUnavailableError),
            (401, AuthenticationError),
            (400, InvalidRequestError),
        ],
    )
    async def test_status_mapping(self, status: int, exc: type[Exception]) -> None:
        p = OpenAIProvider(
            api_key="k", base_url="https://x", client=_transport(status, {}, {"retry-after": "2"})
        )
        with pytest.raises(exc):
            await p.complete(req())

    async def test_retry_after_parsed(self) -> None:
        p = OpenAIProvider(
            api_key="k", base_url="https://x", client=_transport(429, {}, {"retry-after": "2"})
        )
        with pytest.raises(RateLimitError) as info:
            await p.complete(req())
        assert info.value.retry_after_seconds == 2

    async def test_network_errors_are_transient(self) -> None:
        def boom(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        p = OllamaProvider(base_url="http://x", client=httpx.AsyncClient(transport=httpx.MockTransport(boom)))
        with pytest.raises(ProviderUnavailableError):
            await p.complete(req())


class TestFactory:
    def test_mock_default_needs_no_key(self) -> None:
        assert build_provider(Settings(_env_file=None)).name == "mock"  # type: ignore[call-arg]

    def test_real_provider_requires_key(self) -> None:
        with pytest.raises(ConfigurationError, match="API_KEY"):
            build_provider(Settings(_env_file=None, provider="openai", model="some-model"))  # type: ignore[call-arg]

    def test_real_provider_requires_model(self) -> None:
        with pytest.raises(ConfigurationError, match="EVALBENCH_MODEL"):
            build_provider(Settings(_env_file=None, provider="anthropic", anthropic_api_key="k"))  # type: ignore[call-arg]

    def test_builds_each_real_provider(self) -> None:
        s = Settings(
            _env_file=None,
            provider="openai",
            model="m",
            openai_api_key="k",
            judge_provider="anthropic",
            judge_model="j",
            anthropic_api_key="k",
        )  # type: ignore[call-arg]
        assert build_provider(s).name == "openai"
        assert build_provider(s, "judge").name == "anthropic"
        assert build_provider(Settings(_env_file=None, provider="ollama", model="llama")).name == "ollama"  # type: ignore[call-arg]

    def test_settings_validate_retry_window(self) -> None:
        with pytest.raises(ValueError):
            Settings(_env_file=None, retry_base_delay_seconds=5, retry_max_delay_seconds=1)  # type: ignore[call-arg]


def test_output_parse_error_is_permanent() -> None:
    from evalbench.errors import PermanentError

    assert issubclass(OutputParseError, PermanentError)
