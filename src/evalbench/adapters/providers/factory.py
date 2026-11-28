"""Build providers from configuration. Mock by default; real providers only when asked."""

from __future__ import annotations

from typing import Literal

import httpx

from evalbench.adapters.providers.base import ModelProvider
from evalbench.adapters.providers.http_providers import AnthropicProvider, OllamaProvider, OpenAIProvider
from evalbench.adapters.providers.mock import MockProvider
from evalbench.config import ProviderName, Settings
from evalbench.errors import ConfigurationError


def _require_real_model(provider: str, model: str, env_var: str) -> None:
    if model.startswith("mock"):
        raise ConfigurationError(
            f"provider={provider} needs a real model name; set {env_var} (e.g. the model id from "
            "the provider's model list). EvalBench does not guess model names."
        )


def build_provider(
    settings: Settings,
    role: Literal["app", "judge"] = "app",
    *,
    client: httpx.AsyncClient | None = None,
    mock: MockProvider | None = None,
) -> ModelProvider:
    name: ProviderName = settings.provider if role == "app" else settings.judge_provider
    model = settings.model if role == "app" else settings.judge_model
    env_var = "EVALBENCH_MODEL" if role == "app" else "EVALBENCH_JUDGE_MODEL"
    if name == "mock":
        return mock or MockProvider()
    _require_real_model(name, model, env_var)
    if name == "openai":
        if settings.openai_api_key is None:
            raise ConfigurationError("provider=openai requires EVALBENCH_OPENAI_API_KEY")
        return OpenAIProvider(
            api_key=settings.openai_api_key.get_secret_value(),
            base_url=settings.openai_base_url,
            client=client,
        )
    if name == "anthropic":
        if settings.anthropic_api_key is None:
            raise ConfigurationError("provider=anthropic requires EVALBENCH_ANTHROPIC_API_KEY")
        return AnthropicProvider(
            api_key=settings.anthropic_api_key.get_secret_value(),
            base_url=settings.anthropic_base_url,
            client=client,
        )
    if name == "ollama":
        return OllamaProvider(base_url=settings.ollama_base_url, client=client)
    raise ConfigurationError(f"unknown provider {name!r}")
