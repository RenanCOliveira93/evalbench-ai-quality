"""Evaluate any application that exposes an HTTP endpoint.

Contract: ``POST <url>`` with ``{"input": ..., "case_id": ...}`` returns a JSON body matching
:class:`AppOutput` (unknown fields are kept in ``raw``). HTTP failures use the same
transient/permanent mapping as providers, so retries behave the same.
"""

from __future__ import annotations

from typing import ClassVar

import httpx
from pydantic import Field

from evalbench.adapters.applications.base import AppConfig, AppContext, Application, AppOutput
from evalbench.adapters.providers.http_providers import raise_for_status
from evalbench.datasets.schema import TaskType
from evalbench.errors import ProviderUnavailableError, TimeoutExceededError
from evalbench.runners.retry import RetryPolicy, call_with_retry
from evalbench.tracing import otel


class HttpAppConfig(AppConfig):
    prompt_version: str = "external"
    url: str
    task: TaskType = TaskType.RAG
    headers: dict[str, str] = Field(default_factory=dict)


class HttpApplication(Application):
    task_type: ClassVar[TaskType] = TaskType.RAG
    config: HttpAppConfig

    def __init__(
        self,
        name: str,
        version: str,
        config: HttpAppConfig,
        *,
        client: httpx.AsyncClient | None = None,
        policy: RetryPolicy | None = None,
    ) -> None:
        super().__init__(name, version, config)
        self._client = client or httpx.AsyncClient(timeout=60.0)
        self._policy = policy or RetryPolicy()

    async def _call(self, payload: dict[str, str]) -> AppOutput:
        try:
            response = await self._client.post(self.config.url, json=payload, headers=self.config.headers)
        except httpx.TimeoutException as exc:
            raise TimeoutExceededError(repr(exc)) from exc
        except httpx.TransportError as exc:
            raise ProviderUnavailableError(repr(exc)) from exc
        raise_for_status(self.name, response)
        body = response.json()
        known = set(AppOutput.model_fields)
        extra = {k: v for k, v in body.items() if k not in known}
        output = AppOutput.model_validate({k: v for k, v in body.items() if k in known})
        output.raw.update(extra)
        return output

    async def run(self, case_input: str, ctx: AppContext) -> AppOutput:
        with otel.span("http application", "application", **{"http.url": self.config.url}):
            return await call_with_retry(
                lambda: self._call({"input": case_input, "case_id": ctx.case_id}), self._policy
            )
