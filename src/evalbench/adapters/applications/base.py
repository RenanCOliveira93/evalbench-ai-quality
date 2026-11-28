"""Application adapter contract.

An *application* is the system under test (a RAG service, an agent, a classifier) at a
specific *version* with a specific *config*. The runner only ever hands it ``case.input`` --
never the expected answer, facts or labels -- so gold data cannot leak into the output.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from evalbench.adapters.providers.base import ModelProvider
from evalbench.datasets.schema import TaskType
from evalbench.hashing import sha256_hex


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    observation: str | None = None


class AppOutput(BaseModel):
    answer: str | None = None
    label: str | None = None
    retrieved_doc_ids: list[str] = Field(default_factory=list, description="Ranked, de-duplicated.")
    context: list[str] = Field(default_factory=list, description="Passages shown to the generator.")
    citations: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    escalated: bool | None = None
    steps: int = 0
    format_valid: bool = True
    raw: dict[str, Any] = Field(default_factory=dict)


class AppContext(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    provider: Any  # ModelProvider; Any keeps pydantic out of Protocol validation
    model: str
    temperature: float = 0.0
    case_id: str = ""


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_version: str
    model: str | None = Field(None, description="Overrides EVALBENCH_MODEL for this version.")
    max_tokens: int = 400


class Application(ABC):
    task_type: ClassVar[TaskType]

    def __init__(self, name: str, version: str, config: AppConfig) -> None:
        self.name = name
        self.version = version
        self.config = config

    @property
    def release_id(self) -> str:
        return f"{self.name}@{self.version}"

    def config_fingerprint(self) -> dict[str, Any]:
        return {"application": self.name, "type": self.task_type.value, **self.config.model_dump(mode="json")}

    def config_hash(self) -> str:
        return sha256_hex(self.config_fingerprint())

    def model_for(self, ctx: AppContext) -> str:
        return self.config.model or ctx.model

    @abstractmethod
    async def run(self, case_input: str, ctx: AppContext) -> AppOutput: ...


def provider_of(ctx: AppContext) -> ModelProvider:
    provider: ModelProvider = ctx.provider
    return provider
