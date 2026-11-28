"""Run and result records."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from evalbench.adapters.applications.base import AppOutput
from evalbench.datasets.schema import Split
from evalbench.judges.judge import JudgeVerdict
from evalbench.tracing.otel import SpanRecord


class CaseStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


class RunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class RunSpec(BaseModel):
    """What to run. Its identity-relevant parts become ``config_hash``."""

    dataset_ref: str
    application: str
    version: str
    split: Split | None = None
    tags: dict[str, str] = Field(default_factory=dict)
    rubrics: list[str] | None = Field(None, description="rubric_id@version; None = defaults for the task.")
    overrides: dict[str, Any] = Field(default_factory=dict, description="Per-run app config overrides.")
    run_salt: str | None = Field(None, description="Set to force a distinct run (e.g. repeated trials).")
    allow_draft: bool = Field(False, description="Allow unapproved datasets (never for gates).")


class CaseResult(BaseModel):
    run_key: str
    case_id: str
    status: CaseStatus
    error_type: str | None = None
    error_message: str | None = None
    output: AppOutput | None = None
    metrics: dict[str, float | None] = Field(default_factory=dict)
    judgments: list[JudgeVerdict] = Field(default_factory=list)
    judge_errors: list[str] = Field(default_factory=list)
    spans: list[SpanRecord] = Field(default_factory=list)
    trace_id: str | None = None
    latency_ms: float | None = Field(None, description="Application wall-clock time (judging excluded).")
    cost_usd: float | None = Field(None, description="Application provider cost actually paid.")
    list_cost_usd: float | None = Field(None, description="Application cost without cache.")
    judge_cost_usd: float | None = None
    cost_unknown: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    cache_hits: int = 0
    attempts: int = 0
    retries: int = 0
    provider: str | None = None
    tags: dict[str, str] = Field(default_factory=dict)
    weight: float = 1.0
    critical: bool = False

    @property
    def fully_cached(self) -> bool:
        return self.llm_calls > 0 and self.cache_hits == self.llm_calls


class MetricSummary(BaseModel):
    mean: float | None
    low: float | None = None
    high: float | None = None
    n: int = 0


class RunSummary(BaseModel):
    n_cases: int
    n_succeeded: int
    n_failed: int
    n_skipped: int
    quality: dict[str, MetricSummary] = Field(default_factory=dict)
    operational: dict[str, float | None] = Field(default_factory=dict)
    errors_by_type: dict[str, int] = Field(default_factory=dict)
    errors_by_provider: dict[str, int] = Field(default_factory=dict)
    confusion_matrix: dict[str, dict[str, int]] | None = None
    per_class: dict[str, dict[str, float]] | None = None


class RunRecord(BaseModel):
    run_key: str
    dataset_ref: str
    dataset_hash: str
    application: str
    application_version: str
    config_hash: str
    config: dict[str, Any]
    status: RunStatus
    summary: RunSummary | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    total_cost_usd: float = 0.0
    reused: bool = Field(False, description="True when the idempotency key matched a completed run.")
