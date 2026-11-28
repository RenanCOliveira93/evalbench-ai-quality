"""Runtime configuration.

Every knob is an environment variable prefixed with ``EVALBENCH_`` (``top_k`` ->
``EVALBENCH_TOP_K``) and can also be overridden per run from the CLI or the API.
``docs/configuration.md`` explains, for each knob, what it controls, its default, why that
default was chosen, how to change it and which risk grows when you do.

The defaults run fully offline: mock providers, SQLite, in-memory cache, local artifact
directory, no MLflow server, no OTLP collector. No API key is ever required to run the tests.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["mock", "openai", "anthropic", "ollama"]

DEFAULT_ANONYMIZATION_SALT = "evalbench-local-development-salt"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EVALBENCH_", env_file=".env", extra="ignore")

    # --- Providers ---------------------------------------------------------------------------
    provider: ProviderName = Field("mock", description="Model provider used by applications under test.")
    model: str = Field("mock-llm-small", description="Model name passed to the provider.")
    judge_provider: ProviderName = Field("mock", description="Provider used by LLM-as-a-Judge.")
    judge_model: str = Field("mock-judge", description="Model used by the judge.")
    judge_temperature: float = Field(
        0.0, ge=0.0, le=2.0, description="Sampling temperature of the judge. 0 = most repeatable."
    )
    judge_panel_models: list[str] = Field(
        default_factory=list, description="Extra judge models used on high/critical-risk cases."
    )
    generation_temperature: float = Field(0.0, ge=0.0, le=2.0)
    mock_latency_scale: float = Field(
        0.0, ge=0.0, le=10.0, description="1.0 = mock sleeps its simulated latency; 0 = instant (tests)."
    )
    mock_transient_failure_rate: float = Field(0.0, ge=0.0, le=1.0, description="Fault injection.")
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: SecretStr | None = None
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    ollama_base_url: str = "http://localhost:11434"

    # --- Retrieval (RAG applications) ----------------------------------------------------------
    top_k: int = Field(5, ge=1, le=100, description="Passages retrieved per question.")

    # --- Runner --------------------------------------------------------------------------------
    concurrency_limit: int = Field(8, ge=1, le=256, description="Cases executing at the same time.")
    timeout_seconds: float = Field(30.0, gt=0, le=600, description="Wall-clock limit of one attempt.")
    max_retries: int = Field(3, ge=0, le=10, description="Extra attempts after a transient failure.")
    retry_base_delay_seconds: float = Field(0.5, ge=0, le=60)
    retry_max_delay_seconds: float = Field(8.0, ge=0, le=300)
    max_budget_usd: float = Field(5.0, ge=0, description="Hard spend ceiling per run (provider cost).")
    cache_enabled: bool = Field(True, description="Reuse identical provider calls from the response cache.")
    cache_ttl_seconds: int = Field(7 * 24 * 3600, ge=0)

    # --- Statistics and gates ------------------------------------------------------------------
    confidence_level: float = Field(0.95, gt=0.5, lt=1.0)
    bootstrap_resamples: int = Field(2000, ge=100, le=100_000)
    random_seed: int = 42
    gate_threshold: float = Field(
        0.02,
        ge=0.0,
        le=1.0,
        description="Default tolerated drop (absolute, 0.02 = 2 percentage points) of a quality metric.",
    )
    gates_file: Path = Path("config/gates.yaml")
    min_segment_size: int = Field(5, ge=1, description="Segments smaller than this are reported, not gated.")

    # --- Human review --------------------------------------------------------------------------
    human_review_sample_size: int = Field(20, ge=0)

    # --- Storage and infrastructure ------------------------------------------------------------
    data_dir: Path = Path("data")
    rubrics_dir: Path = Path("rubrics")
    work_dir: Path = Path(".evalbench")
    database_url: str = "sqlite:///.evalbench/evalbench.db"
    redis_url: str | None = None
    s3_endpoint_url: str | None = None
    s3_bucket: str = "evalbench"
    s3_access_key: SecretStr | None = None
    s3_secret_key: SecretStr | None = None
    mlflow_tracking_uri: str | None = None
    mlflow_experiment: str = "evalbench"
    otlp_endpoint: str | None = None
    service_name: str = "evalbench"
    alert_webhook_url: str | None = None
    anonymization_salt: SecretStr = SecretStr(DEFAULT_ANONYMIZATION_SALT)
    pricing_file: Path = Path("config/pricing.yaml")

    @model_validator(mode="after")
    def _check_retry_window(self) -> Settings:
        if self.retry_max_delay_seconds < self.retry_base_delay_seconds:
            raise ValueError("retry_max_delay_seconds must be >= retry_base_delay_seconds")
        return self

    @property
    def uses_live_provider(self) -> bool:
        return self.provider != "mock" or self.judge_provider != "mock"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
