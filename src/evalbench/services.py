"""Composition root: build every component from :class:`Settings`.

Offline defaults (mock providers, SQLite, in-memory cache, null tracker) are swapped for real
infrastructure purely through environment variables -- no code changes.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path

from evalbench.adapters.applications.registry import AppCatalog
from evalbench.adapters.providers.base import ModelProvider
from evalbench.adapters.providers.factory import build_provider
from evalbench.adapters.providers.mock import MockProvider
from evalbench.adapters.providers.pricing import PriceTable
from evalbench.config import DEFAULT_ANONYMIZATION_SALT, Settings
from evalbench.datasets.anonymize import Anonymizer
from evalbench.datasets.registry import DatasetRegistry, SqlDatasetStore
from evalbench.db import make_engine
from evalbench.judges.judge import JudgePanel, LLMJudge
from evalbench.judges.pairwise import PairwiseJudge
from evalbench.judges.rubric import RubricRegistry
from evalbench.runners.cache import InMemoryCache, NullCache, RedisCache, ResponseCache
from evalbench.runners.resilience import ResilientProvider
from evalbench.runners.retry import RetryPolicy
from evalbench.runners.runner import ExperimentRunner, RunnerOptions
from evalbench.runners.store import ResultStore
from evalbench.tracing.otel import configure_tracing
from evalbench.tracking.base import ExperimentTracker, NullTracker

log = logging.getLogger(__name__)


@dataclass
class Services:
    settings: Settings
    datasets: DatasetRegistry
    catalog: AppCatalog
    store: ResultStore
    rubrics: RubricRegistry
    app_provider: ResilientProvider
    judge_provider: ResilientProvider
    judges: JudgePanel
    pairwise: PairwiseJudge
    runner: ExperimentRunner
    tracker: ExperimentTracker
    cache: ResponseCache


def build_cache(settings: Settings) -> ResponseCache:
    if not settings.cache_enabled:
        return NullCache()
    if settings.redis_url:
        return RedisCache(settings.redis_url)
    return InMemoryCache()


def build_tracker(settings: Settings) -> ExperimentTracker:
    if not settings.mlflow_tracking_uri:
        return NullTracker()
    from evalbench.tracking.mlflow_tracker import MlflowTracker  # noqa: PLC0415

    return MlflowTracker(settings.mlflow_tracking_uri, settings.mlflow_experiment)


def build_services(
    settings: Settings,
    *,
    app_inner: ModelProvider | None = None,
    judge_inner: ModelProvider | None = None,
    tracker: ExperimentTracker | None = None,
    cache: ResponseCache | None = None,
    configure_otel: bool = True,
) -> Services:
    if settings.anonymization_salt.get_secret_value() == DEFAULT_ANONYMIZATION_SALT:
        log.warning(
            "using the development anonymization salt; set EVALBENCH_ANONYMIZATION_SALT in production"
        )
    if configure_otel:
        configure_tracing(service_name=settings.service_name, otlp_endpoint=settings.otlp_endpoint)
    engine = make_engine(settings.database_url)
    datasets = DatasetRegistry(
        SqlDatasetStore(engine), Anonymizer(settings.anonymization_salt.get_secret_value())
    )
    catalog = AppCatalog.load(Path("config/apps.yaml"))
    store = ResultStore(engine)
    rubrics = RubricRegistry(settings.rubrics_dir)
    prices = PriceTable.load(settings.pricing_file)
    cache = cache if cache is not None else build_cache(settings)
    policy = RetryPolicy(
        max_retries=settings.max_retries,
        base_delay_seconds=settings.retry_base_delay_seconds,
        max_delay_seconds=settings.retry_max_delay_seconds,
        timeout_seconds=settings.timeout_seconds,
        rng=random.Random(settings.random_seed),
    )
    shared_mock = MockProvider(
        latency_scale=settings.mock_latency_scale,
        transient_failure_rate=settings.mock_transient_failure_rate,
    )
    app_provider = ResilientProvider(
        app_inner or build_provider(settings, "app", mock=shared_mock),
        policy=policy,
        prices=prices,
        cache=cache,
        cache_ttl_seconds=settings.cache_ttl_seconds,
        component="application",
    )
    judge_provider = ResilientProvider(
        judge_inner or build_provider(settings, "judge", mock=shared_mock),
        policy=policy,
        prices=prices,
        cache=cache,
        cache_ttl_seconds=settings.cache_ttl_seconds,
        component="judge",
    )
    judge_models = [
        settings.judge_model,
        *[m for m in settings.judge_panel_models if m != settings.judge_model],
    ]
    judges = JudgePanel(
        [LLMJudge(judge_provider, m, temperature=settings.judge_temperature) for m in judge_models]
    )
    pairwise = PairwiseJudge(
        judge_provider,
        settings.judge_model,
        temperature=settings.judge_temperature,
        seed=settings.random_seed,
    )
    tracker = tracker or build_tracker(settings)
    runner = ExperimentRunner(
        datasets=datasets,
        catalog=catalog,
        store=store,
        rubrics=rubrics,
        app_provider=app_provider,
        judges=judges,
        tracker=tracker,
        options=RunnerOptions(
            concurrency_limit=settings.concurrency_limit,
            max_budget_usd=settings.max_budget_usd,
            generation_temperature=settings.generation_temperature,
            model=settings.model,
            judge_temperature=settings.judge_temperature,
            confidence_level=settings.confidence_level,
            bootstrap_resamples=settings.bootstrap_resamples,
            random_seed=settings.random_seed,
            defaults={"top_k": settings.top_k},
        ),
    )
    return Services(
        settings=settings,
        datasets=datasets,
        catalog=catalog,
        store=store,
        rubrics=rubrics,
        app_provider=app_provider,
        judge_provider=judge_provider,
        judges=judges,
        pairwise=pairwise,
        runner=runner,
        tracker=tracker,
        cache=cache,
    )
