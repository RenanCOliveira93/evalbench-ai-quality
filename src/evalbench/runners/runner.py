"""Experiment Runner.

For one ``RunSpec`` (dataset version x application version x config) the runner:

1. resolves the dataset (must be approved unless ``allow_draft``) and the application;
2. computes the idempotency key; a completed run with that key is returned as-is;
3. executes the remaining cases concurrently -- at most ``concurrency_limit`` at a time --
   each inside a root ``case`` span, with per-attempt timeout and transient-only retries
   applied to every provider call;
4. stops scheduling new cases once ``max_budget_usd`` is spent (in-flight cases finish, so
   the overshoot is bounded by ``concurrency_limit`` cases);
5. scores each output with deterministic metrics and the configured rubrics (judge failures
   are recorded on the case, they do not fail the application);
6. stores every case result as soon as it finishes (crash-safe resume), aggregates, and
   reports to the experiment tracker and Prometheus.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from evalbench.adapters.applications.base import AppContext, Application
from evalbench.adapters.applications.registry import AppCatalog
from evalbench.datasets.registry import DatasetRegistry, active_cases
from evalbench.datasets.schema import DatasetVersion, EvalCase, ReviewStatus, TaskType
from evalbench.errors import DatasetValidationError, EvalBenchError
from evalbench.judges.judge import JudgePanel
from evalbench.judges.rubric import Rubric, RubricRegistry
from evalbench.metrics import deterministic
from evalbench.metrics.aggregate import summarize
from evalbench.runners.idempotency import RunIdentity, make_identity
from evalbench.runners.models import CaseResult, CaseStatus, RunRecord, RunSpec, RunStatus
from evalbench.runners.resilience import ResilientProvider, bypass_cache_reads
from evalbench.runners.store import ResultStore
from evalbench.tracing import otel
from evalbench.tracing import prometheus as prom
from evalbench.tracking.base import ExperimentTracker, NullTracker

log = logging.getLogger(__name__)

DEFAULT_RUBRICS: dict[TaskType, list[str]] = {
    TaskType.RAG: ["groundedness@1.0.0", "answer_quality@1.0.0", "answer_relevance@1.0.0"],
    TaskType.AGENT: [],
    TaskType.CLASSIFIER: [],
}


@dataclass
class RunnerOptions:
    concurrency_limit: int = 8
    max_budget_usd: float = 5.0
    generation_temperature: float = 0.0
    model: str = "mock-llm-small"
    judge_temperature: float = 0.0
    confidence_level: float = 0.95
    bootstrap_resamples: int = 2000
    random_seed: int = 42
    defaults: dict[str, Any] | None = None  # e.g. {"top_k": settings.top_k}


class _Budget:
    def __init__(self, limit: float) -> None:
        self.limit = limit
        self.spent = 0.0

    @property
    def exhausted(self) -> bool:
        return self.limit > 0 and self.spent >= self.limit


class ExperimentRunner:
    def __init__(
        self,
        *,
        datasets: DatasetRegistry,
        catalog: AppCatalog,
        store: ResultStore,
        rubrics: RubricRegistry,
        app_provider: ResilientProvider,
        judges: JudgePanel,
        options: RunnerOptions,
        tracker: ExperimentTracker | None = None,
    ) -> None:
        self.datasets = datasets
        self.catalog = catalog
        self.store = store
        self.rubrics = rubrics
        self.app_provider = app_provider
        self.judges = judges
        self.options = options
        self.tracker = tracker or NullTracker()

    # -- planning -------------------------------------------------------------------------------
    def plan(self, spec: RunSpec) -> tuple[DatasetVersion, Application, list[Rubric], RunIdentity]:
        dataset = self.datasets.get_ref(spec.dataset_ref)
        if dataset.status != ReviewStatus.APPROVED and not spec.allow_draft:
            raise DatasetValidationError(
                f"{dataset.ref} is {dataset.status}; only approved datasets can be run"
            )
        app = self.catalog.build(
            spec.application, spec.version, overrides=spec.overrides, **(self.options.defaults or {})
        )
        rubric_refs = spec.rubrics if spec.rubrics is not None else DEFAULT_RUBRICS[dataset.task_type]
        rubrics = [self.rubrics.load(*ref.split("@", 1)) for ref in rubric_refs]
        judge_models = [j.model for j in self.judges.judges]
        fingerprint = {
            "app": app.config_fingerprint(),
            "provider": self.app_provider.name,
            "model": app.config.model or self.options.model,
            "generation_temperature": self.options.generation_temperature,
            "judge": {
                "provider": self.judges.judges[0].provider.name,
                "models": judge_models,
                "temperature": self.options.judge_temperature,
                "rubrics": [r.ref for r in rubrics],
            },
            "metrics_version": deterministic.METRICS_VERSION,
            "split": spec.split.value if spec.split else None,
            "tags": spec.tags,
            "run_salt": spec.run_salt,
        }
        identity = make_identity(
            dataset_ref=dataset.ref,
            dataset_hash=dataset.content_hash or dataset.compute_hash(),
            application=app.name,
            application_version=app.version,
            fingerprint=fingerprint,
        )
        return dataset, app, rubrics, identity

    # -- execution ------------------------------------------------------------------------------
    async def run(self, spec: RunSpec, *, force: bool = False) -> RunRecord:
        dataset, app, rubrics, identity = self.plan(spec)
        run_key = identity.run_key
        existing = self.store.get_run(run_key)
        if existing and existing.status == RunStatus.COMPLETED and not force:
            log.info("idempotent hit: %s already completed", run_key[:12])
            return existing.model_copy(update={"reused": True})
        self.store.create_run(
            RunRecord(
                run_key=run_key,
                dataset_ref=dataset.ref,
                dataset_hash=identity.dataset_hash,
                application=app.name,
                application_version=app.version,
                config_hash=identity.config_hash,
                config=identity.fingerprint,
                status=RunStatus.RUNNING,
                started_at=datetime.now(UTC),
            )
        )
        self.store.set_status(run_key, RunStatus.RUNNING)
        selected = {c.case_id for c in dataset.filter(split=spec.split, tags=spec.tags)}
        cases = [c for c in active_cases(dataset) if c.case_id in selected]
        done = set() if force else self.store.succeeded_case_ids(run_key)
        todo = [c for c in cases if c.case_id not in done]
        budget = _Budget(self.options.max_budget_usd)
        semaphore = asyncio.Semaphore(self.options.concurrency_limit)
        # A salted run is a repeated trial: it must re-query providers, not replay the cache.
        with bypass_cache_reads(spec.run_salt is not None):
            await asyncio.gather(
                *(self._guarded(semaphore, budget, run_key, dataset.task_type, app, rubrics, c) for c in todo)
            )
        results = [r for r in self.store.case_results(run_key) if r.case_id in {c.case_id for c in cases}]
        gold = {c.case_id: c.expected_label for c in cases if c.expected_label}
        summary = summarize(
            results,
            confidence=self.options.confidence_level,
            resamples=self.options.bootstrap_resamples,
            seed=self.options.random_seed,
            gold_labels=gold or None,
        )
        status = RunStatus.PARTIAL if summary.n_skipped else RunStatus.COMPLETED
        record = self.store.finish_run(
            run_key, status, summary, round(sum(r.cost_usd or 0 for r in results), 6)
        )
        for name, metric in summary.quality.items():
            if metric.mean is not None:
                prom.QUALITY.labels(app.name, app.version, name).set(metric.mean)
        self.tracker.log_run(record, results, dataset)
        return record

    async def _guarded(
        self,
        semaphore: asyncio.Semaphore,
        budget: _Budget,
        run_key: str,
        task_type: TaskType,
        app: Application,
        rubrics: list[Rubric],
        case: EvalCase,
    ) -> None:
        async with semaphore:
            if budget.exhausted:
                result = CaseResult(
                    run_key=run_key,
                    case_id=case.case_id,
                    status=CaseStatus.SKIPPED,
                    error_type="budget_exceeded",
                    error_message=f"max_budget_usd={budget.limit} reached",
                    tags=case.tags,
                    weight=case.weight,
                    critical=case.is_critical,
                )
            else:
                result = await self.run_case(run_key, task_type, app, rubrics, case)
                budget.spent += (result.cost_usd or 0.0) + (result.judge_cost_usd or 0.0)
        self.store.save_case_result(result)
        self._observe(app, result)

    @staticmethod
    def _observe(app: Application, result: CaseResult) -> None:
        prom.CASES.labels(app.name, app.version, result.status.value).inc()
        if result.latency_ms is not None and not result.fully_cached:
            prom.CASE_LATENCY.labels(app.name, app.version).observe(result.latency_ms / 1000)
        prom.LLM_COST.labels(app.name, "application").inc(result.cost_usd or 0.0)
        prom.LLM_COST.labels(app.name, "judge").inc(result.judge_cost_usd or 0.0)
        prom.LLM_TOKENS.labels(app.name, "input").inc(result.input_tokens)
        prom.LLM_TOKENS.labels(app.name, "output").inc(result.output_tokens)
        prom.RETRIES.labels(app.name).inc(result.retries)
        prom.CACHE_HITS.labels(app.name).inc(result.cache_hits)

    async def run_case(
        self, run_key: str, task_type: TaskType, app: Application, rubrics: list[Rubric], case: EvalCase
    ) -> CaseResult:
        tracing = otel.get_tracing()
        ctx = AppContext(
            provider=self.app_provider,
            model=self.options.model,
            temperature=self.options.generation_temperature,
            case_id=case.case_id,
        )
        status, error_type, error_message = CaseStatus.SUCCEEDED, None, None
        output = None
        metrics: dict[str, float | None] = {}
        judgments = []
        judge_errors: list[str] = []
        latency_ms: float | None = None
        with otel.span(
            "case",
            "case",
            **{
                otel.CASE_ID: case.case_id,
                otel.RUN_KEY: run_key,
                otel.RELEASE_ID: app.release_id,
                otel.APPLICATION: app.name,
                otel.PROMPT_VERSION: app.config.prompt_version,
                "evalbench.risk": case.tags.get("risk"),
            },
        ) as root:
            trace_id = otel.current_trace_id()
            started = time.perf_counter()
            try:
                with otel.span("application", "application", **{otel.RELEASE_ID: app.release_id}):
                    output = await app.run(case.input, ctx)
                latency_ms = (time.perf_counter() - started) * 1000
                metrics = deterministic.compute(task_type, case, output)
            except EvalBenchError as exc:
                status, error_type, error_message = CaseStatus.FAILED, exc.error_type, str(exc)[:500]
            except Exception as exc:  # an application bug must not kill the whole run
                log.exception("unexpected error in case %s", case.case_id)
                status, error_type, error_message = CaseStatus.FAILED, "internal_error", repr(exc)[:500]
            if status == CaseStatus.FAILED:
                metrics = {"task_success": 0.0}
                root.set_attribute(otel.ERROR_TYPE, error_type or "internal_error")
            if output is not None:
                for rubric in rubrics:
                    try:
                        judgments.append(await self.judges.evaluate(rubric, case, output))
                    except EvalBenchError as exc:
                        judge_errors.append(f"{rubric.rubric_id}: {exc.error_type}: {exc}"[:300])
            otel.set_attributes(root, **{otel.STATUS: status.value, otel.LATENCY_MS: latency_ms})
        spans = tracing.collector.pop(trace_id) if trace_id else []
        return self._result(
            run_key,
            case,
            status,
            error_type,
            error_message,
            output,
            metrics,
            judgments,
            judge_errors,
            spans,
            trace_id,
            latency_ms,
        )

    @staticmethod
    def _result(
        run_key: str,
        case: EvalCase,
        status: CaseStatus,
        error_type: str | None,
        error_message: str | None,
        output: Any,
        metrics: dict[str, float | None],
        judgments: list[Any],
        judge_errors: list[str],
        spans: list[otel.SpanRecord],
        trace_id: str | None,
        latency_ms: float | None,
    ) -> CaseResult:
        llm = [s for s in spans if s.kind == "llm"]
        app_llm = [s for s in llm if s.attributes.get(otel.COMPONENT) != "judge"]
        judge_llm = [s for s in llm if s.attributes.get(otel.COMPONENT) == "judge"]
        attempts = [int(s.attributes.get(otel.ATTEMPTS, 1) or 0) for s in app_llm]
        list_costs = [s.attributes.get(otel.LIST_COST_USD) for s in app_llm]
        cost_unknown = any(c is None and not s.cached for c, s in zip(list_costs, app_llm, strict=True))
        provider = next((s.provider for s in app_llm if s.provider), None)
        result = CaseResult(
            run_key=run_key,
            case_id=case.case_id,
            status=status,
            error_type=error_type,
            error_message=error_message,
            output=output,
            metrics=metrics,
            judgments=judgments,
            judge_errors=judge_errors,
            spans=spans,
            trace_id=trace_id,
            latency_ms=latency_ms,
            cost_usd=round(sum(s.cost_usd or 0.0 for s in app_llm), 8),
            list_cost_usd=round(sum(float(c) for c in list_costs if isinstance(c, int | float)), 8),
            judge_cost_usd=round(sum(s.cost_usd or 0.0 for s in judge_llm), 8),
            cost_unknown=cost_unknown,
            input_tokens=sum(s.input_tokens for s in app_llm),
            output_tokens=sum(s.output_tokens for s in app_llm),
            llm_calls=len(app_llm),
            cache_hits=sum(s.cached for s in app_llm),
            attempts=sum(attempts),
            retries=sum(max(0, a - 1) for a in attempts),
            provider=provider,
            tags=case.tags,
            weight=case.weight,
            critical=case.is_critical,
        )
        return result
