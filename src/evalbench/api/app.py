"""HTTP API.

Runs and comparisons are *asynchronous*: ``POST`` returns ``202`` with a job id derived from
the idempotency key, the work happens on the job queue, and clients poll ``GET``. Submitting
the same request twice returns the same job.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import HTMLResponse, JSONResponse
from jinja2 import Environment, PackageLoader, select_autoescape
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from evalbench import __version__
from evalbench.config import Settings, get_settings
from evalbench.datasets.schema import DatasetVersion, ReviewStatus
from evalbench.db import make_engine
from evalbench.errors import DatasetValidationError, EvalBenchError, ImmutableDatasetError
from evalbench.hashing import short_hash
from evalbench.jobs import handle, reports_dir
from evalbench.judges.calibration import calibrate_batch
from evalbench.judges.human_review import HumanReviewService, ReviewLabel
from evalbench.runners.models import RunSpec
from evalbench.runners.queue import InProcessQueue, JobQueue, RedisQueue
from evalbench.services import Services, build_services
from evalbench.tracing.prometheus import REGISTRY
from evalbench.workflows import sync_datasets

_review_template = Environment(
    loader=PackageLoader("evalbench.api", "templates"), autoescape=select_autoescape(["html", "j2"])
).get_template("review.html.j2")


class CompareRequest(BaseModel):
    application: str
    candidate_version: str
    baseline_version: str | None = None
    dataset_ref: str | None = None
    threshold_overrides: dict[str, float] = Field(default_factory=dict)
    waivers: dict[str, str] = Field(default_factory=dict)
    run_salt: str | None = Field(None, description="Force fresh runs instead of reusing stored ones.")


class ApproveRequest(BaseModel):
    approved_by: str


class ReviewBatchRequest(BaseModel):
    application: str
    baseline_version: str | None = None
    candidate_version: str | None = None
    dataset_ref: str | None = None
    size: int = Field(20, ge=1, le=500)


class AdjudicateRequest(BaseModel):
    adjudicator: str
    value: str
    rationale: str


def create_app(services: Services | None = None, settings: Settings | None = None) -> FastAPI:
    state: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        svc = services or build_services(settings or get_settings())
        sync_datasets(svc)

        async def handler(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
            return await handle(svc, kind, payload)

        queue: JobQueue = (
            RedisQueue(svc.settings.redis_url) if svc.settings.redis_url else InProcessQueue(handler)
        )
        state.update(
            services=svc, queue=queue, reviews=HumanReviewService(make_engine(svc.settings.database_url))
        )
        yield

    app = FastAPI(title="EvalBench", version=__version__, lifespan=lifespan)

    def svc() -> Services:
        s: Services = state["services"]
        return s

    @app.exception_handler(EvalBenchError)
    async def _domain_error(_: Any, exc: EvalBenchError) -> JSONResponse:
        code = 409 if isinstance(exc, ImmutableDatasetError) else 422
        return JSONResponse({"error": exc.error_type, "detail": str(exc)}, status_code=code)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        s = svc().settings
        return {
            "status": "ok",
            "version": __version__,
            "provider": s.provider,
            "judge_provider": s.judge_provider,
        }

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)

    # -- datasets -------------------------------------------------------------------------------
    @app.get("/datasets")
    async def list_datasets() -> list[dict[str, Any]]:
        return [
            {
                "ref": d.ref,
                "status": d.status,
                "task_type": d.task_type,
                "cases": len(d.cases),
                "content_hash": d.content_hash,
            }
            for d in svc().datasets.list()
        ]

    @app.get("/datasets/{name}/{version}")
    async def get_dataset(name: str, version: str) -> DatasetVersion:
        return svc().datasets.get(name, version)

    @app.post("/datasets", status_code=201)
    async def create_draft(dataset: DatasetVersion) -> dict[str, Any]:
        if dataset.status != ReviewStatus.DRAFT:
            raise DatasetValidationError("new datasets are created as drafts")
        saved = svc().datasets.save_draft(dataset, anonymize=True)
        return {"ref": saved.ref, "status": saved.status, "anonymized": True}

    @app.post("/datasets/{name}/{version}/approve")
    async def approve(name: str, version: str, body: ApproveRequest) -> dict[str, Any]:
        d = svc().datasets.approve(name, version, approved_by=body.approved_by)
        return {"ref": d.ref, "status": d.status, "content_hash": d.content_hash}

    # -- runs -----------------------------------------------------------------------------------
    @app.post("/runs", status_code=202)
    async def submit_run(spec: RunSpec) -> dict[str, Any]:
        _, _, _, identity = svc().runner.plan(spec)
        existing = svc().store.get_run(identity.run_key)
        if existing and existing.status.value == "completed":
            return {"run_key": identity.run_key, "state": "done", "reused": True}
        await state["queue"].submit(identity.run_key, "run", spec.model_dump(mode="json"))
        return {"run_key": identity.run_key, "state": "queued"}

    @app.get("/runs")
    async def list_runs(application: str | None = None) -> list[dict[str, Any]]:
        return [r.model_dump(mode="json", exclude={"config"}) for r in svc().store.list_runs(application)]

    @app.get("/runs/{run_key}")
    async def get_run(run_key: str) -> dict[str, Any]:
        record = svc().store.get_run(run_key)
        if record is None:
            job = await state["queue"].status(run_key)
            if job:
                return {"run_key": run_key, "state": job["state"], "job": job}
            raise HTTPException(404, "run not found")
        return record.model_dump(mode="json")

    @app.get("/runs/{run_key}/cases")
    async def run_cases(run_key: str, include_spans: bool = False) -> list[dict[str, Any]]:
        exclude = None if include_spans else {"spans"}
        return [r.model_dump(mode="json", exclude=exclude) for r in svc().store.case_results(run_key)]

    # -- comparisons ----------------------------------------------------------------------------
    @app.post("/comparisons", status_code=202)
    async def submit_comparison(body: CompareRequest) -> dict[str, Any]:
        job_id = short_hash(body.model_dump(mode="json"))
        await state["queue"].submit(job_id, "compare", {**body.model_dump(mode="json"), "job_id": job_id})
        return {"job_id": job_id, "state": "queued"}

    @app.get("/comparisons/{job_id}")
    async def get_comparison(job_id: str) -> Any:
        folder = reports_dir(svc()) / job_id
        files = sorted(folder.glob("*.json")) if folder.exists() else []
        if files:
            return Response(files[0].read_text(encoding="utf-8"), media_type="application/json")
        job = await state["queue"].status(job_id)
        if job is None:
            raise HTTPException(404, "comparison not found")
        return {"job_id": job_id, **job}

    @app.get("/comparisons/{job_id}/report.html", response_class=HTMLResponse)
    async def comparison_html(job_id: str) -> str:
        folder = reports_dir(svc()) / job_id
        files = sorted(folder.glob("*.html")) if folder.exists() else []
        if not files:
            raise HTTPException(404, "report not ready")
        return files[0].read_text(encoding="utf-8")

    # -- blind human review ---------------------------------------------------------------------
    @app.post("/reviews/batches", status_code=201)
    async def create_batch(body: ReviewBatchRequest) -> dict[str, Any]:
        s = svc()
        entry = s.catalog.entry(body.application)
        dataset = s.datasets.get_ref(body.dataset_ref or entry.dataset)
        base = await s.runner.run(
            RunSpec(
                dataset_ref=dataset.ref,
                application=body.application,
                version=body.baseline_version or entry.baseline,
            )
        )
        cand_results = None
        labels = {"baseline_version": base.application_version}
        if body.candidate_version:
            cand = await s.runner.run(
                RunSpec(dataset_ref=dataset.ref, application=body.application, version=body.candidate_version)
            )
            cand_results = s.store.case_results(cand.run_key)
            labels["candidate_version"] = cand.application_version
        batch_id = state["reviews"].create_batch(
            cases={c.case_id: c for c in dataset.cases},
            baseline=s.store.case_results(base.run_key),
            candidate=cand_results,
            size=body.size,
            seed=s.settings.random_seed,
            labels=labels,
        )
        return {"batch_id": batch_id}

    @app.get("/reviews/batches/{batch_id}/next")
    async def next_item(batch_id: str, reviewer: str = Query(min_length=1)) -> dict[str, Any]:
        item = state["reviews"].next_for(batch_id, reviewer)
        if item is None:
            return {"done": True}
        return {"done": False, "review_id": item.review_id, "item": item.blind_item}

    @app.post("/reviews/{review_id}/labels")
    async def label(review_id: str, body: ReviewLabel) -> dict[str, Any]:
        try:
            item = state["reviews"].submit_label(review_id, body)
        except KeyError as exc:
            raise HTTPException(404, "review item not found") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"review_id": review_id, "status": item.status}

    @app.post("/reviews/{review_id}/adjudicate")
    async def adjudicate(review_id: str, body: AdjudicateRequest) -> dict[str, Any]:
        try:
            item = state["reviews"].adjudicate(review_id, body.adjudicator, body.value, body.rationale)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"review_id": review_id, "status": item.status}

    @app.get("/reviews/batches/{batch_id}/reveal")
    async def reveal(batch_id: str) -> list[dict[str, Any]]:
        try:
            return [r.model_dump(mode="json") for r in state["reviews"].reveal(batch_id)]
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/reviews/batches/{batch_id}/calibration")
    async def calibration(batch_id: str, rubric: str = "groundedness@1.0.0") -> dict[str, Any]:
        """Judge-human agreement on a completed pointwise batch, and whether it may gate."""
        rubric_id, _, version = rubric.partition("@")
        loaded = svc().rubrics.load(rubric_id, version or "1.0.0")
        try:
            reviews = state["reviews"].reveal(batch_id)
            report = calibrate_batch(loaded.rubric_id, loaded.pass_threshold, reviews)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return report.model_dump(mode="json")

    @app.get("/review", response_class=HTMLResponse)
    async def review_ui(batch: str, reviewer: str) -> str:
        item = state["reviews"].next_for(batch, reviewer)
        if item is None:
            return "<p>Nothing left to review in this batch. Thank you!</p>"
        page: str = _review_template.render(
            item=item.blind_item, reviewer=reviewer, url=f"/reviews/{item.review_id}/labels"
        )
        return page

    return app
