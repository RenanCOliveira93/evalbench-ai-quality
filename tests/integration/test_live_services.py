"""Integration tests against the Docker Compose stack.

    make up            # or: docker compose -f infra/docker-compose.yml up -d
    make test-integration

Each test is skipped when its service URL is not configured, so `pytest` stays green offline.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from tests.conftest import make_settings

from evalbench.runners.models import RunSpec
from evalbench.services import build_services
from evalbench.workflows import compare, sync_datasets

pytestmark = pytest.mark.integration

PG = os.environ.get("EVALBENCH_IT_DATABASE_URL")
REDIS = os.environ.get("EVALBENCH_IT_REDIS_URL")
MLFLOW = os.environ.get("EVALBENCH_IT_MLFLOW_URI")


@pytest.mark.skipif(not PG, reason="EVALBENCH_IT_DATABASE_URL not set")
async def test_postgres_store_and_idempotency(tmp_path: Path) -> None:
    svc = build_services(make_settings(tmp_path, database_url=PG))
    sync_datasets(svc)
    spec = RunSpec(
        dataset_ref="support-intents@1.0.0", application="classifier", version="B", run_salt=str(tmp_path)
    )
    first = await svc.runner.run(spec)
    second = await svc.runner.run(spec)
    assert second.reused and first.run_key == second.run_key
    assert len(svc.store.case_results(first.run_key)) == 30


@pytest.mark.skipif(not REDIS, reason="EVALBENCH_IT_REDIS_URL not set")
async def test_redis_cache_and_queue(tmp_path: Path) -> None:
    from evalbench.jobs import handle
    from evalbench.runners.queue import RedisQueue

    svc = build_services(make_settings(tmp_path, redis_url=REDIS))
    sync_datasets(svc)
    queue = RedisQueue(str(REDIS))
    job_id = f"it-{tmp_path.name}"
    payload = {
        "dataset_ref": "support-intents@1.0.0",
        "application": "classifier",
        "version": "A",
        "run_salt": job_id,
    }
    await queue.submit(job_id, "run", payload)
    await queue.submit(job_id, "run", payload)  # idempotent

    async def handler(kind: str, p: dict[str, object]) -> dict[str, object]:
        return await handle(svc, kind, p)

    assert await queue.work(handler, stop_after=1) == 1
    status = await queue.status(job_id)
    assert status and status["state"] == "done"


@pytest.mark.skipif(not MLFLOW, reason="EVALBENCH_IT_MLFLOW_URI not set")
async def test_mlflow_server_logging(tmp_path: Path) -> None:
    svc = build_services(
        make_settings(tmp_path, mlflow_tracking_uri=MLFLOW, mlflow_experiment="evalbench-it")
    )
    sync_datasets(svc)
    report = await compare(svc, "classifier", candidate_version="B", pairwise=False, out_dir=tmp_path)
    assert report.mlflow_run_id
