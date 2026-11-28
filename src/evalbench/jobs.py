"""Job handlers shared by the API (in-process queue) and ``evalbench worker`` (Redis queue)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evalbench.runners.models import RunSpec
from evalbench.services import Services
from evalbench.workflows import compare, sync_datasets


def reports_dir(services: Services) -> Path:
    return services.settings.work_dir / "reports"


async def handle(services: Services, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    sync_datasets(services)
    if kind == "run":
        record = await services.runner.run(RunSpec.model_validate(payload))
        return {"run_key": record.run_key, "status": record.status.value, "reused": record.reused}
    if kind == "compare":
        report = await compare(
            services,
            payload["application"],
            baseline_version=payload.get("baseline_version"),
            candidate_version=payload["candidate_version"],
            dataset_ref=payload.get("dataset_ref"),
            threshold_overrides=payload.get("threshold_overrides"),
            waivers=payload.get("waivers"),
            run_salt=payload.get("run_salt"),
            out_dir=reports_dir(services) / payload["job_id"],
        )
        return {
            "report_id": report.report_id,
            "decision": report.gate.decision if report.gate else None,
            "headline": report.headline,
        }
    raise ValueError(f"unknown job kind {kind!r}")
