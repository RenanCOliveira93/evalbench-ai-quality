"""MLflow integration.

One MLflow run per EvalBench run (and one per A/B comparison):

* **params** -- flattened config fingerprint: dataset ref, application version, ``top_k``,
  retrieval mode, prompt version, model, judge model, rubric versions, ``config_hash``;
* **metrics** -- every quality metric (with ``_ci_low``/``_ci_high``) and operational metric;
* **tags** -- ``evalbench.run_key``, dataset hash, release id, git commit, baseline flag;
* **artifacts** -- per-case results (JSONL), run summary (JSON), dataset manifest and, for
  comparisons, the HTML/JSON report.

MLflow answers "which configuration produced which numbers, and where are the files?".
Per-step latency of a single case lives in traces (OpenTelemetry), not here.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from evalbench.datasets.schema import DatasetVersion
from evalbench.runners.models import CaseResult, RunRecord

if TYPE_CHECKING:
    from evalbench.reports.comparison import ComparisonReport

BASELINE_TAG = "evalbench.baseline"
_PARAM_LIMIT = 500


def flatten(prefix: str, value: Any, out: dict[str, str]) -> dict[str, str]:
    if isinstance(value, dict):
        for k, v in value.items():
            flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(value, list | tuple):
        out[prefix] = ",".join(map(str, value))[:_PARAM_LIMIT]
    else:
        out[prefix] = str(value)[:_PARAM_LIMIT]
    return out


def _metric_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "_-./ " else "_" for c in name)


class MlflowTracker:
    def __init__(self, tracking_uri: str, experiment: str) -> None:
        import mlflow  # noqa: PLC0415 - optional dependency

        self._mlflow = mlflow
        self._experiment = experiment
        self._experiment_ready = False
        mlflow.set_tracking_uri(tracking_uri)

    def _ready(self) -> Any:
        """Resolve the experiment lazily, on first use.

        Constructing the tracker must not require a reachable server: the API and worker can
        start while MLflow is still booting. A real outage then fails the logging call loudly
        instead of preventing the service from starting.
        """
        if not self._experiment_ready:
            self._mlflow.set_experiment(self._experiment)
            self._experiment_ready = True
        return self._mlflow

    def _git_sha(self) -> str:
        return os.environ.get("GIT_COMMIT") or os.environ.get("EVALBENCH_GIT_SHA") or "unknown"

    def log_run(
        self, record: RunRecord, results: Sequence[CaseResult], dataset: DatasetVersion
    ) -> str | None:
        mlflow = self._ready()
        name = f"{record.application}@{record.application_version} on {record.dataset_ref}"
        with mlflow.start_run(run_name=name) as run:
            params = flatten("", record.config, {})
            params.update(
                {
                    "dataset_ref": record.dataset_ref,
                    "application": record.application,
                    "application_version": record.application_version,
                    "config_hash": record.config_hash,
                }
            )
            mlflow.log_params(params)
            mlflow.set_tags(
                {
                    "evalbench.run_key": record.run_key,
                    "evalbench.dataset_hash": record.dataset_hash,
                    "evalbench.release_id": f"{record.application}@{record.application_version}",
                    "evalbench.status": record.status.value,
                    "git_commit": self._git_sha(),
                }
            )
            metrics: dict[str, float] = {}
            if record.summary:
                for metric, s in record.summary.quality.items():
                    if s.mean is not None:
                        metrics[_metric_name(metric)] = s.mean
                    if s.low is not None and s.high is not None:
                        metrics[_metric_name(f"{metric}_ci_low")] = s.low
                        metrics[_metric_name(f"{metric}_ci_high")] = s.high
                for metric, v in record.summary.operational.items():
                    if v is not None:
                        metrics[_metric_name(metric)] = float(v)
                metrics["n_failed"] = float(record.summary.n_failed)
            mlflow.log_metrics(metrics)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "case_results.jsonl").write_text(
                    "\n".join(r.model_dump_json(exclude={"spans"}) for r in results), encoding="utf-8"
                )
                (root / "run_summary.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")
                manifest = {
                    "ref": dataset.ref,
                    "content_hash": dataset.content_hash,
                    "approved_by": dataset.approved_by,
                    "n_cases": len(dataset.cases),
                    "case_ids": [c.case_id for c in dataset.cases],
                }
                (root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                mlflow.log_artifacts(tmp, artifact_path="evalbench")
            run_id: str = run.info.run_id
            return run_id

    def log_comparison(self, report: ComparisonReport, artifacts: Sequence[Path]) -> str | None:
        mlflow = self._ready()
        with mlflow.start_run(
            run_name=f"compare {report.application}: {report.baseline_version} vs {report.candidate_version}"
        ) as run:
            mlflow.set_tags(
                {
                    "evalbench.kind": "comparison",
                    "evalbench.gate": report.gate.decision if report.gate else "none",
                    "evalbench.baseline_run_key": report.baseline_run_key,
                    "evalbench.candidate_run_key": report.candidate_run_key,
                    "git_commit": self._git_sha(),
                }
            )
            mlflow.log_params(
                {
                    "application": report.application,
                    "baseline_version": report.baseline_version,
                    "candidate_version": report.candidate_version,
                    "dataset_ref": report.dataset_ref,
                }
            )
            metrics: dict[str, float] = {}
            for row in report.metrics:
                if row.delta.estimate is not None:
                    metrics[_metric_name(f"delta_{row.metric}")] = row.delta.estimate
            if report.gate:
                metrics["gate_passed"] = 1.0 if report.gate.passed else 0.0
            mlflow.log_metrics(metrics)
            for path in artifacts:
                mlflow.log_artifact(str(path), artifact_path="report")
            run_id: str = run.info.run_id
            return run_id

    def mark_baseline(self, record: RunRecord) -> None:
        mlflow = self._ready()
        client = mlflow.tracking.MlflowClient()
        runs = mlflow.search_runs(
            filter_string=f"tags.`evalbench.run_key` = '{record.run_key}'", output_format="list"
        )
        previous = mlflow.search_runs(
            filter_string=f"tags.`{BASELINE_TAG}` = 'true' and params.application = '{record.application}'",
            output_format="list",
        )
        for r in previous:
            client.set_tag(r.info.run_id, BASELINE_TAG, "false")
        for r in runs:
            client.set_tag(r.info.run_id, BASELINE_TAG, "true")
