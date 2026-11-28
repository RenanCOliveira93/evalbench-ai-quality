from __future__ import annotations

from pathlib import Path

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from tests.conftest import make_settings

from evalbench.runners.models import RunSpec
from evalbench.services import build_services
from evalbench.tracing import otel
from evalbench.tracking.mlflow_tracker import flatten
from evalbench.workflows import compare, sync_datasets


class TestTracing:
    def test_span_records_error_type(self) -> None:
        tracing = otel.configure_tracing()
        from evalbench.errors import RateLimitError

        with pytest.raises(RateLimitError), otel.span("llm x", "llm", **{otel.MODEL: "m", "none": None}):
            trace_id = otel.current_trace_id()
            raise RateLimitError("429")
        assert trace_id is not None
        [rec] = tracing.collector.pop(trace_id)
        assert rec.status == "error" and rec.error_type == "rate_limited" and rec.model == "m"
        assert "none" not in rec.attributes

    async def test_exported_spans_carry_case_and_release(self, tmp_path: Path) -> None:
        exporter = InMemorySpanExporter()
        otel.configure_tracing(extra_exporter=exporter)
        svc = build_services(make_settings(tmp_path), configure_otel=False)
        sync_datasets(svc)
        await svc.runner.run(
            RunSpec(
                dataset_ref="support-intents@1.0.0",
                application="classifier",
                version="B",
                tags={"domain": "billing"},
            )
        )
        roots = [s for s in exporter.get_finished_spans() if s.name == "case"]
        assert roots and roots[0].attributes[otel.RELEASE_ID] == "classifier@B"  # type: ignore[index]
        assert roots[0].attributes[otel.CASE_ID].startswith("cls-")  # type: ignore[index,union-attr]
        llm = [s for s in exporter.get_finished_spans() if s.name.startswith("llm")]
        assert llm[0].attributes[otel.INPUT_TOKENS] > 0  # type: ignore[index,operator]

    def test_otlp_exporter_configurable_without_network(self) -> None:
        tracing = otel.configure_tracing(
            otlp_endpoint="http://127.0.0.1:9"
        )  # nothing listens; export is async
        assert tracing.tracer is not None
        otel.configure_tracing()


class TestMlflow:
    def test_flatten(self) -> None:
        assert flatten("", {"a": {"b": 1, "c": [1, 2]}}, {}) == {"a.b": "1", "a.c": "1,2"}

    async def test_logs_runs_comparison_and_baseline(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mlflow = pytest.importorskip("mlflow")
        # A throwaway local file store keeps this test offline; Compose uses a PostgreSQL backend.
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        uri = (tmp_path / "mlruns").as_uri()
        svc = build_services(make_settings(tmp_path, mlflow_tracking_uri=uri, mlflow_experiment="test"))
        sync_datasets(svc)
        report = await compare(
            svc, "classifier", candidate_version="B", pairwise=False, out_dir=tmp_path / "out"
        )
        assert report.mlflow_run_id
        mlflow.set_tracking_uri(uri)
        runs = mlflow.search_runs(experiment_names=["test"], output_format="list")
        assert len(runs) == 3  # baseline, candidate, comparison
        run_rows = [r for r in runs if "evalbench.run_key" in r.data.tags]
        assert {r.data.params["application_version"] for r in run_rows} == {"A", "B"}
        assert (
            "task_success" in run_rows[0].data.metrics and "task_success_ci_low" in run_rows[0].data.metrics
        )
        artifacts = {
            a.path
            for a in mlflow.tracking.MlflowClient().list_artifacts(run_rows[0].info.run_id, "evalbench")
        }
        assert {
            "evalbench/case_results.jsonl",
            "evalbench/run_summary.json",
            "evalbench/dataset_manifest.json",
        } <= artifacts
        baseline = svc.store.get_run(report.baseline_run_key)
        assert baseline is not None
        svc.tracker.mark_baseline(baseline)
        flagged = mlflow.search_runs(
            experiment_names=["test"],
            filter_string="tags.`evalbench.baseline` = 'true'",
            output_format="list",
        )
        assert [r.data.tags["evalbench.run_key"] for r in flagged] == [baseline.run_key]
