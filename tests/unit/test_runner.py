from __future__ import annotations

from pathlib import Path

import pytest
from tests.conftest import make_settings
from tests.helpers import CountingProvider, ScriptedProvider

from evalbench.errors import DatasetValidationError
from evalbench.runners.models import CaseStatus, RunSpec, RunStatus
from evalbench.services import build_services
from evalbench.tracing import otel
from evalbench.workflows import sync_datasets

RAG = RunSpec(dataset_ref="nexus-faq@1.0.0", application="rag_faq", version="A")


def svc_with(
    tmp_path: Path, provider: object | None = None, judge: object | None = None, **overrides: object
):  # type: ignore[no-untyped-def]
    s = build_services(make_settings(tmp_path, **overrides), app_inner=provider, judge_inner=judge)  # type: ignore[arg-type]
    sync_datasets(s)
    return s


class TestIdempotency:
    async def test_second_submission_reuses_completed_run(self, tmp_path: Path) -> None:
        provider = CountingProvider(delay=0)
        svc = svc_with(tmp_path, provider)
        first = await svc.runner.run(RAG)
        calls = provider.calls
        second = await svc.runner.run(RAG)
        assert first.run_key == second.run_key and second.reused and provider.calls == calls

    async def test_key_changes_with_config_not_with_operational_knobs(self, tmp_path: Path) -> None:
        svc = svc_with(tmp_path)
        key_a = svc.runner.plan(RAG)[3].run_key
        key_b = svc.runner.plan(RAG.model_copy(update={"version": "B"}))[3].run_key
        key_k = svc.runner.plan(RAG.model_copy(update={"overrides": {"top_k": 7}}))[3].run_key
        key_salt = svc.runner.plan(RAG.model_copy(update={"run_salt": "trial-2"}))[3].run_key
        assert len({key_a, key_b, key_k, key_salt}) == 4
        other = svc_with(tmp_path / "x", concurrency_limit=2, timeout_seconds=5, max_retries=0)
        assert other.runner.plan(RAG)[3].run_key == key_a

    async def test_top_k_default_comes_from_settings(self, tmp_path: Path) -> None:
        svc = svc_with(tmp_path, top_k=9)
        app = svc.catalog.build("rag_faq", "A", **svc.runner.options.defaults)  # version A pins top_k=5
        assert app.config.top_k == 5  # type: ignore[attr-defined]
        svc.catalog.applications["rag_faq"].versions["A"].pop("top_k")
        assert svc.catalog.build("rag_faq", "A", **svc.runner.options.defaults).config.top_k == 9  # type: ignore[attr-defined]

    async def test_resume_skips_stored_cases(self, tmp_path: Path) -> None:
        svc = svc_with(tmp_path)
        record = await svc.runner.run(RAG)
        svc.store.set_status(record.run_key, RunStatus.RUNNING)  # simulate a crash after storing results
        provider = CountingProvider(delay=0)
        svc2 = svc_with(tmp_path, provider)
        resumed = await svc2.runner.run(RAG)
        assert resumed.status == RunStatus.COMPLETED and provider.calls == 0

    async def test_draft_dataset_refused(self, tmp_path: Path) -> None:
        svc = svc_with(tmp_path)
        with pytest.raises(DatasetValidationError):
            svc.runner.plan(RunSpec(dataset_ref="missing@1.0.0", application="rag_faq", version="A"))


class TestExecution:
    async def test_concurrency_limit_respected(self, tmp_path: Path) -> None:
        provider = CountingProvider(delay=0.01)
        svc = svc_with(tmp_path, provider, concurrency_limit=3)
        await svc.runner.run(
            RunSpec(dataset_ref="support-intents@1.0.0", application="classifier", version="A")
        )
        assert 1 < provider.max_in_flight <= 3

    async def test_budget_stops_scheduling(self, tmp_path: Path) -> None:
        svc = svc_with(tmp_path, concurrency_limit=1, max_budget_usd=0.00002)
        record = await svc.runner.run(
            RunSpec(dataset_ref="support-intents@1.0.0", application="classifier", version="A")
        )
        assert record.status == RunStatus.PARTIAL
        assert record.summary and record.summary.n_skipped > 0
        skipped = [r for r in svc.store.case_results(record.run_key) if r.status == CaseStatus.SKIPPED]
        assert skipped and skipped[0].error_type == "budget_exceeded"

    async def test_permanent_failure_isolated_and_counted_as_task_failure(self, tmp_path: Path) -> None:
        from evalbench.errors import AuthenticationError

        svc = svc_with(tmp_path, ScriptedProvider([AuthenticationError("bad key")]))
        record = await svc.runner.run(
            RunSpec(dataset_ref="support-intents@1.0.0", application="classifier", version="A")
        )
        assert record.summary and record.summary.n_failed == 30
        assert record.summary.errors_by_type == {"authentication_error": 30}
        assert record.summary.quality["task_success"].mean == 0.0

    async def test_judge_failure_does_not_fail_case(self, tmp_path: Path) -> None:
        svc = svc_with(tmp_path, judge=ScriptedProvider(["not json at all"]))
        record = await svc.runner.run(
            RunSpec(
                dataset_ref="nexus-faq@1.0.0", application="rag_faq", version="A", tags={"domain": "shipping"}
            )
        )
        results = svc.store.case_results(record.run_key)
        assert all(r.status == CaseStatus.SUCCEEDED for r in results)
        assert all(r.judge_errors and "output_parse_error" in r.judge_errors[0] for r in results)

    async def test_spans_cost_tokens_latency_recorded(self, tmp_path: Path) -> None:
        svc = svc_with(tmp_path)
        record = await svc.runner.run(
            RunSpec(
                dataset_ref="nexus-faq@1.0.0", application="rag_faq", version="B", tags={"domain": "billing"}
            )
        )
        r = svc.store.case_results(record.run_key)[0]
        kinds = {s.kind for s in r.spans}
        assert {"case", "application", "retriever", "reranker", "llm", "parser", "judge"} <= kinds
        llm = [s for s in r.spans if s.kind == "llm" and s.attributes.get(otel.COMPONENT) == "application"]
        assert llm[0].input_tokens > 0 and llm[0].cost_usd and llm[0].cost_usd > 0
        assert r.trace_id and all(s.trace_id == r.trace_id for s in r.spans)
        assert r.cost_usd == pytest.approx(sum(s.cost_usd or 0 for s in llm))
        assert r.judge_cost_usd and r.judge_cost_usd > 0
        assert r.latency_ms and r.latency_ms > 0

    async def test_cache_hits_are_separated_from_real_measurements(self, tmp_path: Path) -> None:
        svc = svc_with(tmp_path)
        spec = RunSpec(dataset_ref="support-intents@1.0.0", application="classifier", version="A")
        await svc.runner.run(spec)
        forced = await svc.runner.run(spec, force=True)  # same requests -> served from the response cache
        results = svc.store.case_results(forced.run_key)
        assert all(r.fully_cached and r.cost_usd == 0 and (r.list_cost_usd or 0) > 0 for r in results)
        ops = forced.summary.operational if forced.summary else {}
        assert ops["cache_hit_rate"] == 1.0
        assert ops["latency_p95_ms"] is None and ops["latency_samples"] == 0  # no fake 0 ms latency
        assert ops["cost_list_total_usd"] and ops["cost_total_usd"] == 0

    async def test_salted_trial_bypasses_cache_reads(self, tmp_path: Path) -> None:
        svc = svc_with(tmp_path)
        spec = RunSpec(dataset_ref="support-intents@1.0.0", application="classifier", version="A")
        await svc.runner.run(spec)
        trial = await svc.runner.run(spec.model_copy(update={"run_salt": "trial-2"}))
        ops = trial.summary.operational if trial.summary else {}
        assert ops["cache_hit_rate"] == 0.0 and ops["latency_samples"] > 0

    async def test_retries_are_recorded(self, tmp_path: Path) -> None:
        svc = svc_with(
            tmp_path, mock_transient_failure_rate=1.0, retry_base_delay_seconds=0, retry_max_delay_seconds=0
        )
        record = await svc.runner.run(
            RunSpec(dataset_ref="support-intents@1.0.0", application="classifier", version="A")
        )
        assert record.summary and record.summary.operational["retry_rate"] == 1.0
        assert record.summary.n_failed == 0

    async def test_classifier_summary_has_confusion_matrix(self, tmp_path: Path) -> None:
        svc = svc_with(tmp_path)
        record = await svc.runner.run(
            RunSpec(dataset_ref="support-intents@1.0.0", application="classifier", version="B")
        )
        assert record.summary and record.summary.confusion_matrix and "macro_f1" in record.summary.quality
