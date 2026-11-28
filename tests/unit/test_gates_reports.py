from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from evalbench.gates.alerts import AlertManager, LogAlertSink, RegressionAlert, WebhookAlertSink
from evalbench.gates.engine import GateConfig, GateInputs, GateRule, evaluate_gates
from evalbench.metrics.segmentation import SegmentComparison
from evalbench.metrics.stats import Interval, PairedResult
from evalbench.reports.comparison import build_report
from evalbench.reports.render import fmt, forest, render_html, write_report
from evalbench.services import Services
from evalbench.workflows import compare


def iv(est: float, low: float, high: float) -> Interval:
    return Interval(estimate=est, low=low, high=high, n=30)


def rule(**kw: object) -> GateRule:
    base: dict[str, object] = {"id": "r", "metric": "task_success", "type": "max_drop", "threshold": 0.02}
    base.update(kw)
    return GateRule(**base)  # type: ignore[arg-type]


def inputs(**kw: object) -> GateInputs:
    base: dict[str, object] = {"task_type": "rag", "baseline": {}, "candidate": {}}
    base.update(kw)
    return GateInputs(**base)  # type: ignore[arg-type]


def decide(r: GateRule, i: GateInputs, **kw: object) -> str:
    return evaluate_gates(GateConfig(rules=[r]), i, **kw).decision  # type: ignore[arg-type]


class TestGateRules:
    def test_max_drop_point(self) -> None:
        assert decide(rule(), inputs(deltas={"task_success": iv(-0.01, -0.1, 0.05)})) == "pass"
        assert decide(rule(), inputs(deltas={"task_success": iv(-0.05, -0.1, 0.0)})) == "block"

    def test_decision_modes(self) -> None:
        delta = {"task_success": iv(-0.01, -0.08, 0.06)}
        assert decide(rule(decision="point"), inputs(deltas=delta)) == "pass"
        assert decide(rule(decision="strict"), inputs(deltas=delta)) == "block"
        big = {"task_success": iv(-0.05, -0.12, 0.01)}
        assert decide(rule(decision="lenient"), inputs(deltas=big)) == "pass"

    def test_lower_is_better_metric(self) -> None:
        r = rule(metric="latency_p95_ms", threshold=100)
        assert decide(r, inputs(deltas={"latency_p95_ms": iv(150, 100, 200)})) == "block"
        assert decide(r, inputs(deltas={"latency_p95_ms": iv(-150, -200, -100)})) == "pass"

    def test_min_and_max_value(self) -> None:
        assert (
            decide(
                rule(metric="groundedness", type="min_value", threshold=0.9),
                inputs(candidate={"groundedness": 0.85}),
            )
            == "block"
        )
        assert (
            decide(
                rule(metric="latency_p95_ms", type="max_value", threshold=4000),
                inputs(candidate={"latency_p95_ms": 1200.0}),
            )
            == "pass"
        )

    def test_relative_increase(self) -> None:
        r = rule(metric="cost_per_success_usd", type="max_relative_increase", threshold=0.15)
        assert (
            decide(r, inputs(baseline={"cost_per_success_usd": 1.0}, candidate={"cost_per_success_usd": 1.1}))
            == "pass"
        )
        assert (
            decide(r, inputs(baseline={"cost_per_success_usd": 1.0}, candidate={"cost_per_success_usd": 1.3}))
            == "block"
        )

    def test_missing_evidence_blocks(self) -> None:
        assert (
            decide(
                rule(metric="latency_p95_ms", type="max_value", threshold=1),
                inputs(candidate={"latency_p95_ms": None}),
            )
            == "block"
        )
        assert decide(rule(), inputs()) == "block"
        r = rule(metric="cost_per_success_usd", type="max_relative_increase", threshold=0.15)
        unpriced = inputs(
            baseline={"cost_per_success_usd": 1.0},
            candidate={"cost_per_success_usd": 1.0},
            cost_unknown_cases=2,
        )
        assert decide(r, unpriced) == "block"

    def test_not_applicable_and_warn(self) -> None:
        assert decide(rule(applies_to=["agent"]), inputs()) == "pass"
        assert decide(rule(severity="warn"), inputs(deltas={"task_success": iv(-0.5, -0.6, -0.4)})) == "warn"

    def test_waivers(self) -> None:
        r = rule(metric="cost_per_success_usd", type="max_relative_increase", threshold=0.15, waivable=True)
        i = inputs(baseline={"cost_per_success_usd": 1.0}, candidate={"cost_per_success_usd": 2.0})
        result = evaluate_gates(GateConfig(rules=[r]), i, waivers={"r": "approved by finance, ticket 123"})
        assert result.decision == "pass" and result.results[0].status == "waived"
        not_waivable = evaluate_gates(
            GateConfig(rules=[rule()]),
            inputs(deltas={"task_success": iv(-0.5, -0.6, -0.4)}),
            waivers={"r": "pls"},
        )
        assert not_waivable.decision == "block" and "rejected" in not_waivable.results[0].message

    def test_segments(self) -> None:
        def seg(value: str, n: int, est: float) -> SegmentComparison:
            res = PairedResult(
                metric="task_success",
                baseline=0.5,
                candidate=0.5 + est,
                delta=iv(est, est - 0.1, est + 0.1),
                relative_change=None,
                wins=0,
                losses=0,
                ties=0,
                p_value=None,
                test="t",
            )
            return SegmentComparison(key="language", value=value, n=n, small_sample=n < 5, result=res)

        r = rule(per_segment=["language"], threshold=0.1, severity="block")
        result = evaluate_gates(
            GateConfig(rules=[r]), inputs(segments=[seg("en", 20, 0.0), seg("pt", 3, -0.9)])
        )
        assert result.decision == "pass" and any(
            x.status == "not_applicable" and x.segment == "language=pt" for x in result.results
        )
        assert decide(r, inputs(segments=[seg("en", 20, -0.3)])) == "block"

    def test_config_loading_defaults_and_overrides(self) -> None:
        cfg = GateConfig.load(
            Path("config/gates.yaml"), default_threshold=0.05, overrides={"latency_p95_budget": 999}
        )
        by_id = {r.id: r for r in cfg.rules}
        assert by_id["task_success_no_regression"].threshold == 0.05
        assert by_id["latency_p95_budget"].threshold == 999
        with pytest.raises(ValueError):
            GateConfig.load(Path("config/gates.yaml"), default_threshold=0.02, overrides={"nope": 1})

    def test_zero_tolerance_rules_reject_overrides(self) -> None:
        with pytest.raises(ValueError, match="not overridable"):
            GateConfig.load(
                Path("config/gates.yaml"),
                default_threshold=0.02,
                overrides={"zero_critical_policy_violations": 3},
            )


class TestAlerts:
    async def test_webhook_payload_and_prometheus(self) -> None:
        seen: list[dict[str, object]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(__import__("json").loads(request.content))
            return httpx.Response(200)

        sink = WebhookAlertSink(
            "http://hook", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        alert = RegressionAlert(
            application="rag_faq",
            baseline_version="A",
            candidate_version="C",
            decision="block",
            reasons=["task_success dropped"],
            report_id="r1",
            regressed_metrics=["task_success"],
        )
        await AlertManager([LogAlertSink(), sink]).notify(
            alert, blocking_rules=["task_success_no_regression"]
        )
        assert "BLOCK" in str(seen[0]["text"]) and seen[0]["evalbench"]["candidate_version"] == "C"  # type: ignore[index]

    async def test_quiet_on_clean_pass_and_resilient_to_webhook_failure(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(500)

        sink = WebhookAlertSink(
            "http://hook", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        ok = RegressionAlert(
            application="a",
            baseline_version="A",
            candidate_version="B",
            decision="pass",
            reasons=[],
            report_id="r",
            regressed_metrics=[],
        )
        await AlertManager([sink]).notify(ok, blocking_rules=[])
        assert calls["n"] == 0
        await AlertManager([sink]).notify(
            ok.model_copy(update={"decision": "block"}), blocking_rules=[]
        )  # 500 is logged, not raised
        assert calls["n"] == 1


class TestRender:
    def test_fmt_and_forest(self) -> None:
        assert (
            fmt(None) == "–"
            and fmt(0.1234) == "0.123"
            and fmt(0.05, signed=True) == "+0.050"
            and fmt(1234.0) == "1,234"
        )
        assert (
            "<svg" in forest(iv(0.1, -0.05, 0.2))
            and forest(Interval(estimate=None, low=None, high=None, n=0)) == ""
        )


class TestWorkflow:
    async def test_compare_pass_and_report(self, services: Services, tmp_path: Path) -> None:
        report = await compare(services, "tool_agent", candidate_version="B", out_dir=tmp_path)
        assert report.gate and report.gate.decision == "pass"
        ts = next(m for m in report.metrics if m.metric == "task_success")
        assert ts.direction == "improved" and ts.significant
        html = (tmp_path / "tool_agent_A_vs_B.html").read_text()
        assert "PASS" in html and "Forest plot" in html and "MOCK" in html
        assert (tmp_path / "tool_agent_A_vs_B.json").exists()

    async def test_run_salt_forces_fresh_runs(self, services: Services) -> None:
        first = await compare(services, "classifier", candidate_version="B", pairwise=False, gate=False)
        again = await compare(services, "classifier", candidate_version="B", pairwise=False, gate=False)
        salted = await compare(
            services, "classifier", candidate_version="B", pairwise=False, gate=False, run_salt="trial-2"
        )
        assert again.candidate_run_key == first.candidate_run_key
        assert salted.candidate_run_key != first.candidate_run_key

    async def test_regressed_candidate_is_blocked(self, services: Services, tmp_path: Path) -> None:
        report = await compare(services, "rag_faq", candidate_version="C", out_dir=tmp_path)
        assert report.gate and report.gate.decision == "block"
        assert "task_success_no_regression" in [r.rule_id for r in report.gate.blocking]
        assert report.regressions and report.pairwise and report.pairwise.n > 0
        assert report.segments and any(s.key == "language" for s in report.segments)

    async def test_threshold_override_is_recorded(self, services: Services) -> None:
        report = await compare(
            services,
            "rag_faq",
            candidate_version="C",
            pairwise=False,
            threshold_overrides={"task_success_no_regression": 0.5},
        )
        assert report.gate and report.gate.overrides == {"task_success_no_regression": 0.5}
        assert all(
            r.status != "fail" for r in report.gate.results if r.rule_id == "task_success_no_regression"
        )

    async def test_refuses_mismatched_datasets(self, services: Services) -> None:
        base = await services.runner.run(
            __import__("evalbench.runners.models", fromlist=["RunSpec"]).RunSpec(
                dataset_ref="support-intents@1.0.0", application="classifier", version="A"
            )
        )
        other = base.model_copy(update={"dataset_hash": "different"})
        with pytest.raises(ValueError, match="different dataset"):
            build_report(
                task_type="classifier",
                baseline=base,
                candidate=other,
                baseline_results=[],
                candidate_results=[],
                provider_mode="mock",
            )

    async def test_render_html_escapes_answers(self, services: Services) -> None:
        report = await compare(services, "classifier", candidate_version="B", pairwise=False, gate=False)
        report.warnings.append("<script>alert(1)</script>")
        html = render_html(report)
        assert "<script>alert(1)</script>" not in html and "not evaluated" in html
        write_report(report, Path(services.settings.work_dir) / "r")
