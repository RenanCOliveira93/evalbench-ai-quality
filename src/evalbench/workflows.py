"""End-to-end workflows shared by the CLI, the API worker and Jenkins.

``compare``: run baseline and candidate on the same approved dataset (idempotently), judge
pairs blindly, build the paired report, evaluate quality gates, write HTML + JSON, log to
MLflow and raise alerts.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from evalbench.datasets import lockfile
from evalbench.datasets.registry import parse_ref
from evalbench.datasets.schema import Split, TaskType
from evalbench.gates.alerts import AlertManager, RegressionAlert, build_alert_manager
from evalbench.gates.engine import GateConfig, GateInputs, GateResult, evaluate_gates
from evalbench.judges.pairwise import PairwiseVerdict
from evalbench.metrics.stats import Interval
from evalbench.reports.comparison import ComparisonReport, build_report
from evalbench.reports.render import write_report
from evalbench.runners.models import CaseResult, RunRecord, RunSpec
from evalbench.services import Services

PAIRWISE_TASKS = {TaskType.RAG}


def sync_datasets(services: Services) -> list[str]:
    """Publish every approved dataset from ``data/datasets/lock.json`` into the registry."""
    return [d.ref for d in lockfile.sync(services.settings.data_dir / "datasets", services.datasets)]


async def _pairwise(
    services: Services,
    task_type: TaskType,
    dataset_ref: str,
    base: list[CaseResult],
    cand: list[CaseResult],
    concurrency: int,
) -> list[PairwiseVerdict]:
    if task_type not in PAIRWISE_TASKS:
        return []
    rubric = services.rubrics.load("pairwise_preference", "1.0.0")
    dataset = services.datasets.get_ref(dataset_ref)
    cases = {c.case_id: c for c in dataset.cases}
    cand_by_id = {r.case_id: r for r in cand}
    sem = asyncio.Semaphore(concurrency)

    async def one(b: CaseResult) -> PairwiseVerdict | None:
        c = cand_by_id.get(b.case_id)
        if c is None or b.output is None or c.output is None:
            return None
        async with sem:
            return await services.pairwise.compare(rubric, cases[b.case_id], b.output, c.output)

    verdicts = await asyncio.gather(*(one(b) for b in base))
    return [v for v in verdicts if v is not None]


def gate_inputs(
    report: ComparisonReport, baseline: RunRecord, candidate: RunRecord, min_segment_size: int
) -> GateInputs:
    def flat(rec: RunRecord) -> dict[str, float | None]:
        values: dict[str, float | None] = {}
        if rec.summary:
            values.update({k: v.mean for k, v in rec.summary.quality.items()})
            values.update(rec.summary.operational)
        return values

    cand_ci = {}
    if candidate.summary:
        cand_ci = {
            k: Interval(estimate=v.mean, low=v.low, high=v.high, n=v.n)
            for k, v in candidate.summary.quality.items()
        }
    unknown = int((candidate.summary.operational.get("cost_unknown_cases") or 0) if candidate.summary else 0)
    return GateInputs(
        task_type=report.task_type,
        baseline=flat(baseline),
        candidate=flat(candidate),
        deltas={m.metric: m.delta for m in report.metrics},
        candidate_ci=cand_ci,
        segments=report.segments,
        min_segment_size=min_segment_size,
        cost_unknown_cases=unknown,
    )


async def compare(
    services: Services,
    application: str,
    *,
    baseline_version: str | None = None,
    candidate_version: str,
    dataset_ref: str | None = None,
    split: Split | None = None,
    pairwise: bool = True,
    gate: bool = True,
    threshold_overrides: dict[str, float] | None = None,
    waivers: dict[str, str] | None = None,
    out_dir: Path | None = None,
    alerts: AlertManager | None = None,
    run_salt: str | None = None,
) -> ComparisonReport:
    s = services.settings
    entry = services.catalog.entry(application)
    dataset_ref = dataset_ref or entry.dataset
    baseline_version = baseline_version or entry.baseline
    parse_ref(dataset_ref)
    specs = [
        RunSpec(dataset_ref=dataset_ref, application=application, version=v, split=split, run_salt=run_salt)
        for v in (baseline_version, candidate_version)
    ]
    base_rec, cand_rec = await asyncio.gather(*(services.runner.run(spec) for spec in specs))
    base_res = services.store.case_results(base_rec.run_key)
    cand_res = services.store.case_results(cand_rec.run_key)
    dataset = services.datasets.get_ref(dataset_ref)
    verdicts = (
        await _pairwise(services, dataset.task_type, dataset_ref, base_res, cand_res, s.concurrency_limit)
        if pairwise
        else []
    )
    mode = s.provider if s.provider == s.judge_provider else f"{s.provider}+judge:{s.judge_provider}"
    report = build_report(
        task_type=dataset.task_type.value,
        baseline=base_rec,
        candidate=cand_rec,
        baseline_results=base_res,
        candidate_results=cand_res,
        provider_mode=mode,
        confidence=s.confidence_level,
        resamples=s.bootstrap_resamples,
        seed=s.random_seed,
        min_segment_size=s.min_segment_size,
        pairwise=verdicts,
    )
    if gate:
        config = GateConfig.load(
            s.gates_file, default_threshold=s.gate_threshold, overrides=threshold_overrides
        )
        report.gate = evaluate_gates(
            config,
            gate_inputs(report, base_rec, cand_rec, s.min_segment_size),
            waivers=waivers,
            overrides=threshold_overrides,
        )
    artifacts: list[Path] = []
    if out_dir is not None:
        artifacts = list(write_report(report, out_dir))
    report.mlflow_run_id = services.tracker.log_comparison(report, artifacts)
    if out_dir is not None and report.mlflow_run_id:  # rewrite with the MLflow id included
        write_report(report, out_dir)
    await _alert(alerts or build_alert_manager(s.alert_webhook_url), report)
    return report


async def _alert(manager: AlertManager, report: ComparisonReport) -> None:
    gate: GateResult | None = report.gate
    regressed = [m.metric for m in report.metrics if m.direction == "regressed"]
    reasons = [r.message for r in gate.blocking] if gate else []
    reasons += [f"{m} regressed significantly" for m in regressed if not any(m in x for x in reasons)]
    await manager.notify(
        RegressionAlert(
            application=report.application,
            baseline_version=report.baseline_version,
            candidate_version=report.candidate_version,
            decision=gate.decision if gate else "none",
            reasons=reasons,
            report_id=report.report_id,
            regressed_metrics=regressed,
        ),
        blocking_rules=[r.rule_id for r in gate.blocking] if gate else [],
    )
