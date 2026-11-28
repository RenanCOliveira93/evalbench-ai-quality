"""A/B comparison report (the artifact a reviewer reads before approving a change)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from evalbench.gates.engine import GateResult
from evalbench.hashing import short_hash
from evalbench.judges.pairwise import PairwiseVerdict
from evalbench.metrics.aggregate import metric_matrix
from evalbench.metrics.deterministic import LOWER_IS_BETTER
from evalbench.metrics.segmentation import SegmentComparison, compare_segments
from evalbench.metrics.stats import Interval, paired_comparison, wilson_interval
from evalbench.runners.models import CaseResult, RunRecord

INFORMATIONAL = frozenset({"abstained", "step_count"})


class MetricRow(BaseModel):
    metric: str
    higher_is_better: bool
    baseline: float | None
    candidate: float | None
    delta: Interval
    relative_change: float | None
    wins: int
    losses: int
    ties: int
    p_value: float | None
    significant: bool
    direction: Literal["improved", "regressed", "no_change", "inconclusive"]


class OperationalRow(BaseModel):
    metric: str
    baseline: float | None
    candidate: float | None
    relative_change: float | None
    higher_is_better: bool = False


class PairwiseSummary(BaseModel):
    n: int
    candidate_wins: int
    baseline_wins: int
    ties: int
    inconsistent: int
    position_bias_rate: float | None
    candidate_win_rate: Interval
    rubric_version: str
    judge_model: str


class CaseDiff(BaseModel):
    case_id: str
    tags: dict[str, str]
    baseline_success: float | None
    candidate_success: float | None
    baseline_answer: str | None
    candidate_answer: str | None
    baseline_trace_id: str | None
    candidate_trace_id: str | None


class ComparisonReport(BaseModel):
    report_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    application: str
    task_type: str
    dataset_ref: str
    dataset_hash: str
    baseline_version: str
    candidate_version: str
    baseline_run_key: str
    candidate_run_key: str
    baseline_config: dict[str, Any]
    candidate_config: dict[str, Any]
    provider_mode: str
    confidence_level: float
    n_paired: int
    metrics: list[MetricRow]
    operational: list[OperationalRow]
    segments: list[SegmentComparison]
    pairwise: PairwiseSummary | None = None
    gate: GateResult | None = None
    regressions: list[CaseDiff] = Field(default_factory=list)
    improvements: list[CaseDiff] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    mlflow_run_id: str | None = None

    @property
    def headline(self) -> str:
        row = next((m for m in self.metrics if m.metric == "task_success"), None)
        if row is None or row.delta.estimate is None:
            return "no task_success metric"
        ci = f"[{row.delta.low:+.3f}, {row.delta.high:+.3f}]" if row.delta.low is not None else ""
        verdict = "significant" if row.significant else "not significant"
        change = f"{row.baseline:.3f} -> {row.candidate:.3f}"
        return f"task_success {change} (delta {row.delta.estimate:+.3f} {ci}, {verdict})"


def _direction(
    metric: str, delta: Interval, significant: bool
) -> Literal["improved", "regressed", "no_change", "inconclusive"]:
    if delta.estimate is None:
        return "inconclusive"
    if abs(delta.estimate) < 1e-12:
        return "no_change"
    if not significant:
        return "inconclusive"
    better = delta.estimate < 0 if metric in LOWER_IS_BETTER else delta.estimate > 0
    return "improved" if better else "regressed"


def _diff(b: CaseResult, c: CaseResult) -> CaseDiff:
    return CaseDiff(
        case_id=b.case_id,
        tags=b.tags,
        baseline_success=b.metrics.get("task_success"),
        candidate_success=c.metrics.get("task_success"),
        baseline_answer=(b.output.answer if b.output else b.error_type),
        candidate_answer=(c.output.answer if c.output else c.error_type),
        baseline_trace_id=b.trace_id,
        candidate_trace_id=c.trace_id,
    )


def summarize_pairwise(verdicts: Sequence[PairwiseVerdict], confidence: float) -> PairwiseSummary | None:
    if not verdicts:
        return None
    cand = sum(v.winner == "B" for v in verdicts)
    base = sum(v.winner == "A" for v in verdicts)
    checked = [v for v in verdicts if v.consistent is not None]
    inconsistent = sum(v.consistent is False for v in checked)
    decisive = cand + base
    return PairwiseSummary(
        n=len(verdicts),
        candidate_wins=cand,
        baseline_wins=base,
        ties=len(verdicts) - decisive,
        inconsistent=inconsistent,
        position_bias_rate=(inconsistent / len(checked)) if checked else None,
        candidate_win_rate=wilson_interval(cand, decisive, confidence),
        rubric_version=verdicts[0].rubric_version,
        judge_model=verdicts[0].judge_model,
    )


def build_report(
    *,
    task_type: str,
    baseline: RunRecord,
    candidate: RunRecord,
    baseline_results: Sequence[CaseResult],
    candidate_results: Sequence[CaseResult],
    provider_mode: str,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 42,
    min_segment_size: int = 5,
    pairwise: Sequence[PairwiseVerdict] = (),
) -> ComparisonReport:
    if baseline.dataset_hash != candidate.dataset_hash:
        raise ValueError("baseline and candidate ran on different dataset versions; comparison refused")
    cand_by_id = {r.case_id: r for r in candidate_results}
    paired_b = [r for r in baseline_results if r.case_id in cand_by_id]
    paired_c = [cand_by_id[r.case_id] for r in paired_b]
    weights = [r.weight for r in paired_b]
    mb, mc = metric_matrix(paired_b), metric_matrix(paired_c)
    rows: list[MetricRow] = []
    for name in sorted(set(mb) & set(mc)):
        res = paired_comparison(
            name, mb[name], mc[name], weights, confidence=confidence, resamples=resamples, seed=seed
        )
        significant = res.delta.excludes_zero
        rows.append(
            MetricRow(
                metric=name,
                higher_is_better=name not in LOWER_IS_BETTER,
                baseline=res.baseline,
                candidate=res.candidate,
                delta=res.delta,
                relative_change=res.relative_change,
                wins=res.wins,
                losses=res.losses,
                ties=res.ties,
                p_value=res.p_value,
                significant=significant,
                direction=_direction(name, res.delta, significant)
                if name not in INFORMATIONAL
                else "no_change",
            )
        )
    rows.sort(key=lambda r: (r.metric != "task_success", r.metric))
    ops: list[OperationalRow] = []
    bo = baseline.summary.operational if baseline.summary else {}
    co = candidate.summary.operational if candidate.summary else {}
    for name in bo:
        b, c = bo.get(name), co.get(name)
        rel = (c - b) / abs(b) if b and c is not None else None
        ops.append(OperationalRow(metric=name, baseline=b, candidate=c, relative_change=rel))
    segments = compare_segments(
        paired_b,
        paired_c,
        "task_success",
        min_size=min_segment_size,
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )
    regressions = [
        _diff(b, c)
        for b, c in zip(paired_b, paired_c, strict=True)
        if (b.metrics.get("task_success") or 0) > (c.metrics.get("task_success") or 0)
    ]
    improvements = [
        _diff(b, c)
        for b, c in zip(paired_b, paired_c, strict=True)
        if (b.metrics.get("task_success") or 0) < (c.metrics.get("task_success") or 0)
    ]
    warnings: list[str] = []
    n = len(paired_b)
    if n < 30:
        warnings.append(f"only {n} paired cases: confidence intervals are wide; treat small deltas as noise")
    for label, rec in (("baseline", bo), ("candidate", co)):
        if (rec.get("cache_hit_rate") or 0) > 0:
            warnings.append(
                f"{label} used cached responses ({rec['cache_hit_rate']:.0%}); latency excludes cached cases"
            )
        if rec.get("cost_unknown_cases"):
            warnings.append(f"{label} has {int(rec['cost_unknown_cases'] or 0)} case(s) with unpriced models")
    if provider_mode == "mock":
        warnings.append("provider mode is MOCK: numbers validate the pipeline, not a real model")
    small = [f"{s.key}={s.value}" for s in segments if s.small_sample]
    if small:
        warnings.append(f"segments below {min_segment_size} cases (not gated): {', '.join(small)}")
    return ComparisonReport(
        report_id=short_hash([baseline.run_key, candidate.run_key]),
        application=baseline.application,
        task_type=task_type,
        dataset_ref=baseline.dataset_ref,
        dataset_hash=baseline.dataset_hash,
        baseline_version=baseline.application_version,
        candidate_version=candidate.application_version,
        baseline_run_key=baseline.run_key,
        candidate_run_key=candidate.run_key,
        baseline_config=baseline.config,
        candidate_config=candidate.config,
        provider_mode=provider_mode,
        confidence_level=confidence,
        n_paired=n,
        metrics=rows,
        operational=ops,
        segments=segments,
        pairwise=summarize_pairwise(pairwise, confidence),
        regressions=regressions,
        improvements=improvements,
        warnings=warnings,
    )
