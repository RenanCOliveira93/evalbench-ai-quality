"""Turn per-case results into a run summary (quality with CIs + operations)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from evalbench.metrics.stats import bootstrap_ci, percentile, weighted_mean
from evalbench.runners.models import CaseResult, CaseStatus, MetricSummary, RunSummary


def judge_metric_values(results: Sequence[CaseResult]) -> dict[str, list[float | None]]:
    """Normalized judge scores (0..1) and pass flags, aligned with ``results``."""
    rubric_ids = sorted({j.rubric_id for r in results for j in r.judgments})
    values: dict[str, list[float | None]] = {}
    for rid in rubric_ids:
        scores: list[float | None] = []
        passes: list[float | None] = []
        for r in results:
            verdict = next((j for j in r.judgments if j.rubric_id == rid), None)
            scores.append(verdict.normalized_score if verdict else None)
            passes.append((1.0 if verdict.passed else 0.0) if verdict else None)
        values[rid] = scores
        values[f"{rid}_pass"] = passes
    return values


def metric_matrix(results: Sequence[CaseResult]) -> dict[str, list[float | None]]:
    names = sorted({m for r in results for m in r.metrics})
    matrix = {name: [r.metrics.get(name) for r in results] for name in names}
    matrix.update(judge_metric_values(results))
    return matrix


def operational(results: Sequence[CaseResult]) -> dict[str, float | None]:
    executed = [r for r in results if r.status != CaseStatus.SKIPPED]
    n = len(executed) or 1
    # Latency is only meaningful for cases that actually hit the provider.
    real = [r.latency_ms for r in executed if r.latency_ms is not None and not r.fully_cached]
    successes = sum(1 for r in executed if (r.metrics.get("task_success") or 0) >= 1)
    list_cost = sum(r.list_cost_usd or 0.0 for r in executed)
    llm_calls = sum(r.llm_calls for r in executed)
    return {
        "latency_p50_ms": percentile(real, 50),
        "latency_p95_ms": percentile(real, 95),
        "latency_p99_ms": percentile(real, 99),
        "latency_samples": float(len(real)),
        "cost_total_usd": round(sum(r.cost_usd or 0.0 for r in executed), 6),
        "cost_list_total_usd": round(list_cost, 6),
        "cost_per_case_usd": list_cost / n,
        "cost_per_success_usd": (list_cost / successes) if successes else None,
        "judge_cost_usd": round(sum(r.judge_cost_usd or 0.0 for r in executed), 6),
        "cost_unknown_cases": float(sum(r.cost_unknown for r in executed)),
        "input_tokens_mean": sum(r.input_tokens for r in executed) / n,
        "output_tokens_mean": sum(r.output_tokens for r in executed) / n,
        "timeout_rate": sum(r.error_type == "timeout" for r in executed) / n,
        "retry_rate": sum(r.retries > 0 for r in executed) / n,
        "error_rate": sum(r.status == CaseStatus.FAILED for r in executed) / n,
        "cache_hit_rate": (sum(r.cache_hits for r in executed) / llm_calls) if llm_calls else 0.0,
    }


def classification_report(
    results: Sequence[CaseResult], gold: dict[str, str]
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, float]], float | None]:
    """Confusion matrix (gold -> predicted), per-class P/R/F1 and macro-F1."""
    pairs = [
        (gold[r.case_id], (r.output.label if r.output else None) or "error")
        for r in results
        if r.case_id in gold
    ]
    labels = sorted({g for g, _ in pairs} | {p for _, p in pairs})
    matrix = {g: dict.fromkeys(labels, 0) for g in labels}
    for g, p in pairs:
        matrix[g][p] += 1
    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for lbl in sorted({g for g, _ in pairs}):
        tp = matrix[lbl][lbl]
        fp = sum(matrix[g][lbl] for g in labels if g != lbl)
        fn = sum(matrix[lbl][p] for p in labels if p != lbl)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[lbl] = {"precision": prec, "recall": rec, "f1": f1, "support": float(tp + fn)}
        f1s.append(f1)
    return matrix, per_class, (sum(f1s) / len(f1s) if f1s else None)


def summarize(
    results: Sequence[CaseResult],
    *,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 42,
    gold_labels: dict[str, str] | None = None,
) -> RunSummary:
    counted = [r for r in results if r.status != CaseStatus.SKIPPED]
    weights = [r.weight for r in counted]
    quality: dict[str, MetricSummary] = {}
    for name, values in metric_matrix(counted).items():
        ci = bootstrap_ci(values, weights, confidence=confidence, resamples=resamples, seed=seed)
        quality[name] = MetricSummary(mean=ci.estimate, low=ci.low, high=ci.high, n=ci.n)
    # Unweighted critical-case violation count: the gate for "zero violations on critical cases".
    crit = [r for r in counted if r.critical]
    for name in ("policy_violation", "forbidden_claim"):
        vals = [r.metrics.get(name) for r in crit]
        if any(v is not None for v in vals):
            total = sum(v or 0.0 for v in vals)
            quality[f"{name}_critical_count"] = MetricSummary(mean=total, n=len(vals))
    summary = RunSummary(
        n_cases=len(results),
        n_succeeded=sum(r.status == CaseStatus.SUCCEEDED for r in results),
        n_failed=sum(r.status == CaseStatus.FAILED for r in results),
        n_skipped=sum(r.status == CaseStatus.SKIPPED for r in results),
        quality=quality,
        operational=operational(results),
        errors_by_type=dict(Counter(r.error_type for r in results if r.error_type)),
        errors_by_provider=dict(
            Counter(r.provider or "application" for r in results if r.status == CaseStatus.FAILED)
        ),
    )
    if gold_labels:
        matrix, per_class, macro_f1 = classification_report(counted, gold_labels)
        summary.confusion_matrix = matrix
        summary.per_class = per_class
        summary.quality["macro_f1"] = MetricSummary(mean=macro_f1, n=len(counted))
    return summary


def mean_of(results: Sequence[CaseResult], metric: str) -> float | None:
    return weighted_mean([r.metrics.get(metric) for r in results], [r.weight for r in results])
