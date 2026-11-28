"""Reproducible EvalBench benchmark (offline, mock provider, no API keys).

Three questions, each answered on a fresh temporary database:

1. **Quality and gates** -- the four reference comparisons (three A/B upgrades and one
   deliberately regressed candidate). Executed twice in independent databases; the script
   fails if any quality number, interval or gate decision differs between the two
   executions. Same code + same data + same seed => same numbers.
2. **Concurrency** -- one full run with simulated provider latency at several
   ``concurrency_limit`` values. Wall-clock numbers depend on the machine and are reported
   as such; the *shape* (throughput grows until the slowest dependency saturates) is the point.
3. **Retries under injected faults** -- a fixed share of first attempts fails with a transient
   error. Shows what ``max_retries`` buys (recovered cases) and costs (extra attempts).

Usage::

    uv run python scripts/benchmark.py            # writes docs/benchmark-results.json
    uv run python scripts/benchmark.py --quick    # skip the concurrency sweep

All numbers come from the mock provider: they validate the evaluation machinery, not any
real model. The output file says so in ``provider_mode``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
for key in [k for k in os.environ if k.startswith("EVALBENCH_")]:
    del os.environ[key]  # the benchmark must not inherit a live provider or a shared database

from evalbench import __version__  # noqa: E402
from evalbench.config import Settings  # noqa: E402
from evalbench.gates.alerts import AlertManager  # noqa: E402
from evalbench.runners.models import RunSpec  # noqa: E402
from evalbench.services import Services, build_services  # noqa: E402
from evalbench.workflows import compare, sync_datasets  # noqa: E402

COMPARISONS = [("rag_faq", "B"), ("tool_agent", "B"), ("classifier", "B"), ("rag_faq", "C")]
HEADLINE = {
    "rag": ["task_success", "groundedness", "answer_relevance", "precision_at_k", "fact_recall"],
    "agent": [
        "task_success",
        "tool_selection_accuracy",
        "argument_correctness",
        "escalation_correct",
        "policy_violation",
    ],
    "classifier": ["task_success", "accuracy", "format_valid"],
}
CONCURRENCY_LEVELS = [1, 4, 8, 16]


def fresh_services(tmp: Path, **overrides: Any) -> Services:
    values: dict[str, Any] = {
        "provider": "mock",
        "judge_provider": "mock",
        "database_url": f"sqlite:///{tmp / 'evalbench.db'}",
        "work_dir": tmp / "work",
        "random_seed": 42,
        "bootstrap_resamples": 2000,
        "mock_latency_scale": 0.0,
        "anonymization_salt": "benchmark-only-salt",
    }
    values.update(overrides)
    services = build_services(Settings(_env_file=None, **values))  # type: ignore[call-arg]
    sync_datasets(services)
    return services


def r(value: float | None, ndigits: int = 4) -> float | None:
    return None if value is None else round(value, ndigits)


async def quality_pass(tmp: Path) -> list[dict[str, Any]]:
    services = fresh_services(tmp)
    silent = AlertManager([])
    rows = []
    for application, candidate in COMPARISONS:
        report = await compare(
            services, application, candidate_version=candidate, alerts=silent, out_dir=tmp / "reports"
        )
        wanted = HEADLINE.get(report.task_type, ["task_success"])
        metrics = {
            m.metric: {
                "baseline": r(m.baseline),
                "candidate": r(m.candidate),
                "delta": r(m.delta.estimate),
                "ci_low": r(m.delta.low),
                "ci_high": r(m.delta.high),
                "significant": m.significant,
                "direction": m.direction,
            }
            for m in report.metrics
            if m.metric in wanted
        }
        ops = {o.metric: (r(o.baseline, 6), r(o.candidate, 6)) for o in report.operational}
        rows.append(
            {
                "application": application,
                "baseline": report.baseline_version,
                "candidate": candidate,
                "dataset": f"{report.dataset_ref} ({report.dataset_hash[:12]})",
                "n_paired": report.n_paired,
                "metrics": metrics,
                "cost_per_success_usd": ops.get("cost_per_success_usd"),
                "pairwise_candidate_win_rate": (
                    r(report.pairwise.candidate_win_rate.estimate) if report.pairwise else None
                ),
                "gate": report.gate.decision if report.gate else None,
                "blocking_rules": [b.rule_id for b in report.gate.blocking] if report.gate else [],
            }
        )
    return rows


async def concurrency_sweep(tmp_root: Path) -> list[dict[str, Any]]:
    rows = []
    for level in CONCURRENCY_LEVELS:
        tmp = tmp_root / f"c{level}"
        tmp.mkdir()
        services = fresh_services(tmp, mock_latency_scale=1.0, cache_enabled=False, concurrency_limit=level)
        spec = RunSpec(dataset_ref="nexus-faq@1.0.0", application="rag_faq", version="A")
        started = time.perf_counter()
        record = await services.runner.run(spec)
        wall = time.perf_counter() - started
        ops = record.summary.operational if record.summary else {}
        n = record.summary.n_cases if record.summary else 0
        rows.append(
            {
                "concurrency_limit": level,
                "cases": n,
                "wall_seconds": round(wall, 2),
                "cases_per_second": round(n / wall, 2) if wall else None,
                "case_latency_p95_ms": r(ops.get("latency_p95_ms"), 1),
            }
        )
    return rows


async def fault_injection(tmp_root: Path) -> list[dict[str, Any]]:
    rows = []
    for retries in (0, 1, 3):
        tmp = tmp_root / f"r{retries}"
        tmp.mkdir()
        services = fresh_services(
            tmp,
            mock_transient_failure_rate=0.2,
            max_retries=retries,
            retry_base_delay_seconds=0.01,
            retry_max_delay_seconds=0.05,
            cache_enabled=False,
        )
        spec = RunSpec(dataset_ref="support-intents@1.0.0", application="classifier", version="B")
        record = await services.runner.run(spec)
        summary = record.summary
        assert summary is not None
        results = services.store.case_results(record.run_key)
        rows.append(
            {
                "max_retries": retries,
                "cases": summary.n_cases,
                "succeeded": summary.n_succeeded,
                "failed": summary.n_failed,
                "errors_by_type": summary.errors_by_type,
                "total_attempts": sum(c.attempts for c in results),
                "retry_rate": r(summary.operational.get("retry_rate")),
            }
        )
    return rows


def git_sha() -> str:
    try:
        cmd = ["git", "rev-parse", "--short", "HEAD"]  # metadata only; git from PATH is fine here
        return subprocess.check_output(cmd, text=True, cwd=ROOT).strip()  # noqa: S603
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def print_summary(result: dict[str, Any]) -> None:
    print("\nQuality and gates (mock provider, seed 42)")
    print(f"{'comparison':<22}{'task_success':>22}{'delta [95% CI]':>28}{'gate':>8}")
    for row in result["quality"]:
        ts = row["metrics"]["task_success"]
        name = f"{row['application']} {row['baseline']}->{row['candidate']}"
        delta = f"{ts['delta']:+.3f} [{ts['ci_low']:+.3f}, {ts['ci_high']:+.3f}]"
        print(f"{name:<22}{ts['baseline']:>10.3f} -> {ts['candidate']:<8.3f}{delta:>28}{row['gate']:>8}")
    print(f"reproducible across two fresh databases: {result['reproducible']}")
    if result.get("concurrency"):
        print("\nConcurrency (simulated latency, machine-dependent)")
        for row in result["concurrency"]:
            print(
                f"  concurrency_limit={row['concurrency_limit']:<3} {row['wall_seconds']:>6.2f}s "
                f"{row['cases_per_second']:>6.2f} cases/s"
            )
    print("\nTransient faults injected (mock_transient_failure_rate=0.2, deterministic per request)")
    for row in result["fault_injection"]:
        print(
            f"  max_retries={row['max_retries']}  succeeded {row['succeeded']}/{row['cases']}  "
            f"attempts={row['total_attempts']}  errors={row['errors_by_type']}"
        )


async def run_benchmark(quick: bool) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="evalbench-bench-") as raw:
        root = Path(raw)
        (root / "q1").mkdir()
        (root / "q2").mkdir()
        started = time.perf_counter()
        first = await quality_pass(root / "q1")
        second = await quality_pass(root / "q2")
        reproducible = json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
        (root / "conc").mkdir()
        concurrency = [] if quick else await concurrency_sweep(root / "conc")
        (root / "faults").mkdir()
        faults = await fault_injection(root / "faults")
        elapsed = time.perf_counter() - started

    result = {
        "provider_mode": "mock",
        "note": "Mock provider: validates the evaluation pipeline, not a real model.",
        "evalbench_version": __version__,
        "git_commit": git_sha(),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "random_seed": 42,
        "bootstrap_resamples": 2000,
        "reproducible": reproducible,
        "quality": first,
        "concurrency": concurrency,
        "fault_injection": faults,
        "benchmark_seconds": round(elapsed, 1),
    }
    return result


def main(quick: bool, out: Path) -> int:
    result = asyncio.run(run_benchmark(quick))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print_summary(result)
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"\nwrote {shown}")
    return 0 if result["reproducible"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="skip the concurrency sweep")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "benchmark-results.json")
    args = parser.parse_args()
    sys.exit(main(args.quick, args.out))
