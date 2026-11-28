"""Command line interface. ``evalbench --help`` lists every command."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from evalbench.config import Settings, get_settings
from evalbench.datasets import lockfile
from evalbench.datasets.anonymize import Anonymizer
from evalbench.datasets.registry import load_dataset_file
from evalbench.datasets.schema import Split
from evalbench.errors import EvalBenchError
from evalbench.judges.rubric import RubricRegistry
from evalbench.reports.comparison import ComparisonReport
from evalbench.runners.models import RunSpec
from evalbench.services import Services, build_services
from evalbench.workflows import compare, sync_datasets

app = typer.Typer(
    help="EvalBench: evaluate and compare RAG systems, agents and classifiers.", no_args_is_help=True
)
dataset_app = typer.Typer(help="Versioned evaluation datasets.", no_args_is_help=True)
rubric_app = typer.Typer(help="Versioned judge rubrics.", no_args_is_help=True)
review_app = typer.Typer(help="Blind human review.", no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")
app.add_typer(rubric_app, name="rubric")
app.add_typer(review_app, name="review")


def _settings() -> Settings:
    return get_settings()


def _services() -> Services:
    services = build_services(_settings())
    sync_datasets(services)
    return services


def _parse_pairs(values: list[str] | None, cast: Any = str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in values or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise typer.BadParameter(f"expected key=value, got {item!r}")
        out[key.strip()] = cast(value.strip())
    return out


def _fail(exc: Exception) -> None:
    typer.secho(f"error: {exc}", fg=typer.colors.RED, err=True)
    raise typer.Exit(2)


@app.callback()
def _main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )


# ---------------------------------------------------------------------------------------------
# datasets
# ---------------------------------------------------------------------------------------------
@dataset_app.command("validate")
def dataset_validate(path: Path) -> None:
    """Validate the schema of an authored dataset file."""
    try:
        d = load_dataset_file(path)
    except EvalBenchError as exc:
        _fail(exc)
    typer.echo(f"{d.ref}: {len(d.cases)} cases, hash {d.compute_hash()[:12]}")


@dataset_app.command("anonymize")
def dataset_anonymize(path: Path, out: Annotated[Path, typer.Option("--out", "-o")]) -> None:
    """Pseudonymize PII in a dataset file (emails, phones, CPF/CNPJ, cards, IPs, secrets)."""
    s = _settings()
    anonymizer = Anonymizer(s.anonymization_salt.get_secret_value())
    d = load_dataset_file(path)
    cleaned = d.model_copy(update={"cases": tuple(anonymizer.anonymize_case(c) for c in d.cases)})
    out.write_text(
        yaml.safe_dump(
            cleaned.model_dump(mode="json", exclude={"created_at"}), sort_keys=False, allow_unicode=True
        )
    )
    typer.echo(f"wrote {out}")


@dataset_app.command("approve")
def dataset_approve(path: Path, by: Annotated[str, typer.Option("--by", help="Approver identity.")]) -> None:
    """Approve a dataset file: validate, check PII and pin its hash in data/datasets/lock.json."""
    s = _settings()
    services = build_services(s, configure_otel=False)
    try:
        entry = lockfile.approve_file(path, s.data_dir / "datasets", services.datasets, approved_by=by)
    except EvalBenchError as exc:
        _fail(exc)
    typer.echo(f"approved {path} by {entry.approved_by}: {entry.content_hash[:12]}")


@dataset_app.command("verify")
def dataset_verify() -> None:
    """Fail if an approved dataset file was edited in place (CI lint stage)."""
    errors, notices = lockfile.verify(_settings().data_dir / "datasets")
    for n in notices:
        typer.secho(f"notice: {n}", fg=typer.colors.YELLOW)
    for e in errors:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
    if errors:
        raise typer.Exit(1)
    typer.echo("datasets ok")


@dataset_app.command("list")
def dataset_list() -> None:
    """List datasets in the registry."""
    for d in _services().datasets.list():
        typer.echo(
            f"{d.ref:28} {d.status:10} {d.task_type:10} {len(d.cases):4} cases  {str(d.content_hash)[:12]}"
        )


# ---------------------------------------------------------------------------------------------
# rubrics
# ---------------------------------------------------------------------------------------------
@rubric_app.command("lock")
def rubric_lock() -> None:
    """Pin the content hash of every rubric version not yet pinned."""
    lock = RubricRegistry(_settings().rubrics_dir).write_lock()
    typer.echo(f"{len(lock)} rubric versions pinned")


@rubric_app.command("verify")
def rubric_verify() -> None:
    """Fail if a published rubric version was edited in place."""
    problems = RubricRegistry(_settings().rubrics_dir).verify_lock()
    for p in problems:
        typer.secho(f"error: {p}", fg=typer.colors.RED, err=True)
    if problems:
        raise typer.Exit(1)
    typer.echo("rubrics ok")


# ---------------------------------------------------------------------------------------------
# runs and comparisons
# ---------------------------------------------------------------------------------------------
@app.command()
def run(
    application: str,
    version: Annotated[str, typer.Option("--version")],
    dataset: Annotated[str | None, typer.Option(help="name@version; defaults to the app's dataset")] = None,
    split: Annotated[Split | None, typer.Option()] = None,
    force: Annotated[bool, typer.Option(help="Ignore the idempotency key and re-run")] = False,
) -> None:
    """Run one application version on a dataset (idempotent)."""
    services = _services()
    ref = dataset or services.catalog.entry(application).dataset
    try:
        record = asyncio.run(
            services.runner.run(
                RunSpec(dataset_ref=ref, application=application, version=version, split=split), force=force
            )
        )
    except EvalBenchError as exc:
        _fail(exc)
    typer.echo(
        json.dumps({"run_key": record.run_key, "status": record.status, "reused": record.reused}, default=str)
    )
    if record.summary:
        for name, m in record.summary.quality.items():
            if m.mean is not None:
                ci = f"[{m.low:.3f}, {m.high:.3f}]" if m.low is not None and m.high is not None else ""
                typer.echo(f"  {name:32} {m.mean:8.3f} {ci}")


def _print_report(report: ComparisonReport, html_path: Path | None) -> None:
    gate = report.gate
    colour = {"pass": typer.colors.GREEN, "warn": typer.colors.YELLOW, "block": typer.colors.RED}
    typer.secho(f"\n{report.application}: {report.baseline_version} -> {report.candidate_version}", bold=True)
    typer.echo(f"  {report.headline}")
    for m in report.metrics:
        if m.direction in ("improved", "regressed"):
            typer.echo(f"  {m.direction:9} {m.metric:30} {m.baseline:.3f} -> {m.candidate:.3f}")
    if gate:
        typer.secho(f"  gate: {gate.decision.upper()}", fg=colour[gate.decision], bold=True)
        for r in gate.results:
            if r.status in ("fail", "missing_data", "waived"):
                typer.echo(f"    [{r.severity}] {r.rule_id}: {r.message}")
    for w in report.warnings:
        typer.secho(f"  note: {w}", fg=typer.colors.YELLOW)
    if html_path:
        typer.echo(f"  report: {html_path}")


@app.command("compare")
def compare_cmd(
    application: str,
    candidate: Annotated[str, typer.Option("--candidate")],
    baseline: Annotated[
        str | None, typer.Option("--baseline", help="Defaults to the production version")
    ] = None,
    dataset: Annotated[str | None, typer.Option()] = None,
    split: Annotated[Split | None, typer.Option()] = None,
    out: Annotated[Path, typer.Option(help="Directory for the HTML/JSON report")] = Path("reports/out"),
    threshold: Annotated[list[str] | None, typer.Option(help="rule_id=value override (repeatable)")] = None,
    waive: Annotated[list[str] | None, typer.Option(help="rule_id=justification (repeatable)")] = None,
    pairwise: Annotated[bool, typer.Option(help="Run the blind pairwise judge")] = True,
    fail_on_block: Annotated[bool, typer.Option(help="Exit 1 when the gate blocks (CI)")] = True,
) -> None:
    """A/B compare two versions, evaluate quality gates and write the report."""
    services = _services()
    try:
        report = asyncio.run(
            compare(
                services,
                application,
                baseline_version=baseline,
                candidate_version=candidate,
                dataset_ref=dataset,
                split=split,
                pairwise=pairwise,
                threshold_overrides=_parse_pairs(threshold, float),
                waivers=_parse_pairs(waive),
                out_dir=out,
            )
        )
    except (EvalBenchError, ValueError) as exc:
        _fail(exc)
    html_path = out / f"{report.application}_{report.baseline_version}_vs_{report.candidate_version}.html"
    _print_report(report, html_path)
    if fail_on_block and report.gate and report.gate.decision == "block":
        raise typer.Exit(1)


@app.command()
def demo(out: Annotated[Path, typer.Option()] = Path("reports/out")) -> None:
    """Offline end-to-end demo: three applications, A/B each, plus a blocked regression."""
    services = _services()
    plan = [("rag_faq", "B"), ("tool_agent", "B"), ("classifier", "B"), ("rag_faq", "C")]
    blocked = []
    for application, candidate in plan:
        report = asyncio.run(compare(services, application, candidate_version=candidate, out_dir=out))
        _print_report(report, out / f"{application}_A_vs_{candidate}.html")
        if report.gate and report.gate.decision == "block":
            blocked.append(f"{application}@{candidate}")
    typer.secho(f"\nBlocked candidates: {', '.join(blocked) or 'none'}", bold=True)


# ---------------------------------------------------------------------------------------------
# human review
# ---------------------------------------------------------------------------------------------
@review_app.command("create")
def review_create(
    application: str,
    candidate: Annotated[str | None, typer.Option(help="Pairwise review against the baseline")] = None,
    size: Annotated[int, typer.Option()] = 20,
) -> None:
    """Create a blind review batch (stratified: critical cases first)."""
    from evalbench.db import make_engine  # noqa: PLC0415
    from evalbench.judges.human_review import HumanReviewService  # noqa: PLC0415

    services = _services()
    entry = services.catalog.entry(application)
    dataset = services.datasets.get_ref(entry.dataset)
    base = asyncio.run(
        services.runner.run(RunSpec(dataset_ref=dataset.ref, application=application, version=entry.baseline))
    )
    cand_results = None
    if candidate:
        cand = asyncio.run(
            services.runner.run(RunSpec(dataset_ref=dataset.ref, application=application, version=candidate))
        )
        cand_results = services.store.case_results(cand.run_key)
    batch = HumanReviewService(make_engine(services.settings.database_url)).create_batch(
        cases={c.case_id: c for c in dataset.cases},
        baseline=services.store.case_results(base.run_key),
        candidate=cand_results,
        size=size,
        seed=services.settings.random_seed,
    )
    typer.echo(batch)


@review_app.command("export")
def review_export(batch: str) -> None:
    """Print the blind items of a batch as JSONL (for offline reviewers)."""
    from evalbench.db import make_engine  # noqa: PLC0415
    from evalbench.judges.human_review import HumanReviewService  # noqa: PLC0415

    typer.echo(HumanReviewService(make_engine(_settings().database_url)).export_jsonl(batch))


@review_app.command("import")
def review_import(path: Path) -> None:
    """Import reviewer labels from JSONL (review_id, reviewer, value, comment)."""
    from evalbench.db import make_engine  # noqa: PLC0415
    from evalbench.judges.human_review import HumanReviewService  # noqa: PLC0415

    n = HumanReviewService(make_engine(_settings().database_url)).import_jsonl(
        path.read_text(encoding="utf-8")
    )
    typer.echo(f"imported {n} labels")


@review_app.command("calibrate")
def review_calibrate(
    batch: str,
    rubric: Annotated[str, typer.Option(help="rubric_id@version")] = "groundedness@1.0.0",
) -> None:
    """Judge-human agreement on a completed pointwise batch, and whether the rubric may gate."""
    from evalbench.db import make_engine  # noqa: PLC0415
    from evalbench.judges.calibration import calibrate_batch  # noqa: PLC0415
    from evalbench.judges.human_review import HumanReviewService  # noqa: PLC0415

    settings = _settings()
    rubric_id, _, version = rubric.partition("@")
    loaded = RubricRegistry(settings.rubrics_dir).load(rubric_id, version or "1.0.0")
    try:
        reviews = HumanReviewService(make_engine(settings.database_url)).reveal(batch)
        report = calibrate_batch(loaded.rubric_id, loaded.pass_threshold, reviews)
    except ValueError as exc:
        _fail(EvalBenchError(str(exc)))
    typer.echo(report.model_dump_json(indent=2))


# ---------------------------------------------------------------------------------------------
# services
# ---------------------------------------------------------------------------------------------
@app.command()
def worker(
    max_jobs: Annotated[int | None, typer.Option()] = None,
    metrics_port: Annotated[
        int | None, typer.Option(help="Expose Prometheus /metrics on this port (0 = disabled)")
    ] = None,
) -> None:
    """Process jobs from the Redis queue (EVALBENCH_REDIS_URL).

    Evaluation metrics are produced in this process, so it serves its own ``/metrics`` for
    Prometheus to scrape (``--metrics-port`` or ``EVALBENCH_WORKER_METRICS_PORT``).
    """
    from evalbench.jobs import handle  # noqa: PLC0415
    from evalbench.runners.queue import RedisQueue  # noqa: PLC0415
    from evalbench.tracing.prometheus import REGISTRY  # noqa: PLC0415

    env_port = int(os.environ.get("EVALBENCH_WORKER_METRICS_PORT", "0"))
    port = metrics_port if metrics_port is not None else env_port
    if port:
        from prometheus_client import start_http_server  # noqa: PLC0415

        start_http_server(port, registry=REGISTRY)

    services = _services()
    if not services.settings.redis_url:
        _fail(EvalBenchError("EVALBENCH_REDIS_URL is not set"))
    queue = RedisQueue(str(services.settings.redis_url))

    async def handler(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        return await handle(services, kind, payload)

    processed = asyncio.run(queue.work(handler, stop_after=max_jobs))
    typer.echo(f"processed {processed} job(s)")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the HTTP API."""
    import uvicorn  # noqa: PLC0415

    uvicorn.run("evalbench.api.app:create_app", factory=True, host=host, port=port)


def main() -> None:  # pragma: no cover
    try:
        app()
    except KeyboardInterrupt:
        sys.exit(130)
