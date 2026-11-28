"""Render a :class:`ComparisonReport` as self-contained HTML (no external assets) and JSON."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, PackageLoader, select_autoescape

from evalbench.metrics.stats import Interval
from evalbench.reports.comparison import ComparisonReport

_env = Environment(
    loader=PackageLoader("evalbench.reports", "templates"), autoescape=select_autoescape(["html", "j2"])
)


def fmt(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "–"
    if abs(value) >= 100:
        text = f"{value:,.0f}"
    elif abs(value) >= 1:
        text = f"{value:.2f}"
    elif value == 0:
        text = "0"
    elif abs(value) < 0.001:
        text = f"{value:.2e}"
    else:
        text = f"{value:.3f}"
    return f"+{text}" if signed and value > 0 else text


def forest(delta: Interval, width: int = 140, height: int = 14) -> str:
    """Tiny inline SVG: CI as a line, point estimate as a dot, dashed zero line."""
    if delta.estimate is None or delta.low is None or delta.high is None:
        return ""
    span = max(abs(delta.low), abs(delta.high), 1e-9) * 1.15

    def x(v: float) -> float:
        return round(width / 2 + v / span * (width / 2 - 4), 1)

    mid = height / 2
    return (
        f'<svg width="{width}" height="{height}" role="img" '
        f'aria-label="CI {delta.low:+.3f} to {delta.high:+.3f}">'
        f'<line class="axis" x1="0" y1="{mid}" x2="{width}" y2="{mid}"/>'
        f'<line class="zero" x1="{width / 2}" y1="1" x2="{width / 2}" y2="{height - 1}"/>'
        f'<line class="ci" x1="{x(delta.low)}" y1="{mid}" x2="{x(delta.high)}" y2="{mid}"/>'
        f'<circle class="pt" cx="{x(delta.estimate)}" cy="{mid}" r="3.5"/></svg>'
    )


def render_html(report: ComparisonReport) -> str:
    return _env.get_template("comparison.html.j2").render(r=report, fmt=fmt, forest=forest)


def write_report(report: ComparisonReport, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{report.application}_{report.baseline_version}_vs_{report.candidate_version}"
    html_path = out_dir / f"{stem}.html"
    json_path = out_dir / f"{stem}.json"
    html_path.write_text(render_html(report), encoding="utf-8")
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return html_path, json_path
