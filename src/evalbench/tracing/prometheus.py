"""Prometheus metrics exposed at ``GET /metrics`` (scraped by Prometheus, drawn by Grafana).

Traces answer "what happened in *this* case?"; these time series answer "how is quality,
cost and latency trending across runs?" and drive the regression alert rules in
``infra/prometheus/alerts.yml``. Labels are low-cardinality on purpose (application,
version, metric) -- never case ids.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry(auto_describe=True)

CASES = Counter(
    "evalbench_cases_total", "Evaluated cases", ["application", "version", "status"], registry=REGISTRY
)
CASE_LATENCY = Histogram(
    "evalbench_case_latency_seconds",
    "Application latency per case (cache hits excluded)",
    ["application", "version"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32),
    registry=REGISTRY,
)
LLM_COST = Counter(
    "evalbench_llm_cost_usd_total",
    "Provider cost actually paid",
    ["application", "component"],
    registry=REGISTRY,
)
LLM_TOKENS = Counter("evalbench_llm_tokens_total", "Tokens", ["application", "direction"], registry=REGISTRY)
RETRIES = Counter("evalbench_retries_total", "Retried provider attempts", ["application"], registry=REGISTRY)
CACHE_HITS = Counter("evalbench_cache_hits_total", "Response cache hits", ["application"], registry=REGISTRY)
QUALITY = Gauge(
    "evalbench_quality_metric",
    "Latest run value of a quality metric",
    ["application", "version", "metric"],
    registry=REGISTRY,
)
GATE_STATUS = Gauge(
    "evalbench_gate_passed",
    "1 if the latest comparison passed its quality gate, 0 if blocked",
    ["application", "candidate"],
    registry=REGISTRY,
)
REGRESSIONS = Counter(
    "evalbench_regressions_total", "Blocking regressions detected", ["application", "rule"], registry=REGISTRY
)
