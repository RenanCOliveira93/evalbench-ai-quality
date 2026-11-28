"""Regression alerts.

Three channels, from passive to active:

1. ``evalbench_gate_passed`` / ``evalbench_regressions_total`` Prometheus series -> alert
   rules in ``infra/prometheus/alerts.yml`` (fires in Grafana/Alertmanager);
2. a structured log line (always);
3. an HTTP webhook (``EVALBENCH_ALERT_WEBHOOK_URL``) with a Slack-compatible ``text`` field
   plus the machine-readable payload -- works with Slack, Teams via a relay, or any receiver.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

import httpx
from pydantic import BaseModel

from evalbench.tracing import prometheus as prom

log = logging.getLogger("evalbench.alerts")


class RegressionAlert(BaseModel):
    application: str
    baseline_version: str
    candidate_version: str
    decision: str
    reasons: list[str]
    report_id: str
    regressed_metrics: list[str]

    def text(self) -> str:
        head = (
            f":rotating_light: EvalBench {self.decision.upper()} -- {self.application} "
            f"{self.baseline_version} -> {self.candidate_version}"
        )
        return "\n".join([head, *[f"- {r}" for r in self.reasons[:10]], f"report: {self.report_id}"])


class AlertSink(Protocol):
    async def send(self, alert: RegressionAlert) -> None: ...


class LogAlertSink:
    async def send(self, alert: RegressionAlert) -> None:
        log.warning("regression alert: %s", alert.model_dump_json())


class WebhookAlertSink:
    def __init__(self, url: str, client: httpx.AsyncClient | None = None) -> None:
        self.url = url
        self._client = client or httpx.AsyncClient(timeout=10.0)

    async def send(self, alert: RegressionAlert) -> None:
        payload: dict[str, Any] = {"text": alert.text(), "evalbench": alert.model_dump()}
        try:
            response = await self._client.post(self.url, json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:  # alerting must never break the pipeline
            log.error("alert webhook failed: %r", exc)


class AlertManager:
    def __init__(self, sinks: list[AlertSink]) -> None:
        self.sinks = sinks

    async def notify(self, alert: RegressionAlert, *, blocking_rules: list[str]) -> None:
        prom.GATE_STATUS.labels(alert.application, alert.candidate_version).set(
            0 if alert.decision == "block" else 1
        )
        for rule in blocking_rules:
            prom.REGRESSIONS.labels(alert.application, rule).inc()
        if alert.decision == "pass" and not alert.regressed_metrics:
            return
        for sink in self.sinks:
            await sink.send(alert)


def build_alert_manager(webhook_url: str | None) -> AlertManager:
    sinks: list[AlertSink] = [LogAlertSink()]
    if webhook_url:
        sinks.append(WebhookAlertSink(webhook_url))
    return AlertManager(sinks)
