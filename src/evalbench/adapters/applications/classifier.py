"""Support-ticket intent classifier (LLM prompted to return a JSON label)."""

from __future__ import annotations

import json
from typing import ClassVar

from pydantic import Field

from evalbench.adapters.applications.base import AppConfig, AppContext, Application, AppOutput, provider_of
from evalbench.adapters.providers.base import ChatMessage, CompletionRequest
from evalbench.datasets.schema import TaskType
from evalbench.tracing import otel

LABELS = ("billing", "technical", "shipping", "account", "cancellation", "privacy", "other")

PROMPTS = {
    "cls-v1": 'Classify the support message. Labels: {labels}. Reply JSON {{"label": ...}}.',
    "cls-v2": (
        "You route Nexus Sight support messages (English or Portuguese). Choose exactly one label "
        "from {labels}. Refund or double charge -> billing; deleting recordings or personal data "
        '-> privacy; ending a plan -> cancellation. Reply JSON {{"label": ..., "confidence": 0-1}}.'
    ),
}


class ClassifierConfig(AppConfig):
    prompt_version: str = "cls-v1"
    labels: tuple[str, ...] = Field(LABELS)
    max_tokens: int = 50


class TicketClassifierApplication(Application):
    task_type: ClassVar[TaskType] = TaskType.CLASSIFIER
    config: ClassifierConfig

    async def run(self, case_input: str, ctx: AppContext) -> AppOutput:
        cfg = self.config
        template = PROMPTS.get(cfg.prompt_version, PROMPTS["cls-v1"])
        request = CompletionRequest(
            model=self.model_for(ctx),
            temperature=ctx.temperature,
            max_tokens=cfg.max_tokens,
            json_output=True,
            messages=[
                ChatMessage(role="system", content=template.format(labels=", ".join(cfg.labels))),
                ChatMessage(role="user", content=case_input),
            ],
            metadata={
                "task": "classify",
                "prompt_version": cfg.prompt_version,
                "text": case_input,
                "labels": [lbl for lbl in cfg.labels if lbl != "other"],
            },
        )
        response = await provider_of(ctx).complete(request)
        with otel.span("parse label", "parser"):
            try:
                data = json.loads(response.text)
                label = str(data["label"]).strip().lower()
                valid = label in cfg.labels
            except (ValueError, KeyError, TypeError):
                label, valid = "other", False
        return AppOutput(answer=response.text, label=label if valid else "other", format_valid=valid, steps=1)
