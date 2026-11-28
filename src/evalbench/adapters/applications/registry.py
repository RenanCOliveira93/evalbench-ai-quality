"""Application catalog: ``config/apps.yaml`` maps ``name@version`` to an adapter + config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from evalbench.adapters.applications.base import AppConfig, Application
from evalbench.adapters.applications.classifier import ClassifierConfig, TicketClassifierApplication
from evalbench.adapters.applications.http_app import HttpAppConfig, HttpApplication
from evalbench.adapters.applications.rag_faq import RagConfig, RagFaqApplication
from evalbench.adapters.applications.tool_agent import AgentConfig, ToolAgentApplication
from evalbench.errors import ConfigurationError

ADAPTERS: dict[str, tuple[type[Application], type[AppConfig]]] = {
    "rag_faq": (RagFaqApplication, RagConfig),
    "tool_agent": (ToolAgentApplication, AgentConfig),
    "classifier": (TicketClassifierApplication, ClassifierConfig),
    "http": (HttpApplication, HttpAppConfig),
}


class AppEntry(BaseModel):
    adapter: str
    dataset: str = Field(description="Default dataset ref evaluated with this application.")
    baseline: str = Field(description="Version currently in production.")
    description: str = ""
    versions: dict[str, dict[str, Any]]


class AppCatalog(BaseModel):
    applications: dict[str, AppEntry]

    @classmethod
    def load(cls, path: Path) -> AppCatalog:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    def entry(self, name: str) -> AppEntry:
        if name not in self.applications:
            raise ConfigurationError(f"unknown application {name!r}; known: {sorted(self.applications)}")
        return self.applications[name]

    def build(
        self, name: str, version: str, *, overrides: dict[str, Any] | None = None, **defaults: Any
    ) -> Application:
        """Instantiate ``name@version``. ``defaults`` fill keys the version omits (e.g. ``top_k``)."""
        entry = self.entry(name)
        if version not in entry.versions:
            raise ConfigurationError(f"{name} has no version {version!r}; known: {sorted(entry.versions)}")
        app_cls, cfg_cls = ADAPTERS[entry.adapter]
        values = {k: v for k, v in defaults.items() if k in cfg_cls.model_fields and v is not None}
        values.update(entry.versions[version])
        values.update(overrides or {})
        return app_cls(name, version, cfg_cls.model_validate(values))
