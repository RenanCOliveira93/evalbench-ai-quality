"""Cost accounting.

Prices live in ``config/pricing.yaml`` (USD per one million tokens) because they change more
often than code. A model missing from the table gets ``cost_usd = None`` -- never a guess --
and the report counts those calls as ``cost_unknown`` so a cost gate cannot silently pass on
missing data.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from evalbench.adapters.providers.base import Usage


class ModelPrice(BaseModel):
    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)


class PriceTable(BaseModel):
    reviewed_on: str | None = None
    prices: dict[str, dict[str, ModelPrice]] = Field(default_factory=dict)
    free_providers: list[str] = Field(default_factory=lambda: ["ollama"])

    @classmethod
    def load(cls, path: Path) -> PriceTable:
        if not path.exists():
            return cls()
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})

    def cost(self, provider: str, model: str, usage: Usage) -> float | None:
        if provider in self.free_providers:
            return 0.0
        price = self.prices.get(provider, {}).get(model)
        if price is None:
            return None
        return round(
            usage.input_tokens / 1e6 * price.input_per_mtok
            + usage.output_tokens / 1e6 * price.output_per_mtok,
            8,
        )
