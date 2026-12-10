"""Model catalog: the economic and operational profile of each candidate model.

Prices in the default catalog are ILLUSTRATIVE placeholders chosen to show
realistic *ratios* between model tiers. Replace them with your negotiated rates
(see config/models.example.json) before drawing real conclusions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import IntEnum
from pathlib import Path


class DataClass(IntEnum):
    """Data classification, ordered by sensitivity."""
    PUBLIC = 0
    INTERNAL = 1
    CONFIDENTIAL = 2
    RESTRICTED = 3

    @classmethod
    def parse(cls, value: "str | int | DataClass") -> "DataClass":
        if isinstance(value, DataClass):
            return value
        if isinstance(value, int):
            return cls(value)
        return cls[value.upper()]


TASK_CATEGORIES = ("classification", "extraction", "summarization", "reasoning", "code")


@dataclass
class ModelSpec:
    id: str
    provider: str                     # adapter key: "mock", "openai", "anthropic", "bedrock", ...
    provider_model: str               # model name the provider API expects
    tier: str                         # frontier | balanced | efficient | open-weights
    input_per_mtok: float             # USD per 1M input tokens
    output_per_mtok: float            # USD per 1M output tokens
    cached_input_per_mtok: float = 0.0
    p50_latency_ms: float = 1000.0
    context_window: int = 128_000
    quality: dict[str, float] = field(default_factory=dict)   # task category -> 0..1
    max_data_class: DataClass = DataClass.INTERNAL            # highest class it is cleared for
    regions: list[str] = field(default_factory=lambda: ["us"])
    open_weights: bool = False

    def cost(self, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> float:
        """USD cost of one call. cached_input_tokens is the subset of input served from cache."""
        uncached = max(input_tokens - cached_input_tokens, 0)
        return (
            uncached * self.input_per_mtok
            + cached_input_tokens * self.cached_input_per_mtok
            + output_tokens * self.output_per_mtok
        ) / 1_000_000

    def quality_for(self, category: str) -> float:
        return self.quality.get(category, min(self.quality.values()) if self.quality else 0.5)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["max_data_class"] = self.max_data_class.name
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ModelSpec":
        d = dict(d)
        d["max_data_class"] = DataClass.parse(d.get("max_data_class", "INTERNAL"))
        return cls(**d)


class ModelCatalog:
    def __init__(self, models: list[ModelSpec]):
        self._models = {m.id: m for m in models}

    def __getitem__(self, model_id: str) -> ModelSpec:
        return self._models[model_id]

    def __iter__(self):
        return iter(self._models.values())

    def __len__(self):
        return len(self._models)

    def __contains__(self, model_id: str) -> bool:
        return model_id in self._models

    def ids(self) -> list[str]:
        return list(self._models)

    def cleared_for(self, data_class: DataClass) -> list[ModelSpec]:
        return [m for m in self if m.max_data_class >= data_class]

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelCatalog":
        data = json.loads(Path(path).read_text())
        return cls([ModelSpec.from_dict(m) for m in data["models"]])

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"models": [m.to_dict() for m in self]}, indent=2))


def default_catalog() -> ModelCatalog:
    """Four archetypal models spanning the cost/quality frontier (illustrative prices)."""
    return ModelCatalog([
        ModelSpec(
            id="frontier-xl", provider="mock", provider_model="frontier-xl", tier="frontier",
            input_per_mtok=15.0, output_per_mtok=75.0, cached_input_per_mtok=1.5,
            p50_latency_ms=2400, context_window=200_000,
            quality={"classification": 0.97, "extraction": 0.96, "summarization": 0.95,
                     "reasoning": 0.93, "code": 0.93},
            max_data_class=DataClass.RESTRICTED, regions=["us", "eu"],
        ),
        ModelSpec(
            id="frontier-l", provider="mock", provider_model="frontier-l", tier="balanced",
            input_per_mtok=3.0, output_per_mtok=15.0, cached_input_per_mtok=0.3,
            p50_latency_ms=1400, context_window=200_000,
            quality={"classification": 0.96, "extraction": 0.94, "summarization": 0.93,
                     "reasoning": 0.86, "code": 0.88},
            max_data_class=DataClass.CONFIDENTIAL, regions=["us", "eu"],
        ),
        ModelSpec(
            id="efficient-s", provider="mock", provider_model="efficient-s", tier="efficient",
            input_per_mtok=0.25, output_per_mtok=1.25, cached_input_per_mtok=0.03,
            p50_latency_ms=450, context_window=128_000,
            quality={"classification": 0.94, "extraction": 0.88, "summarization": 0.84,
                     "reasoning": 0.58, "code": 0.64},
            max_data_class=DataClass.INTERNAL, regions=["us"],
        ),
        ModelSpec(
            id="open-70b", provider="mock", provider_model="open-70b-selfhosted", tier="open-weights",
            input_per_mtok=0.60, output_per_mtok=0.80, cached_input_per_mtok=0.60,
            p50_latency_ms=900, context_window=64_000,
            quality={"classification": 0.93, "extraction": 0.87, "summarization": 0.83,
                     "reasoning": 0.70, "code": 0.74},
            max_data_class=DataClass.RESTRICTED, regions=["on-prem"], open_weights=True,
        ),
    ])
