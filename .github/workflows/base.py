"""Provider interface. Every adapter returns the same normalized CompletionResult."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..catalog import ModelSpec


@dataclass
class CompletionResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cached_input_tokens: int = 0
    finish_reason: str = "stop"          # stop | length | error | timeout
    raw: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.finish_reason in ("stop", "length")


class Provider(ABC):
    name: str = "base"

    @abstractmethod
    def complete(
        self,
        model: ModelSpec,
        messages: list[dict],
        max_tokens: int = 1024,
        metadata: dict | None = None,
    ) -> CompletionResult:
        """Run one chat completion. `metadata` is free-form and may be ignored."""


class ProviderError(RuntimeError):
    pass
