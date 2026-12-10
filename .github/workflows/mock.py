"""Deterministic simulated provider, so the whole framework runs offline.

The mock answers correctly with probability driven by the model's quality score
for the task category, degraded by task difficulty and poor context. Benchmarks
pass the expected answer as metadata["oracle"] so the mock can "be right";
real providers ignore that key.
"""
from __future__ import annotations

import hashlib
import math
import random

from ..catalog import ModelSpec
from ..tokens import estimate_messages
from .base import CompletionResult, Provider


class MockProvider(Provider):
    name = "mock"

    def __init__(self, seed: int = 7, timeout_rate: float = 0.01):
        self.seed = seed
        self.timeout_rate = timeout_rate
        self._calls = 0

    def _rng(self, model: ModelSpec, messages: list[dict], metadata: dict) -> random.Random:
        self._calls += 1
        key = f"{self.seed}|{model.id}|{metadata.get('attempt', 0)}|{metadata.get('trial', 0)}|{self._calls}|" \
              f"{messages[-1].get('content', '')[:200] if messages else ''}"
        return random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))

    def success_probability(self, model: ModelSpec, metadata: dict) -> float:
        category = metadata.get("category", "classification")
        difficulty = float(metadata.get("difficulty", 0.0))          # 0 easy .. 1 very hard
        context_quality = float(metadata.get("context_quality", 1.0))  # 0 noisy .. 1 clean
        q = model.quality_for(category)
        # Harder tasks widen the gap between strong and weak models.
        p = q ** (1 + 3 * difficulty)
        p *= 0.75 + 0.25 * context_quality
        return max(0.0, min(1.0, p))

    def complete(self, model, messages, max_tokens=1024, metadata=None) -> CompletionResult:
        metadata = metadata or {}
        rng = self._rng(model, messages, metadata)
        input_tokens = estimate_messages(messages)
        cached = int(metadata.get("cached_prefix_tokens", 0))
        cached = min(cached, input_tokens)
        latency = model.p50_latency_ms * math.exp(rng.gauss(0, 0.35)) + input_tokens * 0.02

        if rng.random() < self.timeout_rate:
            return CompletionResult("", input_tokens, 0, latency * 3, cached, finish_reason="timeout")

        expected_out = int(metadata.get("expected_output_tokens", 120))
        # Stronger models tend to be slightly more verbose; clip at max_tokens.
        verbosity = 1.0 + 0.15 * (model.output_per_mtok > 10)
        output_tokens = max(1, int(expected_out * verbosity * math.exp(rng.gauss(0, 0.25))))
        finish = "stop"
        if output_tokens > max_tokens:
            output_tokens, finish = max_tokens, "length"

        oracle = metadata.get("oracle")
        correct = rng.random() < self.success_probability(model, metadata) and finish == "stop"
        if oracle is not None:
            text = str(oracle) if correct else "I am not certain; best guess: UNKNOWN"
        else:
            text = f"[{model.id}] simulated response ({output_tokens} tokens)"
        return CompletionResult(text, input_tokens, output_tokens, latency, cached, finish,
                                raw={"simulated": True, "p_success": self.success_probability(model, metadata)})
