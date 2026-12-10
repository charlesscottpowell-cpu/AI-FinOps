"""Thin adapters for real providers. SDKs are imported lazily, so they are only
required if you actually switch a catalog entry to that provider.

    pip install openai        # OpenAI or any OpenAI-compatible endpoint (vLLM, Azure, etc.)
    pip install anthropic     # Anthropic
    pip install boto3         # Amazon Bedrock (Converse API)

Each adapter normalizes usage into CompletionResult so cost accounting stays
provider-neutral. Billing truth is always the provider's reported usage.
"""
from __future__ import annotations

import os
import time

from ..catalog import ModelSpec
from .base import CompletionResult, Provider, ProviderError


def _split_system(messages: list[dict]) -> tuple[str, list[dict]]:
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    return system, [m for m in messages if m["role"] != "system"]


class OpenAIProvider(Provider):
    """Works with OpenAI and OpenAI-compatible servers (set base_url)."""
    name = "openai"

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        try:
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover
            raise ProviderError("pip install openai to use OpenAIProvider") from e
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"), base_url=base_url)

    def complete(self, model: ModelSpec, messages, max_tokens=1024, metadata=None):
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(
            model=model.provider_model, messages=messages, max_tokens=max_tokens)
        u = r.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        return CompletionResult(
            text=r.choices[0].message.content or "",
            input_tokens=u.prompt_tokens, output_tokens=u.completion_tokens,
            cached_input_tokens=cached, latency_ms=(time.perf_counter() - t0) * 1000,
            finish_reason=r.choices[0].finish_reason or "stop")


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(self, api_key: str | None = None):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover
            raise ProviderError("pip install anthropic to use AnthropicProvider") from e
        self.client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))

    def complete(self, model: ModelSpec, messages, max_tokens=1024, metadata=None):
        system, msgs = _split_system(messages)
        t0 = time.perf_counter()
        kwargs = {"system": system} if system else {}
        r = self.client.messages.create(model=model.provider_model, max_tokens=max_tokens,
                                        messages=msgs, **kwargs)
        u = r.usage
        cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        stop = {"end_turn": "stop", "max_tokens": "length"}.get(r.stop_reason, "stop")
        return CompletionResult(
            text=text, input_tokens=u.input_tokens + cache_read + cache_write,
            output_tokens=u.output_tokens, cached_input_tokens=cache_read,
            latency_ms=(time.perf_counter() - t0) * 1000, finish_reason=stop)


class BedrockProvider(Provider):
    name = "bedrock"

    def __init__(self, region: str | None = None):
        try:
            import boto3
        except ImportError as e:  # pragma: no cover
            raise ProviderError("pip install boto3 to use BedrockProvider") from e
        self.client = boto3.client("bedrock-runtime", region_name=region or os.getenv("AWS_REGION"))

    def complete(self, model: ModelSpec, messages, max_tokens=1024, metadata=None):
        system, msgs = _split_system(messages)
        t0 = time.perf_counter()
        kwargs = {"system": [{"text": system}]} if system else {}
        r = self.client.converse(
            modelId=model.provider_model,
            messages=[{"role": m["role"], "content": [{"text": m["content"]}]} for m in msgs],
            inferenceConfig={"maxTokens": max_tokens}, **kwargs)
        u = r["usage"]
        text = "".join(c.get("text", "") for c in r["output"]["message"]["content"])
        stop = "length" if r.get("stopReason") == "max_tokens" else "stop"
        return CompletionResult(
            text=text, input_tokens=u["inputTokens"], output_tokens=u["outputTokens"],
            cached_input_tokens=u.get("cacheReadInputTokens", 0),
            latency_ms=(time.perf_counter() - t0) * 1000, finish_reason=stop)
