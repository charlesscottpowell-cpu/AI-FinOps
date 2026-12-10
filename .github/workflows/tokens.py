"""Provider-neutral token estimation.

Uses tiktoken when installed (closer to real BPE counts); otherwise falls back to
a ~4 characters-per-token heuristic, which is adequate for budgeting and
relative comparisons. Always prefer the provider's reported usage for billing.
"""
from __future__ import annotations

try:  # optional dependency
    import tiktoken  # type: ignore
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - depends on environment
    _ENC = None


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    return max(1, round(len(text) / 4))


def estimate_messages(messages: list[dict]) -> int:
    """Approximate chat-format overhead of ~4 tokens per message."""
    return sum(estimate_tokens(m.get("content", "")) + 4 for m in messages)
