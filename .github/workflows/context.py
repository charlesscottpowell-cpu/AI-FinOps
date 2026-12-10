"""Domain 4 - Data Services & Context Engineering: feed the model the right
information, and only that.

Every irrelevant, duplicated or stale chunk is paid for on every call. This
module provides a small lexical retriever, a context packer that dedupes,
filters and fits chunks to a token budget by relevance-per-token, and a report
that prices the difference.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from ..catalog import DataClass, ModelSpec
from ..tokens import estimate_tokens

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("the a an and or of to in on for is are was were be by with as at from that this it its".split())


def _stem(t: str) -> str:
    """Tiny suffix stripper so 'refunds'/'refunded' match 'refund'. Use a real analyzer in production."""
    for suf in ("ing", "ed", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def _terms(text: str) -> list[str]:
    return [_stem(t) for t in _WORD.findall(text.lower()) if t not in _STOP]


@dataclass
class Chunk:
    id: str
    text: str
    source: str = ""
    data_class: DataClass = DataClass.INTERNAL
    age_days: float = 0.0
    score: float = 0.0
    tokens: int = field(init=False)

    def __post_init__(self):
        self.tokens = estimate_tokens(self.text)


class BM25Retriever:
    """Dependency-free BM25. Replace with your vector / hybrid search in production."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [Counter(_terms(c.text)) for c in chunks]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / len(self.lens) if self.lens else 1
        df = Counter(t for d in self.docs for t in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 20) -> list[Chunk]:
        q = _terms(query)
        scored = []
        for c, d, ln in zip(self.chunks, self.docs, self.lens):
            s = sum(self.idf.get(t, 0) * d[t] * (self.k1 + 1) /
                    (d[t] + self.k1 * (1 - self.b + self.b * ln / self.avg)) for t in q if t in d)
            if s > 0:
                scored.append(Chunk(c.id, c.text, c.source, c.data_class, c.age_days, s))
        return sorted(scored, key=lambda c: -c.score)[:k]


def _shingles(text: str, n: int = 5) -> set[str]:
    t = _terms(text)
    return {" ".join(t[i:i + n]) for i in range(max(1, len(t) - n + 1))}


def jaccard(a: str, b: str) -> float:
    sa, sb = _shingles(a), _shingles(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


@dataclass
class PackResult:
    chunks: list[Chunk]
    tokens_in: int
    tokens_out: int
    dropped: dict[str, int]     # reason -> count

    @property
    def reduction(self) -> float:
        return 1 - self.tokens_out / self.tokens_in if self.tokens_in else 0.0

    def as_text(self) -> str:
        return "\n\n".join(f"[{c.source or c.id}] {c.text}" for c in self.chunks)


@dataclass
class ContextPacker:
    token_budget: int = 3_000
    min_relative_score: float = 0.25     # drop chunks scoring < 25% of the best
    dedupe_threshold: float = 0.6        # jaccard similarity on 5-gram shingles
    max_age_days: float | None = None
    max_data_class: DataClass = DataClass.RESTRICTED
    freshness_half_life_days: float | None = None

    def pack(self, candidates: list[Chunk]) -> PackResult:
        dropped: Counter = Counter()
        tokens_in = sum(c.tokens for c in candidates)
        if not candidates:
            return PackResult([], 0, 0, {})
        best = max(c.score for c in candidates) or 1.0
        pool: list[Chunk] = []
        for c in sorted(candidates, key=lambda c: -c.score):
            if c.data_class > self.max_data_class:
                dropped["classification"] += 1
                continue
            if self.max_age_days is not None and c.age_days > self.max_age_days:
                dropped["stale"] += 1
                continue
            if c.score < self.min_relative_score * best:
                dropped["low_relevance"] += 1
                continue
            if any(jaccard(c.text, p.text) >= self.dedupe_threshold for p in pool):
                dropped["duplicate"] += 1
                continue
            pool.append(c)

        def value(c: Chunk) -> float:
            s = c.score
            if self.freshness_half_life_days:
                s *= 0.5 ** (c.age_days / self.freshness_half_life_days)
            return s / max(c.tokens, 1)          # relevance per token

        chosen, used = [], 0
        for c in sorted(pool, key=value, reverse=True):
            if used + c.tokens <= self.token_budget:
                chosen.append(c)
                used += c.tokens
            else:
                dropped["over_budget"] += 1
        chosen.sort(key=lambda c: -c.score)      # present most relevant first
        return PackResult(chosen, tokens_in, used, dict(dropped))


def context_savings(model: ModelSpec, tokens_before: int, tokens_after: int,
                    calls_per_month: int) -> dict:
    """Monthly input-token savings from tighter context (input price only)."""
    per_call = (tokens_before - tokens_after) * model.input_per_mtok / 1_000_000
    return {"tokens_saved_per_call": tokens_before - tokens_after,
            "usd_saved_per_call": per_call,
            "usd_saved_per_month": per_call * calls_per_month}


def context_precision(used: list[Chunk], relevant_ids: set[str]) -> float:
    """Share of context tokens that were actually relevant (needs labeled data)."""
    total = sum(c.tokens for c in used)
    good = sum(c.tokens for c in used if c.id in relevant_ids)
    return good / total if total else 0.0
