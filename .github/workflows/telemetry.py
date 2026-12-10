"""Usage telemetry: the single, provider-neutral record every other domain builds on.

A UsageEvent is one billable step (an LLM call, a tool call, a retrieval). Events
share a trace_id when they belong to the same business task, which is what lets
us compute cost per *successful task* rather than cost per call.
"""
from __future__ import annotations

import gzip
import json
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Iterator


@dataclass
class UsageEvent:
    model_id: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float = 0.0
    cached_input_tokens: int = 0
    success: bool | None = None          # outcome of the *task* (set on the final step of a trace)
    attempt: int = 0                     # 0 = first try, >0 = retry
    step_type: str = "llm"               # llm | tool | retrieval | human
    human_intervention: bool = False
    app: str = "default"
    team: str = "default"
    use_case: str = "default"
    task_category: str = "general"
    data_class: str = "INTERNAL"
    policy_flags: list[str] = field(default_factory=list)
    business_value_usd: float = 0.0      # value realized when the task succeeded
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def day(self) -> str:
        return self.ts[:10]

    def to_dict(self) -> dict:
        return asdict(self)


class Ledger:
    """An in-memory, JSONL-persistable collection of usage events."""

    def __init__(self, events: Iterable[UsageEvent] | None = None):
        self.events: list[UsageEvent] = list(events or [])

    # -- collection protocol -------------------------------------------------
    def __iter__(self) -> Iterator[UsageEvent]:
        return iter(self.events)

    def __len__(self) -> int:
        return len(self.events)

    def append(self, event: UsageEvent) -> None:
        self.events.append(event)

    def extend(self, events: Iterable[UsageEvent]) -> None:
        self.events.extend(events)

    # -- querying -------------------------------------------------------------
    def filter(self, pred: Callable[[UsageEvent], bool] | None = None, **equals) -> "Ledger":
        out = self.events
        if equals:
            out = [e for e in out if all(getattr(e, k) == v for k, v in equals.items())]
        if pred:
            out = [e for e in out if pred(e)]
        return Ledger(out)

    def group_by(self, key: str | Callable[[UsageEvent], str]) -> dict[str, "Ledger"]:
        fn = key if callable(key) else (lambda e: getattr(e, key))
        groups: dict[str, list[UsageEvent]] = defaultdict(list)
        for e in self.events:
            groups[fn(e)].append(e)
        return {k: Ledger(v) for k, v in sorted(groups.items())}

    def traces(self) -> dict[str, list[UsageEvent]]:
        return {k: v.events for k, v in self.group_by("trace_id").items()}

    @property
    def total_cost(self) -> float:
        return sum(e.cost_usd for e in self.events)

    # -- persistence ----------------------------------------------------------
    @staticmethod
    def _open(path: str | Path, mode: str):
        return gzip.open(path, mode + "t") if str(path).endswith(".gz") else open(path, mode)

    def to_jsonl(self, path: str | Path) -> None:
        """Write events as JSON lines; a .gz suffix compresses."""
        with self._open(path, "w") as f:
            for e in self.events:
                f.write(json.dumps(e.to_dict()) + "\n")

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "Ledger":
        with cls._open(path, "r") as f:
            return cls(UsageEvent(**json.loads(line)) for line in f if line.strip())
