"""Domain 3 - AI Architecture & Orchestration: the hidden cost of autonomous workflows.

Agents rarely cost what a single call costs. Each loop iteration re-sends the
growing conversation, tool outputs pile into context, retries and handoffs
multiply calls. This module (a) simulates agent architectures so you can compare
their cost profile before you build, (b) analyzes real traces, and (c) enforces
runtime guardrails (step, cost, retry and loop limits).
"""
from __future__ import annotations

import hashlib
import json
import random
import uuid
from collections import Counter
from dataclasses import dataclass, field

from ..catalog import ModelCatalog
from ..telemetry import Ledger, UsageEvent


# ---------------------------------------------------------------- guardrails --
class GuardTripped(RuntimeError):
    pass


@dataclass
class ExecutionGuard:
    """Attach one per agent run. Call `record_*` as the run progresses."""
    max_steps: int = 25
    max_cost_usd: float = 1.00
    max_retries_per_step: int = 2
    max_identical_tool_calls: int = 3
    steps: int = 0
    cost_usd: float = 0.0
    _tool_calls: Counter = field(default_factory=Counter)

    def record_llm(self, cost_usd: float) -> None:
        self.steps += 1
        self.cost_usd += cost_usd
        if self.steps > self.max_steps:
            raise GuardTripped(f"step limit {self.max_steps} exceeded")
        if self.cost_usd > self.max_cost_usd:
            raise GuardTripped(f"cost limit ${self.max_cost_usd:.2f} exceeded (${self.cost_usd:.4f})")

    def record_tool(self, name: str, args: dict) -> None:
        sig = hashlib.sha1(f"{name}:{json.dumps(args, sort_keys=True)}".encode()).hexdigest()
        self._tool_calls[sig] += 1
        if self._tool_calls[sig] > self.max_identical_tool_calls:
            raise GuardTripped(f"loop detected: {name}{args} called {self._tool_calls[sig]}x")

    def check_retry(self, attempt: int) -> None:
        if attempt > self.max_retries_per_step:
            raise GuardTripped(f"retry limit {self.max_retries_per_step} exceeded")


# ---------------------------------------------------------------- simulation --
@dataclass
class AgentDesign:
    name: str
    model_id: str                       # main reasoning model
    strategy: str = "full_history"      # full_history | sliding_summary | plan_execute
    executor_model_id: str | None = None  # plan_execute: cheaper model for steps
    system_tokens: int = 1_500
    task_tokens: int = 400
    step_output_tokens: int = 250
    tool_result_tokens: int = 1_200
    summary_tokens: int = 600           # sliding_summary: size of the rolling summary
    keep_last_turns: int = 2
    cache_system_prompt: bool = False
    step_failure_rate: float = 0.08     # chance a step must be retried
    handoffs: int = 0                   # multi-agent: each handoff re-briefs the next agent


def simulate_agent_run(catalog: ModelCatalog, design: AgentDesign, steps: int = 8,
                       seed: int = 0, use_case: str = "agent", team: str = "default") -> list[UsageEvent]:
    rng = random.Random(seed)
    trace_id = uuid.uuid4().hex[:12]
    events: list[UsageEvent] = []
    turns: list[int] = []     # token size of each completed turn (output + tool result)

    def call(model_id: str, inp: int, out: int, attempt: int, step_type: str = "llm", cached: int = 0):
        spec = catalog[model_id]
        events.append(UsageEvent(
            model_id=model_id, input_tokens=inp, output_tokens=out, cached_input_tokens=cached,
            cost_usd=spec.cost(inp, out, cached), latency_ms=spec.p50_latency_ms,
            attempt=attempt, step_type=step_type, use_case=use_case, team=team,
            task_category="reasoning", trace_id=trace_id))

    base = design.system_tokens + design.task_tokens
    cached = design.system_tokens if design.cache_system_prompt else 0

    if design.strategy == "plan_execute":
        call(design.model_id, base, design.step_output_tokens * 2, 0, cached=cached)     # plan once
        executor = design.executor_model_id or design.model_id
        for _ in range(steps):
            attempt = 0
            ctx = 400 + design.step_output_tokens + design.tool_result_tokens   # step brief + its own tool result
            call(executor, ctx, design.step_output_tokens, attempt)
            while rng.random() < design.step_failure_rate and attempt < 2:
                attempt += 1
                call(executor, ctx, design.step_output_tokens, attempt)
        call(design.model_id, base + steps * design.step_output_tokens, design.step_output_tokens, 0, cached=cached)
    else:
        for i in range(steps):
            if design.strategy == "sliding_summary" and len(turns) > design.keep_last_turns:
                history = design.summary_tokens + sum(turns[-design.keep_last_turns:])
            else:
                history = sum(turns)
            inp = base + history
            attempt = 0
            call(design.model_id, inp, design.step_output_tokens, attempt, cached=cached)
            while rng.random() < design.step_failure_rate and attempt < 2:
                attempt += 1
                call(design.model_id, inp, design.step_output_tokens, attempt, cached=cached)
            turns.append(design.step_output_tokens + design.tool_result_tokens)
            if design.strategy == "sliding_summary" and len(turns) > design.keep_last_turns:
                # summarization itself costs a (cheap) call
                call(design.model_id, design.summary_tokens + turns[-1], design.summary_tokens // 3, 0)

    for _ in range(design.handoffs):
        call(design.model_id, base + design.summary_tokens * 2, design.step_output_tokens, 0)

    events[-1].success = True
    return events


# ------------------------------------------------------------------ analysis --
@dataclass
class TraceAnalysis:
    trace_id: str
    calls: int
    retries: int
    cost_usd: float
    input_tokens: int
    output_tokens: int
    retry_cost_share: float
    max_context_tokens: int
    context_growth_ratio: float          # last call input / first call input
    cost_by_model: dict[str, float]


def analyze_trace(events: list[UsageEvent]) -> TraceAnalysis:
    llm = [e for e in events if e.step_type == "llm"]
    cost = sum(e.cost_usd for e in events)
    by_model: dict[str, float] = {}
    for e in events:
        by_model[e.model_id] = by_model.get(e.model_id, 0.0) + e.cost_usd
    first = llm[0].input_tokens if llm else 1
    return TraceAnalysis(
        trace_id=events[0].trace_id if events else "",
        calls=len(llm), retries=sum(1 for e in llm if e.attempt > 0), cost_usd=cost,
        input_tokens=sum(e.input_tokens for e in llm), output_tokens=sum(e.output_tokens for e in llm),
        retry_cost_share=sum(e.cost_usd for e in llm if e.attempt > 0) / cost if cost else 0.0,
        max_context_tokens=max((e.input_tokens for e in llm), default=0),
        context_growth_ratio=max((e.input_tokens for e in llm), default=0) / max(first, 1),
        cost_by_model=by_model)


def compare_designs(catalog: ModelCatalog, designs: list[AgentDesign], steps: int = 8,
                    runs: int = 50, seed: int = 0) -> list[dict]:
    rows = []
    for d in designs:
        analyses = [analyze_trace(simulate_agent_run(catalog, d, steps, seed=seed + i)) for i in range(runs)]
        rows.append({
            "design": d.name,
            "avg_cost_usd": sum(a.cost_usd for a in analyses) / runs,
            "avg_calls": sum(a.calls for a in analyses) / runs,
            "avg_input_tokens": sum(a.input_tokens for a in analyses) / runs,
            "max_context_tokens": max(a.max_context_tokens for a in analyses),
            "retry_cost_share": sum(a.retry_cost_share for a in analyses) / runs,
        })
    return rows


def trace_hotspots(ledger: Ledger, top: int = 5) -> list[TraceAnalysis]:
    """Most expensive traces - the first place to look for runaway agents."""
    analyses = [analyze_trace(evs) for evs in ledger.traces().values()]
    return sorted(analyses, key=lambda a: -a.cost_usd)[:top]
