"""Synthetic enterprise telemetry so every component can be demoed offline.

Five use cases with deliberately different economics, each hiding one
optimization opportunity the controller should find:

  support-triage      over-qualified model on an easy classification task   -> routing
  contract-extraction bloated, noisy retrieval context                      -> context
  kb-assistant        large static system prompt never cached               -> caching
  code-review-agent   agent loop re-sending full history, retry-heavy       -> architecture
  sales-email-drafts  unbounded output length, PII in prompts               -> token caps / governance
"""
from __future__ import annotations

import math
import random
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from .catalog import ModelCatalog, default_catalog
from .telemetry import Ledger, UsageEvent


@dataclass
class UseCaseProfile:
    name: str
    team: str
    category: str
    model_id: str
    data_class: str
    tasks_per_day: int
    input_tokens: int
    output_tokens: int
    difficulty: float = 0.0
    context_quality: float = 1.0
    cacheable_prefix_tokens: int = 0
    cache_enabled: bool = False
    agent_steps: int = 1                 # >1 = agentic loop with growing context
    step_growth_tokens: int = 0
    max_retries: int = 1
    value_per_success_usd: float = 0.0
    pii_rate: float = 0.0
    output_sigma: float = 0.25


USE_CASES = [
    UseCaseProfile("support-triage", "customer-ops", "classification", "frontier-l", "INTERNAL",
                   tasks_per_day=2_000, input_tokens=900, output_tokens=40, difficulty=0.05,
                   value_per_success_usd=0.60),
    UseCaseProfile("contract-extraction", "legal", "extraction", "frontier-xl", "CONFIDENTIAL",
                   tasks_per_day=150, input_tokens=14_000, output_tokens=600, difficulty=0.25,
                   context_quality=0.55, value_per_success_usd=9.00),
    UseCaseProfile("kb-assistant", "it-services", "summarization", "frontier-l", "INTERNAL",
                   tasks_per_day=1_200, input_tokens=5_200, output_tokens=350, difficulty=0.15,
                   cacheable_prefix_tokens=3_000, value_per_success_usd=1.50),
    UseCaseProfile("code-review-agent", "engineering", "code", "frontier-xl", "CONFIDENTIAL",
                   tasks_per_day=90, input_tokens=4_000, output_tokens=500, difficulty=0.35,
                   agent_steps=6, step_growth_tokens=1_800, max_retries=2, value_per_success_usd=12.00),
    UseCaseProfile("sales-email-drafts", "sales", "summarization", "frontier-l", "INTERNAL",
                   tasks_per_day=600, input_tokens=1_200, output_tokens=700, difficulty=0.05,
                   value_per_success_usd=1.20, pii_rate=0.12, output_sigma=0.6),
]


def p_success(catalog: ModelCatalog, uc: UseCaseProfile, model_id: str | None = None,
              context_quality: float | None = None) -> float:
    q = catalog[model_id or uc.model_id].quality_for(uc.category)
    cq = uc.context_quality if context_quality is None else context_quality
    return max(0.0, min(1.0, q ** (1 + 3 * uc.difficulty) * (0.75 + 0.25 * cq)))


def simulate_task(catalog: ModelCatalog, uc: UseCaseProfile, ts: datetime, rng: random.Random,
                  model_id: str | None = None, input_tokens: int | None = None,
                  context_quality: float | None = None, cache_enabled: bool | None = None,
                  max_output_tokens: int | None = None, agent_steps: int | None = None) -> list[UsageEvent]:
    """One business task -> its UsageEvents. Overrides let the controller replay 'what-ifs'."""
    model_id = model_id or uc.model_id
    spec = catalog[model_id]
    base_in = input_tokens if input_tokens is not None else uc.input_tokens
    cache = uc.cache_enabled if cache_enabled is None else cache_enabled
    steps = agent_steps or uc.agent_steps
    p = p_success(catalog, uc, model_id, context_quality)
    trace = uuid.uuid4().hex[:12]
    flags = ["pii:EMAIL"] if rng.random() < uc.pii_rate else []
    events: list[UsageEvent] = []
    succeeded = False

    for attempt in range(uc.max_retries + 1):
        history = 0
        for step in range(steps):
            inp = int(base_in * math.exp(rng.gauss(0, 0.15))) + history
            out = max(5, int(uc.output_tokens * math.exp(rng.gauss(0, uc.output_sigma))))
            if max_output_tokens:
                out = min(out, max_output_tokens)
            cached = min(uc.cacheable_prefix_tokens, inp) if cache else 0
            events.append(UsageEvent(
                model_id=model_id, input_tokens=inp, output_tokens=out, cached_input_tokens=cached,
                cost_usd=spec.cost(inp, out, cached),
                latency_ms=spec.p50_latency_ms * math.exp(rng.gauss(0, 0.35)) + inp * 0.02,
                attempt=attempt, app=uc.name, team=uc.team, use_case=uc.name,
                task_category=uc.category, data_class=uc.data_class, policy_flags=list(flags),
                trace_id=trace, ts=ts.isoformat()))
            history += uc.step_growth_tokens
        # a step-limited agent loses quality when steps are cut
        p_eff = p * (min(1.0, steps / uc.agent_steps) ** 0.5 if steps < uc.agent_steps else 1.0)
        if rng.random() < p_eff:
            succeeded = True
            break

    last = events[-1]
    last.success = succeeded
    if succeeded:
        last.business_value_usd = uc.value_per_success_usd
    else:
        events.append(UsageEvent(model_id="human", input_tokens=0, output_tokens=0, cost_usd=0.0,
                                 step_type="human", human_intervention=True,
                                 app=uc.name, team=uc.team, use_case=uc.name, task_category=uc.category,
                                 data_class=uc.data_class, trace_id=trace, ts=ts.isoformat()))
        # Task completed by a human: the AI spend on it is waste and the trace counts as an
        # AI failure. Value from the human's work is not attributed to the AI system.
    return events


def simulate_ledger(days: int = 30, end: date = date(2026, 12, 10), seed: int = 42,
                    catalog: ModelCatalog | None = None, use_cases: list[UseCaseProfile] | None = None,
                    growth_per_day: float = 0.01, incident_day: int | None = 22) -> Ledger:
    catalog = catalog or default_catalog()
    use_cases = use_cases or USE_CASES
    rng = random.Random(seed)
    ledger = Ledger()
    start = end - timedelta(days=days - 1)
    for d in range(days):
        day = start + timedelta(days=d)
        weekday_factor = 0.35 if day.weekday() >= 5 else 1.0
        for uc in use_cases:
            n = int(uc.tasks_per_day * weekday_factor * (1 + growth_per_day) ** d * rng.uniform(0.9, 1.1))
            for _ in range(n):
                ts = datetime(day.year, day.month, day.day, rng.randint(7, 19), rng.randint(0, 59),
                              tzinfo=timezone.utc)
                ledger.extend(simulate_task(catalog, uc, ts, rng))
        if incident_day is not None and d == incident_day:
            # a runaway agent: one task loops 60 steps on the frontier model
            ts = datetime(day.year, day.month, day.day, 14, 0, tzinfo=timezone.utc)
            uc = next(u for u in use_cases if u.name == "code-review-agent")
            ledger.extend(simulate_task(catalog, uc, ts, rng, agent_steps=60))
    return ledger
