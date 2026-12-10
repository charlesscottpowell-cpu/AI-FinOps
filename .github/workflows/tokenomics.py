"""Domain 2 - Tokenomics & AI FinOps: measure the true cost of intelligence.

Raw token spend tells you what you paid. Unit economics tell you what you got:
cost per successful task, waste on failed work, retry overhead, cache leverage,
and value returned per dollar.
"""
from __future__ import annotations

import calendar
import statistics
from dataclasses import dataclass, asdict
from datetime import date

from ..telemetry import Ledger


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round(q * (len(s) - 1))))
    return s[idx]


@dataclass
class UnitEconomics:
    group: str
    spend_usd: float
    llm_calls: int
    tasks: int
    successful_tasks: int
    success_rate: float
    cost_per_call: float
    cost_per_task: float
    cost_per_successful_task: float
    tokens_per_successful_task: float
    output_input_ratio: float
    cache_hit_rate: float
    retry_spend_share: float
    failed_task_spend_usd: float
    human_intervention_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    value_usd: float
    value_to_cost: float

    def to_dict(self) -> dict:
        return asdict(self)


def unit_economics(ledger: Ledger, group: str = "all") -> UnitEconomics:
    events = list(ledger)
    spend = sum(e.cost_usd for e in events)
    llm = [e for e in events if e.step_type == "llm"]
    traces = ledger.traces()
    outcomes = {tid: any(e.success for e in evs) for tid, evs in traces.items()
                if any(e.success is not None for e in evs)}
    n_tasks = len(outcomes)
    n_ok = sum(outcomes.values())
    failed_spend = sum(e.cost_usd for tid, evs in traces.items() if tid in outcomes and not outcomes[tid] for e in evs)
    ok_tokens = sum(e.total_tokens for tid, evs in traces.items() if outcomes.get(tid) for e in evs)
    inp = sum(e.input_tokens for e in llm)
    out = sum(e.output_tokens for e in llm)
    cached = sum(e.cached_input_tokens for e in llm)
    retry_spend = sum(e.cost_usd for e in events if e.attempt > 0)
    human = sum(1 for evs in traces.values() if any(e.human_intervention for e in evs))
    lat = [e.latency_ms for e in llm]
    value = sum(e.business_value_usd for e in events)
    return UnitEconomics(
        group=group, spend_usd=spend, llm_calls=len(llm), tasks=n_tasks, successful_tasks=n_ok,
        success_rate=n_ok / n_tasks if n_tasks else 0.0,
        cost_per_call=spend / len(llm) if llm else 0.0,
        cost_per_task=spend / n_tasks if n_tasks else 0.0,
        cost_per_successful_task=spend / n_ok if n_ok else float("inf"),
        tokens_per_successful_task=ok_tokens / n_ok if n_ok else 0.0,
        output_input_ratio=out / inp if inp else 0.0,
        cache_hit_rate=cached / inp if inp else 0.0,
        retry_spend_share=retry_spend / spend if spend else 0.0,
        failed_task_spend_usd=failed_spend,
        human_intervention_rate=human / n_tasks if n_tasks else 0.0,
        p50_latency_ms=statistics.median(lat) if lat else 0.0,
        p95_latency_ms=_pct(lat, 0.95),
        value_usd=value, value_to_cost=value / spend if spend else 0.0,
    )


def unit_economics_by(ledger: Ledger, key: str) -> list[UnitEconomics]:
    return [unit_economics(sub, name) for name, sub in ledger.group_by(key).items()]


def daily_spend(ledger: Ledger, by: str | None = None) -> dict[str, dict[str, float]]:
    """{day: {series: usd}} for trend charts."""
    out: dict[str, dict[str, float]] = {}
    for e in ledger:
        series = getattr(e, by) if by else "total"
        out.setdefault(e.day, {}).setdefault(series, 0.0)
        out[e.day][series] += e.cost_usd
    return dict(sorted(out.items()))


@dataclass
class BudgetStatus:
    scope: str
    budget_usd: float
    spent_usd: float
    forecast_usd: float
    utilization: float
    forecast_utilization: float
    status: str           # ok | watch | at_risk | over


class BudgetTracker:
    """Month-to-date burn with a forecast that blends average and recent run-rate."""

    def __init__(self, budgets: dict[str, float], key: str = "team", watch_at: float = 0.8):
        self.budgets, self.key, self.watch_at = budgets, key, watch_at

    def status(self, ledger: Ledger, as_of: date, recent_days: int = 7) -> list[BudgetStatus]:
        days_in_month = calendar.monthrange(as_of.year, as_of.month)[1]
        month_prefix = as_of.strftime("%Y-%m")
        mtd = ledger.filter(lambda e: e.day.startswith(month_prefix) and e.day <= as_of.isoformat())
        out = []
        for scope, budget in self.budgets.items():
            sub = mtd.filter(**{self.key: scope}) if scope != "*" else mtd
            spent = sub.total_cost
            per_day = daily_spend(sub)
            vals = [v["total"] for v in per_day.values()]
            elapsed = as_of.day
            avg = spent / elapsed if elapsed else 0.0
            recent = statistics.mean(vals[-recent_days:]) if vals else 0.0
            rate = 0.5 * avg + 0.5 * recent
            forecast = spent + rate * (days_in_month - elapsed)
            fu = forecast / budget if budget else 0.0
            status = ("over" if spent > budget else "at_risk" if fu > 1.0
                      else "watch" if fu > self.watch_at else "ok")
            out.append(BudgetStatus(scope, budget, spent, forecast, spent / budget if budget else 0.0, fu, status))
        return out
