"""Episode 8 - The Enterprise AI FinOps Operating Model.

Moves from cost visibility to continuous optimization:

    INFORM  -> allocate & show unit economics       (tokenomics, dashboard)
    OPTIMIZE-> find & evaluate opportunities        (benchmark, controller)
    OPERATE -> govern, approve, apply, monitor      (governance, controller)

This module scores capability maturity across the six domains and produces a
KPI scorecard against targets, so the program can be run as a recurring cadence.
"""
from __future__ import annotations

from dataclasses import dataclass

LEVELS = ("crawl", "walk", "run")

CAPABILITIES: dict[str, list[tuple[str, str]]] = {
    "Frontier Model Economics": [
        ("crawl", "A model catalog with prices and data clearances exists"),
        ("walk", "Models are benchmarked on our own tasks, incl. cost per successful task"),
        ("run", "Routing is policy-driven and re-evaluated when models or prices change"),
    ],
    "Tokenomics & AI FinOps": [
        ("crawl", "AI spend is attributed to teams and use cases"),
        ("walk", "Unit economics (cost per successful task, waste, cache rate) are reported"),
        ("run", "Budgets with forecasts and anomaly alerts drive action weekly"),
    ],
    "AI Architecture & Orchestration": [
        ("crawl", "Agent/workflow calls share trace IDs"),
        ("walk", "Step, cost, retry and loop guardrails are enforced at runtime"),
        ("run", "Architectures are compared on cost/quality before launch"),
    ],
    "Data Services & Context Engineering": [
        ("crawl", "Retrieval context size per call is measured"),
        ("walk", "Context is deduped, filtered and fit to token budgets"),
        ("run", "Context precision is evaluated and tuned against quality"),
    ],
    "AI Governance & Risk": [
        ("crawl", "Data classification and approved-model lists exist"),
        ("walk", "Policies (PII, clearance, budgets) are enforced at a gateway with audit"),
        ("run", "Changes go through approval boundaries with automated rollback"),
    ],
    "AI Project Economics & Value Realization": [
        ("crawl", "Each AI project has a cost estimate"),
        ("walk", "Business cases model lifecycle cost, adoption and benefits"),
        ("run", "Realized value is measured in production and gates funding"),
    ],
}


def assess_maturity(answers: dict[str, list[bool]]) -> dict[str, dict]:
    """answers[domain] = [crawl_met, walk_met, run_met]. Levels are cumulative."""
    out = {}
    for domain, caps in CAPABILITIES.items():
        met = answers.get(domain, [False] * len(caps))
        level = "none"
        for (lvl, _), ok in zip(caps, met):
            if not ok:
                break
            level = lvl
        next_steps = [desc for (lvl, desc), ok in zip(caps, met) if not ok][:1]
        out[domain] = {"level": level, "score": LEVELS.index(level) + 1 if level != "none" else 0,
                       "next_step": next_steps[0] if next_steps else "Sustain and automate"}
    return out


@dataclass
class KPI:
    name: str
    value: float
    target: float
    higher_is_better: bool = True
    fmt: str = "{:.2f}"

    @property
    def status(self) -> str:
        gap = (self.value - self.target) if self.higher_is_better else (self.target - self.value)
        if gap >= 0:
            return "on_target"
        return "near" if abs(gap) <= 0.1 * abs(self.target or 1) else "off_target"


def scorecard(ue, targets: dict[str, float] | None = None) -> list[KPI]:
    """Build the recurring KPI scorecard from a tokenomics.UnitEconomics."""
    t = {"success_rate": 0.90, "cost_per_successful_task": 0.10, "cache_hit_rate": 0.30,
         "retry_spend_share": 0.05, "human_intervention_rate": 0.08, "value_to_cost": 5.0, **(targets or {})}
    return [
        KPI("Task success rate", ue.success_rate, t["success_rate"], True, "{:.1%}"),
        KPI("Cost per successful task", ue.cost_per_successful_task, t["cost_per_successful_task"], False, "${:.4f}"),
        KPI("Cache hit rate", ue.cache_hit_rate, t["cache_hit_rate"], True, "{:.1%}"),
        KPI("Retry spend share", ue.retry_spend_share, t["retry_spend_share"], False, "{:.1%}"),
        KPI("Human intervention rate", ue.human_intervention_rate, t["human_intervention_rate"], False, "{:.1%}"),
        KPI("Value returned per $1", ue.value_to_cost, t["value_to_cost"], True, "{:.1f}x"),
    ]


CADENCE = {
    "daily": "Anomaly alerts, budget burn, guardrail trips",
    "weekly": "Unit-economics review per use case; triage controller opportunities",
    "monthly": "Budget vs forecast, chargeback/showback, approve routing changes",
    "quarterly": "Re-benchmark models, refresh business cases, maturity re-assessment",
}
