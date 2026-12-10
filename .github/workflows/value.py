"""Domain 6 - AI Project Economics & Value Realization.

Connect full lifecycle cost (build, run, data, governance, people, change) to
adoption-driven benefits, then answer: ROI, NPV, payback, and which assumptions
matter most (sensitivity).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace


@dataclass
class ProjectCase:
    name: str
    horizon_months: int = 36
    annual_discount_rate: float = 0.10
    # --- one-time costs (month 0..build_months)
    build_cost_usd: float = 250_000
    build_months: int = 3
    # --- run costs (monthly)
    tasks_per_month_at_full_adoption: float = 50_000
    inference_cost_per_task_usd: float = 0.04       # from tokenomics: cost per successful task
    data_context_monthly_usd: float = 6_000         # vector DB, pipelines, refresh
    platform_monthly_usd: float = 4_000             # gateway, observability, hosting
    governance_monthly_usd: float = 3_000           # evals, red-teaming, audits
    support_people_monthly_usd: float = 15_000      # MLOps / product ownership
    change_mgmt_usd: float = 40_000                 # training, comms (spread over rollout)
    # --- benefits
    minutes_saved_per_task: float = 6.0
    loaded_hourly_rate_usd: float = 55.0
    benefit_capture_rate: float = 0.6               # share of saved time that turns into value
    other_monthly_benefit_usd: float = 0.0          # revenue uplift, avoided cost, etc.
    # --- adoption S-curve
    adoption_ceiling: float = 0.85
    adoption_midpoint_month: float = 6          # months after go-live
    adoption_steepness: float = 0.6
    # --- quality
    success_rate: float = 0.92                      # value only accrues on successful tasks

    def adoption(self, month: int) -> float:
        if month < self.build_months:
            return 0.0
        t = month - self.build_months
        return self.adoption_ceiling / (1 + math.exp(-self.adoption_steepness * (t - self.adoption_midpoint_month)))


@dataclass
class ProjectResult:
    name: str
    monthly: list[dict] = field(default_factory=list)
    total_cost: float = 0.0
    total_benefit: float = 0.0
    npv: float = 0.0
    roi: float = 0.0
    payback_month: int | None = None
    irr_annual: float | None = None


def _npv(rate_m: float, flows: list[float]) -> float:
    return sum(f / (1 + rate_m) ** i for i, f in enumerate(flows))


def _irr(flows: list[float]) -> float | None:
    lo, hi = -0.99, 1.0
    if _npv(lo, flows) * _npv(hi, flows) > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        if _npv(lo, flows) * _npv(mid, flows) <= 0:
            hi = mid
        else:
            lo = mid
    return (1 + mid) ** 12 - 1


def evaluate_project(c: ProjectCase) -> ProjectResult:
    r = ProjectResult(c.name)
    cum, flows = 0.0, []
    rollout = max(1, int(c.adoption_midpoint_month))
    for m in range(c.horizon_months):
        a = c.adoption(m)
        tasks = c.tasks_per_month_at_full_adoption * a
        build = c.build_cost_usd / c.build_months if m < c.build_months else 0.0
        live = m >= c.build_months
        run = (tasks * c.inference_cost_per_task_usd
               + (c.data_context_monthly_usd + c.platform_monthly_usd + c.governance_monthly_usd
                  + c.support_people_monthly_usd) * live)
        change = c.change_mgmt_usd / rollout if c.build_months <= m < c.build_months + rollout else 0.0
        benefit = (tasks * c.success_rate * c.minutes_saved_per_task / 60 * c.loaded_hourly_rate_usd
                   * c.benefit_capture_rate + c.other_monthly_benefit_usd * a / max(c.adoption_ceiling, 1e-9))
        cost = build + run + change
        net = benefit - cost
        cum += net
        flows.append(net)
        if r.payback_month is None and cum >= 0 and m >= c.build_months:
            r.payback_month = m
        r.monthly.append({"month": m, "adoption": a, "tasks": tasks, "build": build, "run": run,
                          "change": change, "cost": cost, "benefit": benefit, "net": net, "cumulative": cum})
        r.total_cost += cost
        r.total_benefit += benefit
    rate_m = (1 + c.annual_discount_rate) ** (1 / 12) - 1
    r.npv = _npv(rate_m, flows)
    r.roi = (r.total_benefit - r.total_cost) / r.total_cost if r.total_cost else 0.0
    r.irr_annual = _irr(flows)
    return r


def sensitivity(c: ProjectCase, drivers: list[str] | None = None, swing: float = 0.2) -> list[dict]:
    """Tornado data: NPV at -swing / +swing for each driver, sorted by impact."""
    drivers = drivers or ["inference_cost_per_task_usd", "minutes_saved_per_task", "adoption_ceiling",
                          "benefit_capture_rate", "build_cost_usd", "support_people_monthly_usd", "success_rate"]
    base = evaluate_project(c).npv
    rows = []
    for d in drivers:
        v = getattr(c, d)
        lo = evaluate_project(replace(c, **{d: v * (1 - swing)})).npv
        hi_v = v * (1 + swing)
        if d in ("adoption_ceiling", "success_rate", "benefit_capture_rate"):
            hi_v = min(hi_v, 1.0)
        hi = evaluate_project(replace(c, **{d: hi_v})).npv
        rows.append({"driver": d, "npv_low": lo, "npv_high": hi, "base": base, "range": abs(hi - lo)})
    return sorted(rows, key=lambda r: -r["range"])


# ------------------------------------------------------------- stage gates --
STAGE_GATES = {
    "poc->pilot": {"success_rate": 0.80, "cost_per_successful_task_max": 0.50, "value_to_cost_min": 1.0},
    "pilot->production": {"success_rate": 0.90, "cost_per_successful_task_max": 0.15,
                          "value_to_cost_min": 3.0, "human_intervention_max": 0.10},
}


def check_gate(gate: str, metrics: dict) -> tuple[bool, list[str]]:
    """metrics come straight from tokenomics.unit_economics(...).to_dict()."""
    g, fails = STAGE_GATES[gate], []
    if metrics["success_rate"] < g["success_rate"]:
        fails.append(f"success_rate {metrics['success_rate']:.2f} < {g['success_rate']}")
    if metrics["cost_per_successful_task"] > g["cost_per_successful_task_max"]:
        fails.append(f"cost/successful task ${metrics['cost_per_successful_task']:.3f} > ${g['cost_per_successful_task_max']}")
    if metrics["value_to_cost"] < g["value_to_cost_min"]:
        fails.append(f"value/cost {metrics['value_to_cost']:.1f}x < {g['value_to_cost_min']}x")
    if "human_intervention_max" in g and metrics["human_intervention_rate"] > g["human_intervention_max"]:
        fails.append(f"human intervention {metrics['human_intervention_rate']:.2f} > {g['human_intervention_max']}")
    return not fails, fails
