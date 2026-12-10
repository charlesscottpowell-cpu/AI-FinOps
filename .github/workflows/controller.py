"""Applied Project 3 - Governed AI Optimization Controller.

A closed loop that never changes production without policy and evidence:

    detect  -> find opportunities in telemetry (routing, context, caching, output caps, agent design)
    evaluate-> shadow-replay the candidate config vs baseline on paired samples
    govern  -> policy check (quality tolerance, data clearance, allow-lists)
    approve -> auto-approve inside the boundary, otherwise ask an approver
    apply   -> write a new version of the use case's runtime config
    monitor -> watch post-change success; roll back automatically on regression
    audit   -> every step lands in the hash-chained audit log

In this sample the replay uses the simulator. In production, replace
`ShadowEvaluator.replay` with an offline eval of logged prompts against the
candidate config (or a canary on a small traffic slice).
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field, replace, asdict
from datetime import datetime, timezone
from typing import Callable

from ..catalog import DataClass, ModelCatalog
from ..domains.governance import AuditLog, PolicyEngine
from ..domains.tokenomics import unit_economics
from ..simulate import UseCaseProfile, p_success, simulate_task
from ..telemetry import Ledger


# --------------------------------------------------------------- config ----
class ConfigStore:
    """Versioned runtime config per use case: what the gateway/router reads."""

    def __init__(self, initial: dict[str, dict]):
        self.history: dict[str, list[dict]] = {k: [copy.deepcopy(v)] for k, v in initial.items()}

    def current(self, use_case: str) -> dict:
        return self.history[use_case][-1]

    def version(self, use_case: str) -> int:
        return len(self.history[use_case]) - 1

    def apply(self, use_case: str, changes: dict) -> int:
        self.history[use_case].append({**copy.deepcopy(self.current(use_case)), **changes})
        return self.version(use_case)

    def rollback(self, use_case: str) -> int:
        if len(self.history[use_case]) > 1:
            self.history[use_case].append(copy.deepcopy(self.history[use_case][-2]))
        return self.version(use_case)


def config_from_profile(uc: UseCaseProfile) -> dict:
    return {"model_id": uc.model_id, "cache_enabled": uc.cache_enabled, "max_output_tokens": None,
            "input_tokens": uc.input_tokens, "context_quality": uc.context_quality,
            "step_growth_tokens": uc.step_growth_tokens, "agent_steps": uc.agent_steps}


def _apply_config(uc: UseCaseProfile, cfg: dict) -> tuple[UseCaseProfile, dict]:
    """Split config into profile overrides and simulate_task kwargs."""
    prof = replace(uc, model_id=cfg["model_id"], cache_enabled=cfg["cache_enabled"],
                   input_tokens=cfg["input_tokens"], context_quality=cfg["context_quality"],
                   step_growth_tokens=cfg["step_growth_tokens"])
    return prof, {"max_output_tokens": cfg.get("max_output_tokens"), "agent_steps": cfg.get("agent_steps")}


# --------------------------------------------------------- opportunities ---
@dataclass
class Opportunity:
    id: str
    kind: str                       # routing | context | caching | output_cap | agent_design
    use_case: str
    description: str
    changes: dict
    target_model: str | None = None
    risk: str = "low"
    # filled by evaluation
    baseline_cost_per_task: float = 0.0
    candidate_cost_per_task: float = 0.0
    baseline_success: float = 0.0
    candidate_success: float = 0.0
    monthly_tasks: float = 0.0
    monthly_savings_usd: float = 0.0
    status: str = "proposed"        # proposed|rejected|pending_approval|approved|applied|kept|rolled_back
    notes: list[str] = field(default_factory=list)

    @property
    def quality_delta(self) -> float:
        return self.candidate_success - self.baseline_success


class ShadowEvaluator:
    def __init__(self, catalog: ModelCatalog, samples: int = 400, seed: int = 11):
        self.catalog, self.samples, self.seed = catalog, samples, seed

    def replay(self, uc: UseCaseProfile, cfg: dict, seed_offset: int = 0) -> tuple[float, float]:
        """Paired replay: same seed for baseline and candidate -> lower-variance deltas."""
        prof, kw = _apply_config(uc, cfg)
        rng = random.Random(self.seed + seed_offset)
        ts = datetime(2026, 1, 1, tzinfo=timezone.utc)
        led = Ledger()
        for _ in range(self.samples):
            led.extend(simulate_task(self.catalog, prof, ts, rng, **kw))
        ue = unit_economics(led)
        return ue.cost_per_task, ue.success_rate


# ------------------------------------------------------------ controller ---
class OptimizationController:
    def __init__(self, catalog: ModelCatalog, profiles: list[UseCaseProfile], policy: PolicyEngine,
                 audit: AuditLog, store: ConfigStore | None = None,
                 approver: Callable[[Opportunity], bool] | None = None,
                 measured_success: dict[str, dict[str, float]] | None = None,
                 evaluator: ShadowEvaluator | None = None):
        self.catalog = catalog
        self.profiles = {p.name: p for p in profiles}
        self.policy, self.audit = policy, audit
        self.store = store or ConfigStore({p.name: config_from_profile(p) for p in profiles})
        self.approver = approver or (lambda o: False)       # default: humans must approve
        self.measured = measured_success or {}              # model -> category -> success (benchmark)
        self.evaluator = evaluator or ShadowEvaluator(catalog)
        self.opportunities: list[Opportunity] = []

    # -- detect ---------------------------------------------------------------
    def detect(self, ledger: Ledger) -> list[Opportunity]:
        opps: list[Opportunity] = []
        days = max(1, len({e.day for e in ledger}))
        for name, sub in ledger.group_by("use_case").items():
            if name not in self.profiles:
                continue
            uc, cfg = self.profiles[name], self.store.current(name)
            llm = [e for e in sub if e.step_type == "llm"]
            if not llm:
                continue
            ue = unit_economics(sub, name)
            monthly_tasks = ue.tasks / days * 30
            avg_in = sum(e.input_tokens for e in llm) / len(llm)
            outs = sorted(e.output_tokens for e in llm)
            p50, p90 = outs[len(outs) // 2], outs[int(0.9 * (len(outs) - 1))]
            calls_per_task = ue.llm_calls / max(ue.tasks, 1)
            dc = DataClass.parse(uc.data_class)
            cur = self.catalog[cfg["model_id"]]

            def add(kind, desc, changes, target=None, risk="low"):
                o = Opportunity(f"OPP-{len(opps) + 1:03d}", kind, name, desc, changes, target, risk,
                                monthly_tasks=monthly_tasks)
                opps.append(o)

            # routing: cheaper models that are cleared and expected to hold quality
            cur_q = self._expected_success(uc, cur.id)
            for m in sorted(self.catalog, key=lambda m: m.cost(int(avg_in), p50)):
                if m.id == cur.id or m.cost(int(avg_in), p50) >= cur.cost(int(avg_in), p50):
                    continue
                if m.max_data_class < dc:
                    continue
                if self._expected_success(uc, m.id) >= cur_q - self.policy.policy.max_quality_drop:
                    add("routing", f"Route {name} from {cur.id} to {m.id}", {"model_id": m.id}, m.id, "medium")
                    break
            # context: very input-heavy relative to output -> pack/trim retrieval context
            if avg_in > 6_000 and avg_in / max(p50, 1) > 15 and cfg["context_quality"] < 0.8:
                add("context", f"Pack retrieval context for {name} to ~45% of tokens (dedupe, rerank, budget)",
                    {"input_tokens": int(cfg["input_tokens"] * 0.45), "context_quality": 0.85}, risk="medium")
            # caching: a large static prefix that is not being cached
            if uc.cacheable_prefix_tokens >= 1_024 and not cfg["cache_enabled"]:
                add("caching", f"Enable prompt caching for {uc.cacheable_prefix_tokens:,}-token static prefix in {name}",
                    {"cache_enabled": True}, risk="low")
            # output caps: long tail of output length
            if p90 > 2 * p50 and cfg.get("max_output_tokens") is None:
                add("output_cap", f"Cap {name} output at p90 ({p90} tokens) and tighten length instructions",
                    {"max_output_tokens": p90}, risk="low")
            # agent design: multi-call traces with growing context
            if calls_per_task > 3 and cfg["step_growth_tokens"] > 0:
                add("agent_design", f"Use sliding-summary memory + step guard in {name} "
                    f"({calls_per_task:.1f} calls/task, context re-sent each step)",
                    {"step_growth_tokens": int(cfg["step_growth_tokens"] * 0.35)}, risk="medium")
        for o in opps:
            self.audit.record("opportunity_detected", {"id": o.id, "kind": o.kind, "use_case": o.use_case,
                                                       "changes": o.changes})
        self.opportunities = opps
        return opps

    def _expected_success(self, uc: UseCaseProfile, model_id: str) -> float:
        m = self.measured.get(model_id, {})
        if uc.category in m:
            return m[uc.category]
        return p_success(self.catalog, uc, model_id)

    # -- evaluate + govern + approve -----------------------------------------
    def evaluate(self, opp: Opportunity) -> Opportunity:
        uc, cfg = self.profiles[opp.use_case], self.store.current(opp.use_case)
        offset = int(opp.id.split("-")[1]) * 7   # stable across processes
        opp.baseline_cost_per_task, opp.baseline_success = self.evaluator.replay(uc, cfg, offset)
        opp.candidate_cost_per_task, opp.candidate_success = self.evaluator.replay(uc, {**cfg, **opp.changes}, offset)
        opp.monthly_savings_usd = (opp.baseline_cost_per_task - opp.candidate_cost_per_task) * opp.monthly_tasks

        decision = self.policy.evaluate_change({
            "kind": opp.kind, "use_case": opp.use_case, "target_model": opp.target_model,
            "quality_delta": opp.quality_delta, "monthly_impact_usd": opp.monthly_savings_usd, "risk": opp.risk})
        if opp.monthly_savings_usd <= 0:
            decision.deny("no projected savings")
        opp.notes += decision.reasons
        if not decision.allowed:
            opp.status = "rejected"
        elif decision.requires_approval:
            opp.status = "approved" if self.approver(opp) else "pending_approval"
            if opp.status == "approved":
                opp.notes.append("approved by approver")
        else:
            opp.status = "approved"
            opp.notes.append("auto-approved within boundary")
        self.audit.record("opportunity_evaluated", {
            "id": opp.id, "status": opp.status, "monthly_savings_usd": round(opp.monthly_savings_usd, 2),
            "quality_delta": round(opp.quality_delta, 4), "notes": opp.notes})
        return opp

    # -- apply + monitor + rollback ------------------------------------------
    def apply(self, opp: Opportunity) -> None:
        if opp.status != "approved":
            raise ValueError(f"{opp.id} is {opp.status}, not approved")
        v = self.store.apply(opp.use_case, opp.changes)
        opp.status = "applied"
        self.audit.record("config_applied", {"id": opp.id, "use_case": opp.use_case, "version": v,
                                             "changes": opp.changes})

    def monitor(self, opp: Opportunity, observed_success: float | None = None) -> None:
        """Guardrail: roll back if production success falls below baseline - tolerance.

        `observed_success` lets you feed real post-change metrics; otherwise a
        fresh replay of the live config stands in for production.
        """
        if observed_success is None:
            _, observed_success = self.evaluator.replay(self.profiles[opp.use_case],
                                                        self.store.current(opp.use_case), seed_offset=999)
        floor = opp.baseline_success - self.policy.policy.max_quality_drop
        if observed_success < floor:
            v = self.store.rollback(opp.use_case)
            opp.status = "rolled_back"
            opp.notes.append(f"rolled back: success {observed_success:.3f} < floor {floor:.3f}")
            self.audit.record("config_rolled_back", {"id": opp.id, "use_case": opp.use_case, "version": v,
                                                     "observed_success": observed_success, "floor": floor})
        else:
            opp.status = "kept"
            self.audit.record("change_verified", {"id": opp.id, "observed_success": round(observed_success, 4)})

    def run_cycle(self, ledger: Ledger, monitor_overrides: dict[str, float] | None = None) -> list[Opportunity]:
        """One full detect -> evaluate -> apply -> monitor pass. One change per use case per cycle.

        monitor_overrides: {use_case: observed post-change success rate} from production.
        """
        monitor_overrides = monitor_overrides or {}
        touched: set[str] = set()
        for opp in sorted(self.detect(ledger), key=lambda o: -o.monthly_tasks):
            self.evaluate(opp)
        for opp in sorted(self.opportunities, key=lambda o: -o.monthly_savings_usd):
            if opp.status == "approved" and opp.use_case not in touched:
                self.apply(opp)
                self.monitor(opp, monitor_overrides.get(opp.use_case))
                touched.add(opp.use_case)
            elif opp.status == "approved":
                opp.notes.append("deferred to next cycle (one change per use case)")
        return self.opportunities

    def report(self) -> list[dict]:
        return [{**{k: v for k, v in asdict(o).items() if k != "changes"}, "changes": o.changes,
                 "quality_delta": o.quality_delta} for o in self.opportunities]
