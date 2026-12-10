"""Episode 08 - The Enterprise AI FinOps Operating Model: from cost visibility to
continuous optimization.

Inform (unit economics + scorecard) -> Optimize (controller finds and evaluates
changes) -> Operate (policy, approval, apply, monitor, rollback, audit), run on
a cadence and measured by maturity.
"""
from aifinops.catalog import default_catalog
from aifinops.domains.governance import AuditLog, GovernancePolicy, PolicyEngine
from aifinops.domains.tokenomics import unit_economics
from aifinops.operating_model import CADENCE, assess_maturity, scorecard
from aifinops.projects.controller import OptimizationController
from aifinops.simulate import USE_CASES, simulate_ledger

catalog = default_catalog()
ledger = simulate_ledger(days=30, seed=8)

print("INFORM - KPI scorecard")
for k in scorecard(unit_economics(ledger)):
    print(f"  {k.name:<26} {k.fmt.format(k.value):>10}  target {k.fmt.format(k.target):>8}  {k.status}")

print("\nOPTIMIZE + OPERATE - one governed controller cycle")
audit = AuditLog()
engine = PolicyEngine(GovernancePolicy(use_case_data_class={u.name: u.data_class for u in USE_CASES},
                                       auto_approve_max_monthly_impact_usd=2_000), catalog, audit)
ctl = OptimizationController(catalog, USE_CASES, engine, audit,
                             approver=lambda o: o.quality_delta >= 0 and o.risk != "high")
for o in ctl.run_cycle(ledger):
    print(f"  {o.id} {o.kind:<12} {o.use_case:<20} ${o.monthly_savings_usd:>7,.0f}/mo  {o.status}")
print(f"  audit entries {len(audit.entries)}, chain valid {audit.verify()}")

print("\nMaturity assessment")
answers = {
    "Frontier Model Economics": [True, True, False],
    "Tokenomics & AI FinOps": [True, True, True],
    "AI Architecture & Orchestration": [True, False, False],
    "Data Services & Context Engineering": [False, False, False],
    "AI Governance & Risk": [True, True, False],
    "AI Project Economics & Value Realization": [True, False, False],
}
for domain, a in assess_maturity(answers).items():
    print(f"  {domain:<42} {a['level']:<6} next: {a['next_step']}")

print("\nCadence")
for k, v in CADENCE.items():
    print(f"  {k:<10} {v}")
