"""Episode 07 - AI Project Economics: moving from proof of concept to production ROI.

Lifecycle cost vs adoption-driven benefit, NPV / ROI / payback, a tornado of the
assumptions that matter, and stage gates fed by measured unit economics.
"""
from aifinops.domains.tokenomics import unit_economics
from aifinops.domains.value import ProjectCase, check_gate, evaluate_project, sensitivity
from aifinops.simulate import simulate_ledger

case = ProjectCase("Claims triage copilot", tasks_per_month_at_full_adoption=60_000,
                   inference_cost_per_task_usd=0.05, minutes_saved_per_task=5)
r = evaluate_project(case)
print(f"{case.name}: 36-mo cost ${r.total_cost:,.0f}, benefit ${r.total_benefit:,.0f}, "
      f"NPV ${r.npv:,.0f}, ROI {r.roi:.0%}, payback month {r.payback_month}, "
      f"IRR {'n/a' if r.irr_annual is None else f'{r.irr_annual:.0%}'}")
print("\nmonth  adoption   cost      benefit   cumulative")
for m in r.monthly[::3]:
    print(f"{m['month']:>5}  {m['adoption']:>7.0%}  ${m['cost']:>8,.0f}  ${m['benefit']:>8,.0f}  ${m['cumulative']:>10,.0f}")

print("\nSensitivity (NPV at -20% / +20%):")
for s in sensitivity(case):
    print(f"  {s['driver']:<30} ${s['npv_low']:>11,.0f}  ${s['npv_high']:>11,.0f}")

print("\nStage gates from measured telemetry:")
ledger = simulate_ledger(days=14, seed=7)
for uc, sub in ledger.group_by("use_case").items():
    ok, fails = check_gate("pilot->production", unit_economics(sub).to_dict())
    print(f"  {uc:<22} {'PASS' if ok else 'HOLD'}  {'; '.join(fails)}")
