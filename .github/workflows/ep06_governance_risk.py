"""Episode 06 - AI Governance & Risk: the financial consequences of uncontrolled AI.

Policies enforced at the gateway (clearance, PII, budgets), a tamper-evident
audit trail, and risk-adjusted cost so controls are justified in dollars.
"""
from aifinops import FinOpsGateway, Ledger, PolicyBlocked, default_catalog
from aifinops.domains.governance import AuditLog, GovernancePolicy, PolicyEngine, Risk, risk_adjusted_cost

catalog = default_catalog()
audit = AuditLog()
engine = PolicyEngine(GovernancePolicy(
    pii_action="redact",
    monthly_budget_caps={"marketing": 0.02},   # tiny cap so the demo trips it
    use_case_data_class={"hr-case-review": "RESTRICTED"},
    use_case_allowed_models={"hr-case-review": ["frontier-xl", "open-70b"]},
), catalog, audit)
gw = FinOpsGateway(catalog, Ledger(), policy_engine=engine)

tests = [
    ("efficient-s", "hr-case-review", "hr", "Review case notes for employee 4411"),
    ("open-70b", "hr-case-review", "hr", "Review case notes for employee 4411"),
    ("frontier-l", "support", "ops", "Customer jane.doe@example.com, card 4111 1111 1111 1111, can't log in"),
]
for model, uc, team, text in tests:
    try:
        res, ev = gw.complete(model, [{"role": "user", "content": text}], use_case=uc, team=team)
        print(f"ALLOWED  {model:<12} {uc:<15} flags={ev.policy_flags}")
    except PolicyBlocked as e:
        print(f"BLOCKED  {model:<12} {uc:<15} {e}")

# Budget cap: spend a little, then get cut off
for i in range(3):
    try:
        gw.complete("frontier-xl", [{"role": "user", "content": "Write a long campaign brief " * 50}],
                    team="marketing", use_case="campaigns", max_tokens=800)
        print("marketing call", i, "ok")
    except PolicyBlocked as e:
        print("marketing call", i, "BLOCKED:", e)

print("\nAudit entries:", len(audit.entries), "chain valid:", audit.verify())
audit.entries[0]["detail"]["allowed"] = True          # tamper with history
print("After tampering, chain valid:", audit.verify())

print("\nRisk-adjusted cost of controls (annual):")
for r in risk_adjusted_cost([
    Risk("PII leakage to external model", 0.15, 2_000_000, control_cost_usd=40_000, control_effectiveness=0.85),
    Risk("Runaway agent spend", 0.60, 80_000, control_cost_usd=10_000, control_effectiveness=0.95),
    Risk("Hallucinated contract terms", 0.25, 500_000, control_cost_usd=120_000, control_effectiveness=0.6),
]):
    print(f"  {r['risk']:<32} inherent ${r['inherent_eal']:>9,.0f}  residual ${r['residual_eal']:>9,.0f}  "
          f"control ${r['control_cost']:>8,.0f}  net benefit ${r['net_benefit']:>9,.0f}")
