"""Episode 01 - The New Economics of AI.

Why AI FinOps must go beyond cloud cost management: the same monthly bill can
hide very different unit economics. Raw spend says "support-triage is cheap";
cost per successful task and value per dollar tell the real story.
"""
from aifinops.domains.tokenomics import unit_economics_by
from aifinops.simulate import simulate_ledger

ledger = simulate_ledger(days=14, seed=1)

print(f"{'use case':<22}{'spend':>10}{'$/call':>10}{'$/successful task':>20}{'calls/task':>12}{'value/$':>10}")
for u in sorted(unit_economics_by(ledger, "use_case"), key=lambda u: -u.spend_usd):
    print(f"{u.group:<22}{u.spend_usd:>10,.0f}{u.cost_per_call:>10.4f}{u.cost_per_successful_task:>20.4f}"
          f"{u.llm_calls / u.tasks:>12.1f}{u.value_to_cost:>9.1f}x")

print("\nCloud FinOps view: 'which service costs most?'  ->  spend column")
print("AI FinOps view:    'what does a good outcome cost, and is it worth it?'  ->  last three columns")
