"""Episode 03 - Tokenomics: measuring the true cost of intelligence.

Route real calls through the FinOps gateway (metered, priced, attributed), then
read unit economics and budget forecasts from the ledger.
"""
from datetime import date

from aifinops import FinOpsGateway, Ledger, default_catalog
from aifinops.domains.tokenomics import BudgetTracker, unit_economics, unit_economics_by
from aifinops.simulate import simulate_ledger

catalog = default_catalog()

# 1) Every call through one gateway -> one ledger. Swap provider="mock" for a real adapter in the catalog.
gw = FinOpsGateway(catalog, Ledger())
for i in range(5):
    res, ev = gw.complete("frontier-l", [{"role": "user", "content": f"Summarize ticket {i}: printer on fire"}],
                          use_case="ticket-summary", team="it-services", task_category="summarization")
    ev.success = res.ok
print("Gateway ledger:", len(gw.ledger), "events, $", round(gw.ledger.total_cost, 5))

# 2) Unit economics at scale (simulated month)
ledger = simulate_ledger(days=30, seed=3)
u = unit_economics(ledger)
print(f"\nSpend ${u.spend_usd:,.0f} | cost/successful task ${u.cost_per_successful_task:.4f} | "
      f"failed-task spend ${u.failed_task_spend_usd:,.0f} | retry share {u.retry_spend_share:.1%} | "
      f"cache hit {u.cache_hit_rate:.0%} | out:in {u.output_input_ratio:.2f}")

print("\nBy team:")
for t in unit_economics_by(ledger, "team"):
    print(f"  {t.group:<14} ${t.spend_usd:>8,.0f}   tokens/successful task {t.tokens_per_successful_task:>8,.0f}")

# 3) Budgets with run-rate forecast
print("\nBudgets (Dec MTD):")
for b in BudgetTracker({"engineering": 2_500, "legal": 1_500, "sales": 400}).status(ledger, date(2026, 12, 10)):
    print(f"  {b.scope:<12} spent ${b.spent_usd:,.0f} forecast ${b.forecast_usd:,.0f} of ${b.budget_usd:,.0f} -> {b.status}")
