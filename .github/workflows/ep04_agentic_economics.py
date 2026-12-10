"""Episode 04 - Agentic AI Economics: the hidden cost of autonomous workflows.

Same task, four architectures. Re-sending full history makes cost grow roughly
quadratically with steps; summarization, caching and plan/execute splits bend
the curve. Guardrails stop runaway loops before they become invoices.
"""
from aifinops.catalog import default_catalog
from aifinops.domains.orchestration import AgentDesign, ExecutionGuard, GuardTripped, compare_designs

catalog = default_catalog()
designs = [
    AgentDesign("ReAct, full history", "frontier-xl"),
    AgentDesign("ReAct, full history + cached system", "frontier-xl", cache_system_prompt=True),
    AgentDesign("ReAct, sliding summary", "frontier-xl", strategy="sliding_summary"),
    AgentDesign("Plan (xl) / execute (small)", "frontier-xl", strategy="plan_execute", executor_model_id="efficient-s"),
]
# Note: summarization has its own overhead and only pays off on longer runs - watch the crossover.
for steps in (4, 8, 16):
    print(f"\n-- {steps} steps --")
    for r in compare_designs(catalog, designs, steps=steps, runs=40):
        print(f"{r['design']:<38} ${r['avg_cost_usd']:.4f}/run  {r['avg_calls']:.1f} calls  "
              f"max ctx {r['max_context_tokens']:>6,}  retry share {r['retry_cost_share']:.1%}")

print("\n-- Guardrails --")
guard = ExecutionGuard(max_steps=20, max_cost_usd=0.50, max_identical_tool_calls=3)
try:
    for i in range(100):
        guard.record_llm(catalog["frontier-xl"].cost(4_000 + 1_500 * i, 300))
        guard.record_tool("search_tickets", {"query": "refund status"})   # agent stuck repeating itself
except GuardTripped as e:
    print("Stopped:", e, f"after {guard.steps} steps / ${guard.cost_usd:.3f}")
