"""Episode 02 - Frontier Model Economics: choose the right intelligence for the right task.

The cheapest model per call is often not the cheapest per *completed* task once
retries and human escalations are priced in - and data clearance can rule a
model out entirely.
"""
from aifinops.catalog import DataClass, default_catalog
from aifinops.domains.model_economics import ModelRouter, RouteRule, TaskProfile, rank_models
from aifinops.projects.benchmark import default_suite, run_benchmark, to_markdown

catalog = default_catalog()

profiles = [
    TaskProfile("ticket triage", "classification", 900, 40, min_quality=0.90, max_latency_ms=1500),
    TaskProfile("claims decision", "reasoning", 3000, 400, min_quality=0.75, difficulty=0.4,
                data_class=DataClass.CONFIDENTIAL, human_cost_usd=8.0),
    TaskProfile("contract extraction", "extraction", 14000, 600, difficulty=0.25,
                data_class=DataClass.RESTRICTED, human_cost_usd=6.0),
]
for p in profiles:
    print(f"\n== {p.name} ({p.category}, {p.data_class.name}) ==")
    print(f"{'model':<13}{'p(success)':>11}{'$/attempt':>11}{'$/completed':>13}{'score':>7}  notes")
    for e in rank_models(catalog, p):
        print(f"{e.model_id:<13}{e.p_success:>11.2f}{e.cost_per_attempt:>11.4f}{e.cost_per_completed_task:>13.4f}"
              f"{e.score:>7.2f}  {'; '.join(e.reasons) or 'eligible'}")

print("\n== Benchmark on a shared task suite (mock provider) ==")
results, _ = run_benchmark(catalog, default_suite(n_per_category=10), trials=2)
print(to_markdown(results))

router = ModelRouter([RouteRule("ticket-triage", "efficient-s", fallback=["frontier-l"]),
                      RouteRule("claims", "frontier-xl", max_input_tokens=150_000, overflow_model="frontier-l")],
                     default_model="frontier-l")
print("Routing table:", router.to_dict())
