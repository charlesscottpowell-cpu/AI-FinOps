"""End-to-end demo of the AI FinOps Blueprint.

    python -m aifinops demo --out out/

Simulates 30 days of enterprise AI telemetry, benchmarks the model catalog,
runs one governed optimization cycle, and writes the dashboard + artifacts.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from .catalog import default_catalog
from .domains.governance import AuditLog, GovernancePolicy, PolicyEngine
from .domains.tokenomics import BudgetTracker, unit_economics, unit_economics_by
from .operating_model import scorecard
from .projects.benchmark import default_suite, run_benchmark, save_results, to_markdown
from .projects.controller import OptimizationController
from .projects.dashboard import build_dashboard
from .simulate import USE_CASES, simulate_ledger


def demo(out: Path, days: int = 30, seed: int = 42, save_ledger: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    catalog = default_catalog()
    as_of = date(2026, 12, 10)

    print(f"1/5  Simulating {days} days of telemetry ...")
    ledger = simulate_ledger(days=days, end=as_of, seed=seed, catalog=catalog)
    if save_ledger:
        ledger.to_jsonl(out / "ledger.jsonl.gz")
    overall = unit_economics(ledger)
    print(f"     {len(ledger):,} events, spend ${overall.spend_usd:,.0f}, "
          f"cost/successful task ${overall.cost_per_successful_task:.4f}")

    print("2/5  Benchmarking models ...")
    bench, _ = run_benchmark(catalog, default_suite(n_per_category=20), trials=3)
    save_results(bench, out)
    print(to_markdown(bench))

    print("3/5  Running governed optimization cycle ...")
    audit_path = out / "audit.jsonl"
    audit_path.unlink(missing_ok=True)
    audit = AuditLog(audit_path)
    policy = GovernancePolicy(
        use_case_data_class={u.name: u.data_class for u in USE_CASES},
        max_quality_drop=0.02, auto_approve_max_monthly_impact_usd=2_000)
    engine = PolicyEngine(policy, catalog, audit)
    measured = {r.model_id: r.by_category for r in bench}
    # Demo approver: a FinOps lead approves medium-risk changes that do not reduce quality.
    # In production this is a ticket / chat-ops approval step with a named approver.
    approver = lambda o: o.risk == "medium" and o.quality_delta >= 0
    ctl = OptimizationController(catalog, USE_CASES, engine, audit, approver=approver, measured_success=measured)
    # Simulate a production surprise: after the support-triage change goes live, real tickets
    # turn out harder than the replay sample, so observed success drops -> automatic rollback.
    ctl.run_cycle(ledger, monitor_overrides={"support-triage": 0.90})
    opps = ctl.report()
    (out / "opportunities.json").write_text(json.dumps(opps, indent=2, default=str))
    for o in opps:
        print(f"     {o['id']} {o['kind']:<12} {o['use_case']:<20} ${o['monthly_savings_usd']:>9,.0f}/mo "
              f"q{o['quality_delta']:+.3f}  {o['status']}")

    print("4/5  Budgets and scorecard ...")
    budgets = BudgetTracker({"customer-ops": 1_500, "legal": 3_000, "it-services": 2_500,
                             "engineering": 6_000, "sales": 1_000}).status(ledger, as_of)
    sc = scorecard(overall)

    print("5/5  Building dashboard ...")
    path = build_dashboard(ledger, out / "dashboard.html", benchmark=bench, opportunities=opps,
                           budgets=budgets, scorecard=sc, audit_verified=audit.verify())
    (out / "unit_economics.json").write_text(json.dumps([u.to_dict() for u in unit_economics_by(ledger, "use_case")],
                                                        indent=2, default=str))
    print(f"     wrote {path}")
    return {"ledger": ledger, "benchmark": bench, "opportunities": opps, "budgets": budgets}


def main() -> None:
    ap = argparse.ArgumentParser(prog="aifinops")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run the end-to-end demo")
    d.add_argument("--out", default="out")
    d.add_argument("--days", type=int, default=30)
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--save-ledger", action="store_true", help="write the raw events to ledger.jsonl.gz")
    a = ap.parse_args()
    if a.cmd == "demo":
        demo(Path(a.out), a.days, a.seed, a.save_ledger)


if __name__ == "__main__":
    main()
