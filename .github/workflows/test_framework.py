import json
from datetime import date

import pytest

from aifinops import FinOpsGateway, Ledger, PolicyBlocked, UsageEvent, default_catalog
from aifinops.catalog import DataClass, ModelCatalog
from aifinops.domains.context import BM25Retriever, Chunk, ContextPacker
from aifinops.domains.governance import (AuditLog, GovernancePolicy, PolicyEngine, detect_pii, redact_pii,
                                         risk_adjusted_cost, Risk)
from aifinops.domains.model_economics import ModelRouter, RouteRule, TaskProfile, evaluate_model, select_model
from aifinops.domains.orchestration import (AgentDesign, ExecutionGuard, GuardTripped, analyze_trace,
                                            simulate_agent_run)
from aifinops.domains.tokenomics import BudgetTracker, unit_economics
from aifinops.domains.value import ProjectCase, check_gate, evaluate_project, sensitivity
from aifinops.operating_model import assess_maturity, scorecard
from aifinops.projects.benchmark import default_suite, run_benchmark
from aifinops.projects.controller import OptimizationController
from aifinops.projects.dashboard import build_dashboard
from aifinops.simulate import USE_CASES, simulate_ledger


@pytest.fixture(scope="module")
def catalog():
    return default_catalog()


@pytest.fixture(scope="module")
def ledger():
    return simulate_ledger(days=10, seed=5)


# ---- core -------------------------------------------------------------------
def test_cost_uses_cached_rate(catalog):
    m = catalog["frontier-l"]
    assert m.cost(1_000_000, 0) == pytest.approx(3.0)
    assert m.cost(1_000_000, 0, cached_input_tokens=1_000_000) == pytest.approx(0.3)
    assert m.cost(0, 1_000_000) == pytest.approx(15.0)


def test_catalog_json_roundtrip(tmp_path, catalog):
    catalog.to_json(tmp_path / "c.json")
    c2 = ModelCatalog.from_json(tmp_path / "c.json")
    assert c2["open-70b"].max_data_class == DataClass.RESTRICTED
    assert c2.ids() == catalog.ids()


def test_ledger_roundtrip_gz(tmp_path):
    led = Ledger([UsageEvent("m", 10, 5, 0.01, success=True)])
    led.to_jsonl(tmp_path / "l.jsonl.gz")
    assert Ledger.from_jsonl(tmp_path / "l.jsonl.gz").events[0].success is True


# ---- tokenomics ---------------------------------------------------------------
def test_unit_economics_counts_failed_spend_and_retries():
    evs = [
        UsageEvent("m", 100, 10, 1.0, trace_id="a", attempt=0),
        UsageEvent("m", 100, 10, 1.0, trace_id="a", attempt=1, success=True, business_value_usd=10),
        UsageEvent("m", 100, 10, 2.0, trace_id="b", attempt=0, success=False),
    ]
    u = unit_economics(Ledger(evs))
    assert u.tasks == 2 and u.successful_tasks == 1
    assert u.cost_per_successful_task == pytest.approx(4.0)       # all spend / successes
    assert u.failed_task_spend_usd == pytest.approx(2.0)
    assert u.retry_spend_share == pytest.approx(0.25)
    assert u.value_to_cost == pytest.approx(2.5)


def test_budget_forecast(ledger):
    st = BudgetTracker({"engineering": 1.0}).status(ledger, date(2026, 12, 10))[0]
    assert st.status == "over" and st.forecast_usd > st.spent_usd


# ---- model economics ---------------------------------------------------------
def test_expected_cost_includes_escalation(catalog):
    p = TaskProfile("t", "reasoning", 1000, 100, max_retries=0, human_cost_usd=10)
    e = evaluate_model(catalog["efficient-s"], p, p_success=0.5)
    assert e.cost_per_completed_task == pytest.approx(e.cost_per_attempt + 0.5 * 10)


def test_clearance_excludes_models(catalog):
    p = TaskProfile("t", "extraction", 1000, 100, data_class=DataClass.RESTRICTED)
    assert select_model(catalog, p).model_id in {"frontier-xl", "open-70b"}


def test_router_overflow():
    r = ModelRouter([RouteRule("x", "small", max_input_tokens=100, overflow_model="big")], "default")
    assert r.route("x", 50) == "small" and r.route("x", 500) == "big" and r.route("y") == "default"
    assert ModelRouter.from_dict(r.to_dict()).route("x", 500) == "big"


# ---- orchestration -------------------------------------------------------------
def test_full_history_grows_context(catalog):
    full = analyze_trace(simulate_agent_run(catalog, AgentDesign("f", "frontier-l", step_failure_rate=0), 10))
    summ = analyze_trace(simulate_agent_run(catalog, AgentDesign("s", "frontier-l", strategy="sliding_summary",
                                                                 step_failure_rate=0), 10))
    assert full.max_context_tokens > summ.max_context_tokens
    assert full.context_growth_ratio > 5


def test_guard_trips_on_loop_and_cost():
    g = ExecutionGuard(max_identical_tool_calls=2)
    g.record_tool("t", {"a": 1}); g.record_tool("t", {"a": 1})
    with pytest.raises(GuardTripped):
        g.record_tool("t", {"a": 1})
    with pytest.raises(GuardTripped):
        ExecutionGuard(max_cost_usd=0.1).record_llm(0.2)


# ---- context -------------------------------------------------------------------
def test_packer_dedupes_and_respects_budget():
    text = "refund policy annual plan fourteen days customers billing console invoice"
    chunks = [Chunk("a", text), Chunk("b", text), Chunk("c", "unrelated sso settings"),
              Chunk("d", "refund " + "filler words here " * 200)]
    cands = BM25Retriever(chunks).search("refund annual plan")
    res = ContextPacker(token_budget=100).pack(cands)
    assert res.dropped.get("duplicate") == 1
    assert res.tokens_out <= 100
    assert "c" not in [c.id for c in res.chunks]


# ---- governance ----------------------------------------------------------------
def test_pii_detection_and_redaction():
    t = "mail a.b@x.com card 4111 1111 1111 1111 ssn 123-45-6789 not-card 1234 5678 9012 3456"
    found = detect_pii(t)
    assert found["EMAIL"] == 1 and found["CARD"] == 1 and found["SSN"] == 1
    r = redact_pii(t)
    assert "[EMAIL]" in r and "[CARD]" in r and "4111" not in r


def test_gateway_enforces_clearance_and_redacts(catalog):
    audit = AuditLog()
    eng = PolicyEngine(GovernancePolicy(use_case_data_class={"hr": "RESTRICTED"}), catalog, audit)
    gw = FinOpsGateway(catalog, Ledger(), policy_engine=eng)
    with pytest.raises(PolicyBlocked):
        gw.complete("frontier-l", [{"role": "user", "content": "x"}], use_case="hr")
    _, ev = gw.complete("frontier-l", [{"role": "user", "content": "email me@x.com"}], use_case="ok")
    assert ev.policy_flags == ["pii:EMAIL"]
    assert audit.verify() and len(audit.entries) == 2


def test_audit_tamper_detected(tmp_path):
    a = AuditLog(tmp_path / "a.jsonl")
    detail = {"n": [1]}
    a.record("x", detail); a.record("y", {"n": 2})
    detail["n"].append(2)                       # caller mutation must not affect history
    assert AuditLog(tmp_path / "a.jsonl").verify()
    a.entries[0]["detail"]["n"] = 99
    assert not a.verify()


def test_risk_adjusted_cost():
    r = risk_adjusted_cost([Risk("r", 0.5, 100, control_cost_usd=10, control_effectiveness=0.8)])[0]
    assert r["inherent_eal"] == 50 and r["residual_eal"] == pytest.approx(10) and r["net_benefit"] == pytest.approx(30)


# ---- value ---------------------------------------------------------------------
def test_project_economics_and_sensitivity():
    r = evaluate_project(ProjectCase("p"))
    assert r.total_cost > 0 and r.payback_month is not None and r.npv > 0
    assert r.monthly[0]["benefit"] == 0
    s = sensitivity(ProjectCase("p"))
    assert s[0]["range"] >= s[-1]["range"]


def test_stage_gate(ledger):
    ok, fails = check_gate("pilot->production", unit_economics(ledger.filter(use_case="support-triage")).to_dict())
    assert ok, fails


# ---- projects ------------------------------------------------------------------
def test_benchmark_strong_model_wins_on_hard_tasks(catalog):
    res, led = run_benchmark(catalog, default_suite(5), trials=2)
    by = {r.model_id: r for r in res}
    assert by["frontier-xl"].by_category["code"] >= by["efficient-s"].by_category["code"]
    assert any(r.pareto for r in res) and len(led) > 0


def test_controller_cycle_with_rollback(catalog, ledger):
    audit = AuditLog()
    eng = PolicyEngine(GovernancePolicy(use_case_data_class={u.name: u.data_class for u in USE_CASES},
                                        auto_approve_max_monthly_impact_usd=1e9, auto_approve_risk_levels=("low", "medium")),
                       catalog, audit)
    ctl = OptimizationController(catalog, USE_CASES, eng, audit)
    opps = ctl.run_cycle(ledger, monitor_overrides={"kb-assistant": 0.10})
    kinds = {o.kind for o in opps}
    assert {"caching", "context", "agent_design"} <= kinds
    kb = next(o for o in opps if o.use_case == "kb-assistant" and o.status in ("rolled_back", "kept"))
    assert kb.status == "rolled_back"
    assert ctl.store.current("kb-assistant")["cache_enabled"] is False
    # no change may route confidential data to an uncleared model
    for o in opps:
        if o.target_model and o.status in ("kept", "applied"):
            assert catalog[o.target_model].max_data_class >= DataClass.parse(ctl.profiles[o.use_case].data_class)
    assert audit.verify()


def test_dashboard_builds(tmp_path, ledger):
    p = build_dashboard(ledger, tmp_path / "d.html", scorecard=scorecard(unit_economics(ledger)))
    html = p.read_text()
    assert html.startswith("<!DOCTYPE html>") and "Cost per successful task" in html


def test_maturity_levels_cumulative():
    a = assess_maturity({"Tokenomics & AI FinOps": [True, False, True]})
    assert a["Tokenomics & AI FinOps"]["level"] == "crawl"
