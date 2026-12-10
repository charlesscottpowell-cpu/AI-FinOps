[README.md](https://github.com/user-attachments/files/36186377/README.md)
# The AI Garage: AI FinOps Blueprint

**Engineering the Economics of Enterprise AI. A reference framework with sample code.**

AI FinOps is about getting the most business value from every AI dollar, not only about spending less. Quality, reliability, security and governance still have to hold. This repo turns the series' six domains and three applied projects into working, provider-neutral Python. It has no required dependencies and runs fully offline on simulated telemetry. Pluggable adapters connect it to OpenAI, Anthropic, Amazon Bedrock or your own provider.

```bash
python -m aifinops demo --out out        # simulate -> benchmark -> optimize -> dashboard (about 7 seconds)
open out/dashboard.html
python -m pytest -q                       # 21 tests
PYTHONPATH=. python examples/ep04_agentic_economics.py
```

## Architecture

```
               ┌──────────────── applications / agents ────────────────┐
               ▼                                                       │
     ┌───────────────────┐  policy check (clearance, PII, budgets, allow-lists)
     │  FinOpsGateway    │──────────────────────────► PolicyEngine ──► AuditLog (hash-chained)
     │  gateway.py       │  provider call (mock | openai | anthropic | bedrock | yours)
     └─────────┬─────────┘
               │ UsageEvent (tokens, cost, latency, outcome, value, trace_id, team, use case)
               ▼
          ┌─────────┐       ┌──────────────── six domains ────────────────┐
          │ Ledger  │──────►│ model_economics · tokenomics · orchestration │
          └─────────┘       │ context · governance · value                 │
               │            └──────────────────────────────────────────────┘
               ▼
   ┌────────────────────┬─────────────────────────┬─────────────────────────────┐
   │ Benchmark          │ Dashboard               │ Optimization Controller     │
   │ (model selection)  │ (provider-neutral view) │ detect→evaluate→govern→     │
   │                    │                         │ approve→apply→monitor→      │
   │                    │                         │ rollback→audit              │
   └────────────────────┴─────────────────────────┴─────────────────────────────┘
```

Everything rests on one record, `UsageEvent`. Events that belong to the same business task share a `trace_id`. That link is what lets the framework report **cost per successful task** instead of cost per call.

## Six domains → modules

| # | Domain | Module | What it gives you |
|---|---|---|---|
| 1 | Frontier Model Economics | `domains/model_economics.py` | Expected cost per *completed* task (retries + human escalation), eligibility (data clearance, region, latency, quality floor), multi-criteria ranking, versionable `ModelRouter` with fallback cascade |
| 2 | Tokenomics & AI FinOps | `domains/tokenomics.py` | Unit economics: cost per successful task, failed-task spend, retry share, cache hit rate, tokens per success, value per $; daily spend; budget forecasts |
| 3 | Architecture & Orchestration | `domains/orchestration.py` | Agent architecture simulator (full history / sliding summary / plan-execute / handoffs), trace analysis, `ExecutionGuard` (step, cost, retry, loop limits) |
| 4 | Data Services & Context Engineering | `domains/context.py` | BM25 retriever, `ContextPacker` (dedupe, relevance floor, freshness, classification, token budget by relevance-per-token), savings and context precision |
| 5 | Governance & Risk | `domains/governance.py` | PII detection/redaction (Luhn-checked cards), request-time and change-time policy, approval boundaries, tamper-evident audit log, risk-adjusted cost of controls |
| 6 | Project Economics & Value | `domains/value.py` | Lifecycle TCO vs adoption S-curve benefits, NPV/ROI/IRR/payback, sensitivity (tornado), stage gates fed by measured unit economics |
| – | Operating Model | `operating_model.py` | Crawl/walk/run maturity per domain, KPI scorecard vs targets, operating cadence |

## Three applied projects

**Frontier Model Economics Benchmark** (`projects/benchmark.py`) runs every catalog model on the same task suite. For each model it reports first-pass and final success, human-intervention rate, retries, p50/p95 latency, tokens, cost per successful task, cost per completed task, and Pareto efficiency. It also breaks results down by task category. To use it for real, swap in your own `BenchmarkTask`s and grader.

**AI FinOps & Tokenomics Dashboard** (`projects/dashboard.py`) is one self-contained HTML file with no external requests. It covers KPI tiles, daily spend by use case, cost per successful task, unit economics, the KPI scorecard, budget forecasts, the benchmark, controller decisions and governance flags. It supports light/dark mode, hover tooltips and a table view.

**Governed AI Optimization Controller** (`projects/controller.py`) finds five kinds of opportunity: **routing**, **context packing**, **prompt caching**, **output caps** and **agent memory design**. For each one it:

1. Shadow-replays a paired baseline vs. candidate.
2. Checks the change against policy: quality tolerance, data clearance and allow-lists.
3. Auto-approves the change only if it falls inside the boundary. Otherwise it asks an approver.
4. Applies the change as a new config version.
5. Monitors the change and **rolls back automatically** on regression.

Every step is written to the audit log.

## Eight episodes → examples

| Episode | Script | Demonstrates |
|---|---|---|
| 01 The New Economics of AI | `ep01_new_economics.py` | Same bill, very different unit economics |
| 02 Frontier Model Economics | `ep02_model_economics.py` | Ranking by cost per completed task; clearance; benchmark; router |
| 03 Tokenomics | `ep03_tokenomics.py` | Gateway metering, unit economics by team, budget forecast |
| 04 Agentic AI Economics | `ep04_agentic_economics.py` | Cost curves of 4 agent designs at 4/8/16 steps; guardrails stopping a loop |
| 05 Data Services & Context Eng. | `ep05_context_engineering.py` | Retrieve→dedupe→filter→pack; precision and $ saved |
| 06 AI Governance & Risk | `ep06_governance_risk.py` | Clearance blocks, PII redaction, budget cutoff, tamper detection, risk-adjusted cost |
| 07 AI Project Economics | `ep07_project_economics.py` | NPV/ROI/payback, sensitivity, stage gates from telemetry |
| 08 Operating Model | `ep08_operating_model.py` | Inform → Optimize → Operate loop, maturity, cadence |

## Going from simulated to real

1. **Catalog.** Copy `config/models.example.json` and fill in your model IDs and negotiated prices. Load it with `ModelCatalog.from_json(...)`. The prices in `default_catalog()` are illustrative. They show realistic ratios between tiers, not current list prices.
2. **Providers.** `pip install aifinops[openai,anthropic,bedrock]`. Set `provider` per catalog entry. To add another provider, use `register_provider("vertex", factory)`.
3. **Telemetry.** Route traffic through `FinOpsGateway`, or map your existing proxy/OpenTelemetry spans to `UsageEvent`. Set `success` and `business_value_usd` on the last event of each trace. Outcome data is what turns spend reporting into unit economics.
4. **Controller.** Replace `ShadowEvaluator.replay` with an offline eval on logged prompts or a canary slice. Feed real post-change success into `monitor()`. Wire `approver` to your ticketing or chat-ops approval.
5. **Benchmark.** Replace `default_suite()` with your own tasks and a grader: exact-match, schema validation, or an LLM judge.

## Layout

```
aifinops/
  catalog.py  telemetry.py  tokens.py  gateway.py  simulate.py  operating_model.py  __main__.py
  providers/  base.py  mock.py  adapters.py (OpenAI, Anthropic, Bedrock)
  domains/    model_economics.py  tokenomics.py  orchestration.py  context.py  governance.py  value.py
  projects/   benchmark.py  dashboard.py  controller.py
examples/     ep01 … ep08
tests/        test_framework.py
config/       models.example.json
```
