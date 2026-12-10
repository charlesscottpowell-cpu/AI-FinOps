"""Applied Project 1 - Frontier Model Economics Benchmark.

Runs candidate models over the same enterprise task suite and reports quality,
latency, token use, retries, human intervention and cost per successful task.
Works with any provider in the catalog; the default suite is synthetic so it
runs offline against the mock provider. Bring your own tasks + grader to make
it real.
"""
from __future__ import annotations

import csv
import json
import random
import statistics
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Callable

from ..catalog import ModelCatalog
from ..gateway import FinOpsGateway
from ..telemetry import Ledger


@dataclass
class BenchmarkTask:
    id: str
    category: str
    prompt: str
    expected: str
    context: str = ""
    difficulty: float = 0.0
    context_quality: float = 1.0
    expected_output_tokens: int = 120


def default_grader(output: str, expected: str) -> bool:
    return expected.strip().lower() in output.strip().lower()


def default_suite(n_per_category: int = 10, seed: int = 1) -> list[BenchmarkTask]:
    rng = random.Random(seed)
    filler = ("Policy section {i}: The parties agree that obligations survive termination for a period "
              "defined in the schedule, subject to applicable law and the limitations set out herein. ")
    spec = {
        "classification": (0.05, 20, "Classify the ticket into one of [billing, outage, access, other]: {x}", 1),
        "extraction": (0.25, 150, "Extract the renewal date and notice period from the contract: {x}", 8),
        "summarization": (0.15, 250, "Summarize the incident report for an executive in 3 bullets: {x}", 6),
        "reasoning": (0.40, 300, "Given the policy and the claim, decide approve/deny and justify: {x}", 6),
        "code": (0.35, 400, "Review this diff and identify the defect and fix: {x}", 4),
    }
    tasks = []
    for cat, (diff, out_tok, tmpl, ctx_paras) in spec.items():
        for i in range(n_per_category):
            ctx = "".join(filler.format(i=j) for j in range(ctx_paras * rng.randint(1, 3)))
            tasks.append(BenchmarkTask(
                id=f"{cat}-{i:02d}", category=cat, prompt=tmpl.format(x=f"case #{i}"),
                expected=f"ANSWER-{cat}-{i}", context=ctx,
                difficulty=min(1.0, diff + rng.uniform(-0.05, 0.1)), expected_output_tokens=out_tok))
    return tasks


@dataclass
class ModelResult:
    model_id: str
    tasks: int
    first_pass_success: float
    ai_success: float                      # succeeded within retry budget
    human_intervention_rate: float
    avg_retries: float
    avg_input_tokens: float
    avg_output_tokens: float
    p50_latency_ms: float
    p95_latency_ms: float
    ai_spend_usd: float
    cost_per_successful_task: float        # AI spend / AI successes
    cost_per_completed_task: float         # (AI spend + human cost) / tasks
    by_category: dict[str, float] = field(default_factory=dict)  # category -> ai_success
    pareto: bool = False


def run_benchmark(catalog: ModelCatalog, tasks: list[BenchmarkTask], models: list[str] | None = None,
                  trials: int = 3, max_retries: int = 1, human_cost_usd: float = 2.50,
                  grader: Callable[[str, str], bool] = default_grader,
                  gateway: FinOpsGateway | None = None) -> tuple[list[ModelResult], Ledger]:
    ledger = Ledger()
    gw = gateway or FinOpsGateway(catalog, ledger)
    gw.ledger = ledger
    results = []
    for model_id in models or catalog.ids():
        first, ok, human, retries, lat, inp, out = 0, 0, 0, 0, [], [], []
        cat_ok: dict[str, list[int]] = {}
        n = 0
        spend_before = ledger.total_cost
        for trial in range(trials):
            for t in tasks:
                n += 1
                msgs = [{"role": "system", "content": "You are an enterprise assistant. Be precise."},
                        {"role": "user", "content": (t.context + "\n\n" + t.prompt).strip()}]
                success = False
                for attempt in range(max_retries + 1):
                    res, ev = gw.complete(model_id, msgs, max_tokens=4 * t.expected_output_tokens,
                                          use_case=f"bench:{t.category}", task_category=t.category,
                                          attempt=attempt, trace_id=f"{model_id}-{t.id}-{trial}",
                                          metadata={"oracle": t.expected, "difficulty": t.difficulty,
                                                    "context_quality": t.context_quality, "trial": trial,
                                                    "expected_output_tokens": t.expected_output_tokens})
                    lat.append(res.latency_ms)
                    inp.append(res.input_tokens)
                    out.append(res.output_tokens)
                    if res.ok and grader(res.text, t.expected):
                        success = True
                        first += attempt == 0
                        break
                    retries += attempt < max_retries
                ev.success = success
                ok += success
                human += not success
                cat_ok.setdefault(t.category, []).append(int(success))
        spend = ledger.total_cost - spend_before
        lat_sorted = sorted(lat)
        results.append(ModelResult(
            model_id=model_id, tasks=n, first_pass_success=first / n, ai_success=ok / n,
            human_intervention_rate=human / n, avg_retries=retries / n,
            avg_input_tokens=statistics.mean(inp), avg_output_tokens=statistics.mean(out),
            p50_latency_ms=statistics.median(lat), p95_latency_ms=lat_sorted[int(0.95 * (len(lat) - 1))],
            ai_spend_usd=spend, cost_per_successful_task=spend / ok if ok else float("inf"),
            cost_per_completed_task=(spend + human * human_cost_usd) / n,
            by_category={c: sum(v) / len(v) for c, v in cat_ok.items()}))
    _mark_pareto(results)
    return results, ledger


def _mark_pareto(results: list[ModelResult]) -> None:
    """Non-dominated on (lower cost per completed task, higher AI success)."""
    for r in results:
        r.pareto = not any(o is not r and o.cost_per_completed_task <= r.cost_per_completed_task
                           and o.ai_success >= r.ai_success
                           and (o.cost_per_completed_task < r.cost_per_completed_task or o.ai_success > r.ai_success)
                           for o in results)


def to_markdown(results: list[ModelResult]) -> str:
    hdr = ("| Model | 1st-pass | AI success | Human % | Retries/task | p50 ms | Tokens in/out | "
           "$/successful task | $/completed task | Pareto |\n|---|---|---|---|---|---|---|---|---|---|\n")
    rows = "".join(
        f"| {r.model_id} | {r.first_pass_success:.1%} | {r.ai_success:.1%} | {r.human_intervention_rate:.1%} | "
        f"{r.avg_retries:.2f} | {r.p50_latency_ms:,.0f} | {r.avg_input_tokens:,.0f}/{r.avg_output_tokens:,.0f} | "
        f"${r.cost_per_successful_task:.4f} | ${r.cost_per_completed_task:.4f} | {'yes' if r.pareto else ''} |\n"
        for r in sorted(results, key=lambda r: r.cost_per_completed_task))
    cats = sorted({c for r in results for c in r.by_category})
    cat_tbl = "\n| Model | " + " | ".join(cats) + " |\n|---|" + "---|" * len(cats) + "\n" + "".join(
        f"| {r.model_id} | " + " | ".join(f"{r.by_category.get(c, 0):.0%}" for c in cats) + " |\n" for r in results)
    return hdr + rows + "\nAI success by task category:\n" + cat_tbl


def save_results(results: list[ModelResult], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps([asdict(r) for r in results], indent=2))
    (out / "benchmark.md").write_text(to_markdown(results))
    with open(out / "benchmark.csv", "w", newline="") as f:
        rows = [{k: v for k, v in asdict(r).items() if k != "by_category"} for r in results]
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
