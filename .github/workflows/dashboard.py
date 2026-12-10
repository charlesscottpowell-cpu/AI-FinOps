"""Applied Project 2 - AI FinOps & Tokenomics Dashboard.

Builds a single self-contained HTML file (no dependencies, no network) from the
ledger plus optional benchmark, controller, budget and governance results.
Provider-neutral: anything that produces UsageEvents can feed it.
"""
from __future__ import annotations

import html
import json
from datetime import date
from pathlib import Path

from ..domains.tokenomics import BudgetStatus, daily_spend, unit_economics, unit_economics_by
from ..telemetry import Ledger

SERIES = ["--s1", "--s2", "--s3", "--s4", "--s5"]


def _e(x) -> str:
    return html.escape(str(x))


def _money(v: float, digits: int = 0) -> str:
    if v == float("inf"):
        return "n/a"
    return f"${v:,.{digits}f}"


def _tile(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="tile"><div class="tl">{_e(label)}</div><div class="tv">{_e(value)}</div>'
            f'<div class="ts">{_e(sub)}</div></div>')


def _stacked_daily(ledger: Ledger, key: str = "use_case") -> str:
    data = daily_spend(ledger, by=key)
    series = sorted({s for d in data.values() for s in d})
    totals = {d: sum(v.values()) for d, v in data.items()}
    top = max(totals.values()) if totals else 1
    # nice axis max
    step = 10 ** max(0, len(str(int(top))) - 1)
    ymax = (int(top / step) + 1) * step
    W, H, L, B, T, R = 760, 260, 52, 28, 10, 8
    pw, ph = W - L - R, H - T - B
    n = len(data)
    slot = pw / max(n, 1)
    bw = max(3, slot - 3)
    parts = []
    for i in range(5):  # grid
        y = T + ph - ph * i / 4
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                     f'<text x="{L - 6}" y="{y + 4:.1f}" class="axis" text-anchor="end">${ymax * i / 4:,.0f}</text>')
    for j, (day, vals) in enumerate(data.items()):
        x = L + j * slot + (slot - bw) / 2
        y = T + ph
        segs = [(s, vals.get(s, 0.0)) for s in series if vals.get(s, 0.0) > 0]
        tip = f"{day}<br>" + "<br>".join(f"{_e(s)}: {_money(v, 2)}" for s, v in segs) + f"<br><b>Total {_money(totals[day], 2)}</b>"
        for k, (s, v) in enumerate(segs):
            h = ph * v / ymax
            gap = 1 if k < len(segs) - 1 else 0
            top_seg = k == len(segs) - 1
            r = 'rx="2"' if top_seg and h > 4 else ""
            parts.append(f'<rect x="{x:.1f}" y="{y - h + gap:.1f}" width="{bw:.1f}" height="{max(h - gap, 0.5):.1f}" '
                         f'{r} style="fill:var({SERIES[series.index(s) % 5]})"/>')
            y -= h
        parts.append(f'<rect x="{L + j * slot:.1f}" y="{T}" width="{slot:.1f}" height="{ph}" class="hit" data-tip="{_e(tip)}"/>')
        if j % 5 == 0 or j == n - 1:
            parts.append(f'<text x="{L + j * slot + slot / 2:.1f}" y="{H - 8}" class="axis" text-anchor="middle">{day[5:]}</text>')
    legend = "".join(f'<span class="lg"><i style="background:var({SERIES[i % 5]})"></i>{_e(s)}</span>'
                     for i, s in enumerate(series))
    table = ("<details><summary>Show as table</summary><table><tr><th>Day</th>" +
             "".join(f"<th>{_e(s)}</th>" for s in series) + "<th>Total</th></tr>" +
             "".join(f"<tr><td>{d}</td>" + "".join(f"<td>{_money(v.get(s, 0), 2)}</td>" for s in series) +
                     f"<td>{_money(totals[d], 2)}</td></tr>" for d, v in data.items()) + "</table></details>")
    return (f'<div class="legend">{legend}</div><svg viewBox="0 0 {W} {H}" class="chart" role="img" '
            f'aria-label="Daily AI spend by use case">{"".join(parts)}</svg>{table}')


def _hbar(rows: list[tuple[str, float]], fmt=lambda v: _money(v, 4), label: str = "") -> str:
    W, row_h, L, R = 760, 30, 170, 90
    H = row_h * len(rows) + 8
    vmax = max((v for _, v in rows if v != float("inf")), default=1) or 1
    parts = []
    for i, (name, v) in enumerate(rows):
        y = 4 + i * row_h
        w = (W - L - R) * (v / vmax if v != float("inf") else 0)
        parts.append(f'<text x="{L - 8}" y="{y + 19}" class="lbl" text-anchor="end">{_e(name)}</text>'
                     f'<rect x="{L}" y="{y + 6}" width="{max(w, 1):.1f}" height="18" rx="3" style="fill:var(--s1)"/>'
                     f'<text x="{L + w + 6:.1f}" y="{y + 19}" class="val">{_e(fmt(v))}</text>'
                     f'<rect x="0" y="{y}" width="{W}" height="{row_h}" class="hit" data-tip="{_e(name)}: {_e(fmt(v))}"/>')
    return f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="{_e(label)}">{"".join(parts)}</svg>'


def _status_chip(status: str) -> str:
    icon = {"ok": "✓", "on_target": "✓", "kept": "✓", "watch": "!", "near": "!", "pending_approval": "…",
            "at_risk": "▲", "off_target": "▲", "rejected": "✕", "over": "✕", "rolled_back": "↺"}.get(status, "•")
    cls = {"ok": "good", "on_target": "good", "kept": "good", "watch": "warn", "near": "warn",
           "pending_approval": "warn", "at_risk": "serious", "off_target": "serious",
           "rejected": "crit", "over": "crit", "rolled_back": "serious"}.get(status, "neutral")
    return f'<span class="chip {cls}">{icon} {_e(status.replace("_", " "))}</span>'


def build_dashboard(ledger: Ledger, out_path: str | Path, *, title: str = "AI FinOps & Tokenomics Dashboard",
                    benchmark=None, opportunities: list[dict] | None = None,
                    budgets: list[BudgetStatus] | None = None, scorecard=None,
                    audit_verified: bool | None = None, simulated: bool = True) -> Path:
    overall = unit_economics(ledger, "all")
    by_uc = unit_economics_by(ledger, "use_case")
    days = sorted({e.day for e in ledger})
    flags: dict[str, int] = {}
    for e in ledger:
        for f in e.policy_flags:
            flags[f] = flags.get(f, 0) + 1

    tiles = "".join([
        _tile("AI spend", _money(overall.spend_usd), f"{days[0]} to {days[-1]}"),
        _tile("Cost per successful task", _money(overall.cost_per_successful_task, 4),
              f"{overall.successful_tasks:,} successful tasks"),
        _tile("Task success rate", f"{overall.success_rate:.1%}", f"{overall.human_intervention_rate:.1%} need a human"),
        _tile("Spend on failed tasks", _money(overall.failed_task_spend_usd),
              f"{overall.failed_task_spend_usd / overall.spend_usd:.1%} of spend"),
        _tile("Cache hit rate", f"{overall.cache_hit_rate:.1%}", "share of input tokens"),
        _tile("Value per $1", f"{overall.value_to_cost:.1f}x", f"{_money(overall.value_usd)} attributed value"),
    ])

    uc_rows = "".join(
        f"<tr><td>{_e(u.group)}</td><td>{_money(u.spend_usd)}</td><td>{u.tasks:,}</td><td>{u.success_rate:.1%}</td>"
        f"<td>{_money(u.cost_per_successful_task, 4)}</td><td>{u.tokens_per_successful_task:,.0f}</td>"
        f"<td>{u.cache_hit_rate:.0%}</td><td>{u.retry_spend_share:.1%}</td><td>{_money(u.failed_task_spend_usd)}</td>"
        f"<td>{u.p95_latency_ms:,.0f}</td><td>{u.value_to_cost:.1f}x</td></tr>" for u in by_uc)

    sections = [f"""
<section><h2>Daily AI spend by use case</h2>
<p class="cap">Stacked daily spend. Hover a day for the breakdown. Weekends dip; the spike is a runaway agent loop.</p>
{_stacked_daily(ledger)}</section>
<section><h2>Cost per successful task by use case</h2>
<p class="cap">All AI spend (including retries and failed attempts) divided by tasks the AI completed.</p>
{_hbar(sorted([(u.group, u.cost_per_successful_task) for u in by_uc], key=lambda r: -r[1]), label="Cost per successful task")}</section>
<section><h2>Unit economics</h2><div class="scroll"><table>
<tr><th>Use case</th><th>Spend</th><th>Tasks</th><th>Success</th><th>$/successful task</th><th>Tokens/success</th>
<th>Cache hit</th><th>Retry spend</th><th>Failed-task spend</th><th>p95 ms</th><th>Value/cost</th></tr>{uc_rows}</table></div></section>"""]

    if scorecard:
        rows = "".join(f"<tr><td>{_e(k.name)}</td><td>{_e(k.fmt.format(k.value))}</td>"
                       f"<td>{_e(k.fmt.format(k.target))}</td><td>{_status_chip(k.status)}</td></tr>" for k in scorecard)
        sections.append(f"<section><h2>KPI scorecard</h2><table><tr><th>KPI</th><th>Actual</th><th>Target</th>"
                        f"<th>Status</th></tr>{rows}</table></section>")

    if budgets:
        rows = "".join(
            f"<tr><td>{_e(b.scope)}</td><td>{_money(b.budget_usd)}</td><td>{_money(b.spent_usd)}</td>"
            f"<td>{_money(b.forecast_usd)}</td><td><div class='meter'><div style='width:{min(b.forecast_utilization, 1.5) / 1.5 * 100:.0f}%'></div>"
            f"<span class='tick' style='left:{100 / 1.5:.1f}%'></span></div> {b.forecast_utilization:.0%}</td>"
            f"<td>{_status_chip(b.status)}</td></tr>" for b in budgets)
        sections.append(f"<section><h2>Budgets (month to date)</h2><p class='cap'>Meter shows forecast month-end spend; "
                        f"the tick marks 100% of budget.</p><table><tr><th>Team</th><th>Budget</th><th>Spent</th>"
                        f"<th>Forecast</th><th>Forecast vs budget</th><th>Status</th></tr>{rows}</table></section>")

    if benchmark:
        rows = "".join(
            f"<tr><td>{_e(r.model_id)}{' ★' if r.pareto else ''}</td><td>{r.first_pass_success:.1%}</td>"
            f"<td>{r.ai_success:.1%}</td><td>{r.human_intervention_rate:.1%}</td><td>{r.avg_retries:.2f}</td>"
            f"<td>{r.p50_latency_ms:,.0f}</td><td>{_money(r.cost_per_successful_task, 4)}</td>"
            f"<td>{_money(r.cost_per_completed_task, 4)}</td></tr>"
            for r in sorted(benchmark, key=lambda r: r.cost_per_completed_task))
        sections.append(f"<section><h2>Frontier model economics benchmark</h2><p class='cap'>★ = Pareto-efficient on "
                        f"cost per completed task (incl. human fallback) vs AI success.</p><div class='scroll'><table>"
                        f"<tr><th>Model</th><th>1st pass</th><th>AI success</th><th>Human</th><th>Retries/task</th>"
                        f"<th>p50 ms</th><th>$/successful</th><th>$/completed</th></tr>{rows}</table></div></section>")

    if opportunities:
        rows = "".join(
            f"<tr><td>{_e(o['id'])}</td><td>{_e(o['kind'])}</td><td class='wrap'>{_e(o['description'])}"
            f"<div class='note'>{_e('; '.join(o['notes']))}</div></td>"
            f"<td>{_money(o['monthly_savings_usd'])}</td><td>{o['quality_delta']:+.1%}</td>"
            f"<td>{_status_chip(o['status'])}</td></tr>"
            for o in sorted(opportunities, key=lambda o: -o["monthly_savings_usd"]))
        applied = sum(o["monthly_savings_usd"] for o in opportunities if o["status"] == "kept")
        sections.append(f"<section><h2>Governed optimization controller</h2><p class='cap'>Projected monthly savings "
                        f"from shadow replay. Kept changes: {_money(applied)}/month.</p><div class='scroll'><table>"
                        f"<tr><th>ID</th><th>Type</th><th>Change</th><th>Savings/mo</th><th>Quality Δ</th><th>Status</th></tr>{rows}</table></div></section>")

    gov = "".join(f"<tr><td>{_e(k)}</td><td>{v:,}</td></tr>" for k, v in sorted(flags.items()))
    audit = ("" if audit_verified is None else
             f"<p>Audit log hash chain: {_status_chip('ok' if audit_verified else 'over')}</p>")
    sections.append(f"<section><h2>Governance</h2>{audit}<table><tr><th>Policy flag</th><th>Requests</th></tr>"
                    f"{gov or '<tr><td>none</td><td>0</td></tr>'}</table></section>")

    badge = '<span class="badge">Simulated data</span>' if simulated else ""
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{_e(title)}</title>
<style>
.viz-root{{color-scheme:light;--bg:#f7f7f5;--surface-1:#fff;--text-primary:#191919;--text-secondary:#666;--grid:#e6e6e6;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--good:#0aac23;--warn:#fbb315;--serious:#f18a59;--crit:#dc3c3d}}
@media (prefers-color-scheme:dark){{:root:where(:not([data-theme="light"])) .viz-root{{color-scheme:dark;--bg:#111;--surface-1:#191919;
--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2e2e2e;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b}}}}
*{{box-sizing:border-box}}body{{margin:0}}
.viz-root{{font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;background:var(--bg);color:var(--text-primary);padding:28px;min-height:100vh}}
.wrap{{max-width:1120px;margin:0 auto}}h1{{font-size:24px;margin:0 0 4px}}h2{{font-size:16px;margin:0 0 4px}}
.sub{{color:var(--text-secondary);margin-bottom:20px}}.badge{{font-size:12px;border:1px solid var(--text-secondary);border-radius:10px;padding:1px 8px;margin-left:8px;color:var(--text-secondary);vertical-align:middle}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px;margin-bottom:16px}}
.tile,section{{background:var(--surface-1);border-radius:10px;padding:14px 16px;box-shadow:0 1px 2px rgba(0,0,0,.06)}}
.tl{{color:var(--text-secondary);font-size:12px}}.tv{{font-size:24px;font-weight:600;margin:2px 0}}.ts{{color:var(--text-secondary);font-size:12px}}
section{{margin-bottom:16px}}.cap{{color:var(--text-secondary);margin:0 0 10px;font-size:13px}}
.chart{{width:100%;height:auto;display:block}}.grid{{stroke:var(--grid);stroke-width:1}}
.axis{{fill:var(--text-secondary);font-size:11px}}.lbl{{fill:var(--text-primary);font-size:12px}}.val{{fill:var(--text-secondary);font-size:12px}}
.hit{{fill:transparent}}.hit:hover{{fill:var(--text-primary);fill-opacity:.05}}
.legend{{display:flex;flex-wrap:wrap;gap:14px;margin-bottom:6px;font-size:12px;color:var(--text-primary)}}.lg i{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--grid);white-space:nowrap}}
th{{color:var(--text-secondary);font-weight:500}}td.wrap{{white-space:normal;min-width:320px}}.note{{color:var(--text-secondary);font-size:12px;margin-top:2px}}.scroll{{overflow-x:auto}}
details{{margin-top:8px;font-size:12px;color:var(--text-secondary)}}details table{{margin-top:6px}}
.chip{{font-size:12px;padding:1px 8px;border-radius:10px;border:1px solid;white-space:nowrap}}
.chip.good{{border-color:var(--good)}}.chip.warn{{border-color:var(--warn)}}.chip.serious{{border-color:var(--serious)}}.chip.crit{{border-color:var(--crit)}}.chip.neutral{{border-color:var(--grid)}}
.meter{{display:inline-block;position:relative;width:120px;height:8px;background:var(--grid);border-radius:4px;vertical-align:middle;margin-right:6px}}
.meter div{{height:100%;background:var(--s1);border-radius:4px}}.meter .tick{{position:absolute;top:-3px;width:2px;height:14px;background:var(--text-primary)}}
#tip{{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--grid);border-radius:8px;padding:8px 10px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.15);display:none;z-index:9}}
</style></head><body><div class="viz-root"><div class="wrap">
<h1>{_e(title)}{badge}</h1><div class="sub">{len(ledger):,} usage events · {overall.tasks:,} tasks · {len(by_uc)} use cases · generated {date.today().isoformat()}</div>
<div class="tiles">{tiles}</div>{"".join(sections)}
<p class="cap">Prices in the default catalog are illustrative. Replace with negotiated rates for real decisions.</p>
</div><div id="tip"></div></div>
<script>
const tip=document.getElementById('tip');
document.addEventListener('mousemove',e=>{{const t=e.target.closest('[data-tip]');if(!t){{tip.style.display='none';return}}
tip.innerHTML=t.getAttribute('data-tip');tip.style.display='block';const r=tip.getBoundingClientRect();
let x=e.clientX+14,y=e.clientY+14;if(x+r.width>innerWidth)x=e.clientX-r.width-14;if(y+r.height>innerHeight)y=e.clientY-r.height-14;
tip.style.left=x+'px';tip.style.top=y+'px';}});
</script></body></html>"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc)
    return out
