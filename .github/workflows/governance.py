"""Domain 5 - AI Governance & Risk: controls are part of the economics.

* Request-time policy (used by the FinOps gateway): data-class clearance,
  PII redaction, budget caps, per-use-case model allow-lists.
* Change-time policy (used by the optimization controller): quality tolerance,
  clearance of the new model, and approval boundaries.
* A tamper-evident, hash-chained audit log.
* Risk-adjusted cost: expected loss from incidents belongs in TCO.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..catalog import DataClass, ModelSpec

# ------------------------------------------------------------------- PII -----
_PII_PATTERNS = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "PHONE": re.compile(r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\d)"),
    "CARD": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
}


def _luhn(digits: str) -> bool:
    d = [int(c) for c in digits if c.isdigit()]
    if len(d) < 13:
        return False
    total = 0
    for i, n in enumerate(reversed(d)):
        if i % 2:
            n *= 2
            n -= 9 if n > 9 else 0
        total += n
    return total % 10 == 0


def detect_pii(text: str) -> dict[str, int]:
    found: dict[str, int] = {}
    for kind, pat in _PII_PATTERNS.items():
        matches = pat.findall(text)
        if kind == "CARD":
            matches = [m for m in matches if _luhn(m)]
        if matches:
            found[kind] = len(matches)
    return found


def redact_pii(text: str) -> str:
    text = _PII_PATTERNS["CARD"].sub(lambda m: "[CARD]" if _luhn(m.group()) else m.group(), text)
    for kind in ("EMAIL", "SSN", "PHONE"):
        text = _PII_PATTERNS[kind].sub(f"[{kind}]", text)
    return text


# --------------------------------------------------------------- decisions --
@dataclass
class Decision:
    allowed: bool = True
    reasons: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    requires_approval: bool = False
    messages: list[dict] | None = None
    model_id: str | None = None

    def deny(self, reason: str) -> "Decision":
        self.allowed = False
        self.reasons.append(reason)
        return self


@dataclass
class GovernancePolicy:
    pii_action: str = "redact"                      # redact | block | flag
    enforce_clearance: bool = True
    monthly_budget_caps: dict[str, float] = field(default_factory=dict)   # team -> USD hard cap
    budget_warn_at: float = 0.9
    use_case_allowed_models: dict[str, list[str]] = field(default_factory=dict)
    use_case_data_class: dict[str, str] = field(default_factory=dict)
    # change management
    max_quality_drop: float = 0.02                  # absolute success-rate drop tolerated
    auto_approve_max_monthly_impact_usd: float = 500.0
    auto_approve_risk_levels: tuple[str, ...] = ("low",)


class PolicyEngine:
    def __init__(self, policy: GovernancePolicy, catalog=None, audit: "AuditLog | None" = None):
        self.policy, self.catalog, self.audit = policy, catalog, audit

    # Request-time ------------------------------------------------------------
    def evaluate_request(self, model: ModelSpec, messages: list[dict], data_class: str,
                         team: str, use_case: str, ledger=None) -> Decision:
        p, d = self.policy, Decision()
        dc = DataClass.parse(p.use_case_data_class.get(use_case, data_class))

        allowed = p.use_case_allowed_models.get(use_case)
        if allowed and model.id not in allowed:
            d.deny(f"model {model.id} not approved for use case {use_case}")

        if p.enforce_clearance and model.max_data_class < dc:
            d.deny(f"model {model.id} not cleared for {dc.name} data")

        pii = {}
        for m in messages:
            for k, v in detect_pii(m.get("content", "")).items():
                pii[k] = pii.get(k, 0) + v
        if pii:
            d.flags.append("pii:" + ",".join(sorted(pii)))
            if p.pii_action == "block":
                d.deny(f"PII detected: {pii}")
            elif p.pii_action == "redact":
                d.messages = [{**m, "content": redact_pii(m.get("content", ""))} for m in messages]

        cap = p.monthly_budget_caps.get(team)
        if cap and ledger is not None and len(ledger):
            month = max(e.day for e in ledger)[:7]
            spent = sum(e.cost_usd for e in ledger if e.team == team and e.day.startswith(month))
            if spent >= cap:
                d.deny(f"team {team} monthly budget ${cap:,.2f} exhausted (spent ${spent:,.2f})")
            elif spent >= p.budget_warn_at * cap:
                d.flags.append("budget:warn")

        if self.audit and (not d.allowed or d.flags):
            self.audit.record("request_policy", {"model": model.id, "team": team, "use_case": use_case,
                                                 "allowed": d.allowed, "reasons": d.reasons, "flags": d.flags})
        return d

    # Change-time -------------------------------------------------------------
    def evaluate_change(self, change: dict) -> Decision:
        """change keys: kind, use_case, target_model?, quality_delta, monthly_impact_usd, risk"""
        p, d = self.policy, Decision()
        if change.get("quality_delta", 0.0) < -p.max_quality_drop:
            d.deny(f"quality drop {-change['quality_delta']:.3f} exceeds tolerance {p.max_quality_drop:.3f}")
        target = change.get("target_model")
        if target and self.catalog is not None:
            dc = DataClass.parse(p.use_case_data_class.get(change["use_case"], "INTERNAL"))
            if self.catalog[target].max_data_class < dc:
                d.deny(f"{target} not cleared for {dc.name} data in {change['use_case']}")
            allowed = p.use_case_allowed_models.get(change["use_case"])
            if allowed and target not in allowed:
                d.deny(f"{target} not on allow-list for {change['use_case']}")
        if (abs(change.get("monthly_impact_usd", 0)) > p.auto_approve_max_monthly_impact_usd
                or change.get("risk", "high") not in p.auto_approve_risk_levels):
            d.requires_approval = True
            d.reasons.append("outside auto-approval boundary")
        return d


# ------------------------------------------------------------------ audit ----
class AuditLog:
    """Append-only, hash-chained JSONL. Any edit to history breaks verify()."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.entries: list[dict] = []
        if self.path and self.path.exists():
            self.entries = [json.loads(line) for line in self.path.read_text().splitlines() if line]

    @staticmethod
    def _hash(entry: dict) -> str:
        body = {k: v for k, v in entry.items() if k != "hash"}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def record(self, action: str, detail: dict, actor: str = "system") -> dict:
        entry = {"seq": len(self.entries), "ts": datetime.now(timezone.utc).isoformat(),
                 "actor": actor, "action": action,
                 "detail": json.loads(json.dumps(detail, default=str)),   # snapshot: later mutation can't alter history
                 "prev": self.entries[-1]["hash"] if self.entries else "0" * 64}
        entry["hash"] = self._hash(entry)
        self.entries.append(entry)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        return entry

    def verify(self) -> bool:
        prev = "0" * 64
        for e in self.entries:
            if e["prev"] != prev or self._hash(e) != e["hash"]:
                return False
            prev = e["hash"]
        return True


# ----------------------------------------------------------- risk economics --
@dataclass
class Risk:
    name: str
    annual_probability: float       # likelihood of at least one incident per year
    impact_usd: float               # cost if it happens (fines, remediation, churn)
    control_cost_usd: float = 0.0   # annual cost of the mitigating control
    control_effectiveness: float = 0.0  # 0..1 reduction in probability


def risk_adjusted_cost(risks: list[Risk]) -> list[dict]:
    """Expected annual loss with and without controls -> is each control worth it?"""
    rows = []
    for r in risks:
        inherent = r.annual_probability * r.impact_usd
        residual = r.annual_probability * (1 - r.control_effectiveness) * r.impact_usd
        rows.append({"risk": r.name, "inherent_eal": inherent, "residual_eal": residual,
                     "control_cost": r.control_cost_usd,
                     "net_benefit": inherent - residual - r.control_cost_usd})
    return rows
