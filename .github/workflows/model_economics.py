"""Domain 1 - Frontier Model Economics.

Choose models by what a *completed* task costs, not by list price. A cheap model
that fails often pays for retries and human escalations; an expensive model may
be over-qualified. We compare:

    expected cost per completed task =
        c * sum_{k=0..R} (1-p)^k          (attempts actually made)
      + (1-p)^(R+1) * human_cost          (escalations after R retries)

where c = cost per attempt, p = first-pass success probability, R = max retries.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..catalog import DataClass, ModelCatalog, ModelSpec


@dataclass
class TaskProfile:
    name: str
    category: str
    input_tokens: int
    output_tokens: int
    min_quality: float = 0.0              # minimum acceptable first-pass success rate
    max_latency_ms: float = float("inf")
    data_class: DataClass = DataClass.INTERNAL
    region: str | None = None
    max_retries: int = 1
    human_cost_usd: float = 2.50          # loaded cost of a person fixing a failed task
    difficulty: float = 0.0               # 0..1, see MockProvider.success_probability
    cached_fraction: float = 0.0          # share of input served from prompt cache
    weights: dict[str, float] = field(default_factory=lambda: {"cost": 0.5, "quality": 0.35, "latency": 0.15})


@dataclass
class ModelEvaluation:
    model_id: str
    eligible: bool
    reasons: list[str]
    p_success: float
    cost_per_attempt: float
    expected_attempts: float
    escalation_rate: float
    cost_per_completed_task: float
    latency_ms: float
    score: float = 0.0


def expected_success(model: ModelSpec, profile: TaskProfile) -> float:
    """Same curve the mock provider uses; swap in benchmark-measured rates when you have them."""
    return model.quality_for(profile.category) ** (1 + 3 * profile.difficulty)


def evaluate_model(model: ModelSpec, profile: TaskProfile, p_success: float | None = None) -> ModelEvaluation:
    p = expected_success(model, profile) if p_success is None else p_success
    cached = int(profile.input_tokens * profile.cached_fraction)
    c = model.cost(profile.input_tokens, profile.output_tokens, cached)
    R = profile.max_retries
    attempts = sum((1 - p) ** k for k in range(R + 1))
    escalation = (1 - p) ** (R + 1)
    cpt = c * attempts + escalation * profile.human_cost_usd

    reasons = []
    if model.max_data_class < profile.data_class:
        reasons.append(f"not cleared for {profile.data_class.name} data")
    if profile.region and profile.region not in model.regions:
        reasons.append(f"not available in region {profile.region}")
    if p < profile.min_quality:
        reasons.append(f"quality {p:.2f} < required {profile.min_quality:.2f}")
    if model.p50_latency_ms > profile.max_latency_ms:
        reasons.append(f"latency {model.p50_latency_ms:.0f}ms > {profile.max_latency_ms:.0f}ms")
    if profile.input_tokens + profile.output_tokens > model.context_window:
        reasons.append("exceeds context window")
    return ModelEvaluation(model.id, not reasons, reasons, p, c, attempts, escalation, cpt, model.p50_latency_ms)


def rank_models(catalog: ModelCatalog, profile: TaskProfile,
                measured_success: dict[str, float] | None = None) -> list[ModelEvaluation]:
    """Multi-criteria ranking among eligible models (normalized 0..1, higher is better)."""
    measured_success = measured_success or {}
    evals = [evaluate_model(m, profile, measured_success.get(m.id)) for m in catalog]
    ok = [e for e in evals if e.eligible]
    if ok:
        cmin, cmax = min(e.cost_per_completed_task for e in ok), max(e.cost_per_completed_task for e in ok)
        lmin, lmax = min(e.latency_ms for e in ok), max(e.latency_ms for e in ok)
        w = profile.weights
        for e in ok:
            cost_s = 1 - (e.cost_per_completed_task - cmin) / (cmax - cmin) if cmax > cmin else 1
            lat_s = 1 - (e.latency_ms - lmin) / (lmax - lmin) if lmax > lmin else 1
            e.score = w.get("cost", 0) * cost_s + w.get("quality", 0) * e.p_success + w.get("latency", 0) * lat_s
    return sorted(evals, key=lambda e: (not e.eligible, -e.score))


def select_model(catalog: ModelCatalog, profile: TaskProfile, **kw) -> ModelEvaluation:
    ranked = rank_models(catalog, profile, **kw)
    if not ranked or not ranked[0].eligible:
        raise ValueError(f"No eligible model for {profile.name}: " +
                         "; ".join(f"{e.model_id}: {', '.join(e.reasons)}" for e in ranked))
    return ranked[0]


@dataclass
class RouteRule:
    use_case: str
    model_id: str
    fallback: list[str] = field(default_factory=list)   # cascade on failure / low confidence
    max_input_tokens: int | None = None                  # route big prompts elsewhere
    overflow_model: str | None = None


class ModelRouter:
    """Versionable routing table: use case -> primary model + fallback cascade.

    The Governed Optimization Controller changes this table, never app code.
    """

    def __init__(self, rules: list[RouteRule], default_model: str):
        self.rules = {r.use_case: r for r in rules}
        self.default_model = default_model

    def route(self, use_case: str, input_tokens: int = 0) -> str:
        r = self.rules.get(use_case)
        if not r:
            return self.default_model
        if r.max_input_tokens and input_tokens > r.max_input_tokens and r.overflow_model:
            return r.overflow_model
        return r.model_id

    def cascade(self, use_case: str) -> list[str]:
        r = self.rules.get(use_case)
        return [r.model_id, *r.fallback] if r else [self.default_model]

    def to_dict(self) -> dict:
        return {"default_model": self.default_model,
                "rules": {k: vars(v).copy() for k, v in self.rules.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "ModelRouter":
        return cls([RouteRule(**r) for r in d["rules"].values()], d["default_model"])
