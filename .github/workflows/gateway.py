"""The FinOps gateway: one choke point where every model call is
policy-checked, metered, priced and written to the ledger.

    gw = FinOpsGateway(catalog, ledger, policy_engine=engine)
    res = gw.complete("frontier-l", messages, use_case="claims-triage", team="ops")

This is the integration seam for real applications: route all LLM traffic
through it (or emit equivalent UsageEvents from your existing proxy/OTel spans).
"""
from __future__ import annotations

import uuid

from .catalog import ModelCatalog
from .providers import Provider, get_provider
from .providers.base import CompletionResult
from .telemetry import Ledger, UsageEvent


class PolicyBlocked(RuntimeError):
    def __init__(self, decision):
        super().__init__("; ".join(decision.reasons))
        self.decision = decision


class FinOpsGateway:
    def __init__(self, catalog: ModelCatalog, ledger: Ledger | None = None,
                 providers: dict[str, Provider] | None = None, policy_engine=None):
        self.catalog = catalog
        self.ledger = ledger if ledger is not None else Ledger()
        self._providers = dict(providers or {})
        self.policy_engine = policy_engine

    def provider_for(self, model_id: str) -> Provider:
        spec = self.catalog[model_id]
        if spec.provider not in self._providers:
            self._providers[spec.provider] = get_provider(spec.provider)
        return self._providers[spec.provider]

    def complete(self, model_id: str, messages: list[dict], *, max_tokens: int = 1024,
                 use_case: str = "default", team: str = "default", app: str = "default",
                 task_category: str = "general", data_class: str = "INTERNAL",
                 trace_id: str | None = None, attempt: int = 0, metadata: dict | None = None,
                 ) -> tuple[CompletionResult, UsageEvent]:
        flags: list[str] = []
        if self.policy_engine is not None:
            decision = self.policy_engine.evaluate_request(
                model=self.catalog[model_id], messages=messages, data_class=data_class,
                team=team, use_case=use_case, ledger=self.ledger)
            if not decision.allowed:
                raise PolicyBlocked(decision)
            messages = decision.messages or messages      # e.g. PII-redacted
            model_id = decision.model_id or model_id      # e.g. re-routed
            flags = decision.flags

        spec = self.catalog[model_id]
        md = {"attempt": attempt, "category": task_category, **(metadata or {})}
        result = self.provider_for(model_id).complete(spec, messages, max_tokens=max_tokens, metadata=md)
        event = UsageEvent(
            model_id=model_id, input_tokens=result.input_tokens, output_tokens=result.output_tokens,
            cached_input_tokens=result.cached_input_tokens,
            cost_usd=spec.cost(result.input_tokens, result.output_tokens, result.cached_input_tokens),
            latency_ms=result.latency_ms, attempt=attempt, app=app, team=team, use_case=use_case,
            task_category=task_category, data_class=data_class, policy_flags=flags,
            trace_id=trace_id or uuid.uuid4().hex[:12])
        self.ledger.append(event)
        return result, event
