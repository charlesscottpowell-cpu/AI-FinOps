"""AI Garage - AI FinOps: Engineering the Economics of Enterprise AI.

Reference framework covering six connected domains:
  1. Frontier Model Economics            -> aifinops.domains.model_economics
  2. Tokenomics & AI FinOps              -> aifinops.domains.tokenomics
  3. AI Architecture & Orchestration     -> aifinops.domains.orchestration
  4. Data Services & Context Engineering -> aifinops.domains.context
  5. AI Governance & Risk                -> aifinops.domains.governance
  6. AI Project Economics & Value        -> aifinops.domains.value
plus the operating model (aifinops.operating_model) and three applied projects
(aifinops.projects.benchmark / dashboard / controller).
"""
from .catalog import DataClass, ModelCatalog, ModelSpec, default_catalog
from .gateway import FinOpsGateway, PolicyBlocked
from .telemetry import Ledger, UsageEvent

__version__ = "0.1.0"
__all__ = ["DataClass", "ModelCatalog", "ModelSpec", "default_catalog", "FinOpsGateway",
           "PolicyBlocked", "Ledger", "UsageEvent"]
