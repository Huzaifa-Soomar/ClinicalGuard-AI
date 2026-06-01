# agent/__init__.py
# ============================================================
# ClinicalGuard AI — Agent Package
# Exports the core pipeline and sub-clients so that other
# modules can import cleanly from `agent`.
# ============================================================

from agent.pipeline import ClinicalGuardPipeline
from agent.arize_client import ArizeClient
from agent.gemini_client import GeminiClient
from agent.alert_engine import AlertEngine

__all__ = [
    "ClinicalGuardPipeline",
    "ArizeClient",
    "GeminiClient",
    "AlertEngine",
]
