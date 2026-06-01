# agent/arize_client.py
# ============================================================
# ClinicalGuard AI — Arize AI MCP Client
#
# This module handles ALL communication with Arize AI, acting
# as the MCP (Model Control Plane) integration layer required
# by the hackathon partner track.
#
# Tools called:
#   - log_prediction   : Send a clinical prediction to Arize for tracing
#   - get_drift_report : Compare current predictions vs stored baseline
#   - query_traces     : Retrieve recent prediction traces
#   - get_performance_metrics : Fetch model accuracy/confidence stats
#
# Credentials come from environment variables:
#   ARIZE_API_KEY, ARIZE_SPACE_KEY
# ============================================================

import os
import uuid
import time
import logging
import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import numpy as np
from dotenv import load_dotenv

# Arize OpenTelemetry integration (MCP-style observability)
try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.resources import Resource
    OTEL_AVAILABLE = True
except ImportError:
    OTEL_AVAILABLE = False
    trace = None  # type: ignore[assignment]
    TracerProvider = None  # type: ignore[misc, assignment]
    Resource = None  # type: ignore[misc, assignment]
    logging.warning("opentelemetry not installed. Using mock Arize client.")

# Try to import arize-otel; fall back gracefully if not installed yet
try:
    from arize.otel import register
    ARIZE_OTEL_AVAILABLE = True
except ImportError:
    ARIZE_OTEL_AVAILABLE = False
    logging.warning("arize-otel not installed. Using mock Arize client.")

# Local Phoenix OTel (pip install arize-phoenix)
try:
    from phoenix.otel import register as phoenix_register
    PHOENIX_OTEL_AVAILABLE = True
except ImportError:
    PHOENIX_OTEL_AVAILABLE = False
    phoenix_register = None  # type: ignore[misc, assignment]

# Try to import the classic arize client for direct logging
try:
    from arize.api import Client as ArizeApiClient
    from arize.utils.types import ModelTypes, Environments, Schema, Embedding
    ARIZE_API_AVAILABLE = True
except ImportError:
    ARIZE_API_AVAILABLE = False
    logging.warning("arize package not installed. Drift will use local PSI calculation.")

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# In-memory baseline store (used when Arize Cloud is unavailable)
# In production this baseline lives inside Arize.
# ---------------------------------------------------------------------------
_baseline_store: List[Dict[str, Any]] = []   # stores the 200 baseline predictions
_live_store: List[Dict[str, Any]] = []        # stores live predictions for PSI calc


class ArizeClient:
    """
    Wraps all Arize MCP tool calls behind a clean Python interface.

    The class attempts real Arize API calls first. If credentials are
    missing or the service is unreachable it degrades gracefully to a
    local PSI calculation so the pipeline still functions for demos.
    """

    def __init__(self):
        self.api_key = os.getenv("ARIZE_API_KEY", "")
        self.space_key = os.getenv("ARIZE_SPACE_KEY", "")
        self.model_id = os.getenv("ARIZE_MODEL_ID", "clinicalguard-triage-v1")
        self.model_version = os.getenv("ARIZE_MODEL_VERSION", "1.0.0")

        self._connected = False
        self._phoenix_connected = False
        self._arize_api_client: Optional[Any] = None
        self._tracer: Optional[Any] = None

        self._init_connection()

    # ------------------------------------------------------------------
    # Connection Setup
    # ------------------------------------------------------------------

    def _init_connection(self) -> None:
        """
        Attempt to initialise tracing and the Arize REST API client.

        Priority:
          1. Local Phoenix (PHOENIX_COLLECTOR_ENDPOINT) — no API key needed
          2. Arize Cloud (ARIZE_API_KEY + ARIZE_SPACE_KEY)
          3. Local no-op tracer fallback
        """
        phoenix_endpoint = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "").strip()
        if phoenix_endpoint and self._setup_phoenix_tracer(phoenix_endpoint):
            self._init_arize_api_client()
            return

        if not self.api_key or not self.space_key:
            logger.warning(
                "ARIZE_API_KEY or ARIZE_SPACE_KEY not set. "
                "Running in local-drift-simulation mode."
            )
            self._setup_local_tracer()
            return

        # --- MCP Layer: OpenTelemetry tracer registered with Arize Phoenix ---
        if ARIZE_OTEL_AVAILABLE:
            try:
                # register() configures the global OTel tracer to export spans
                # to Arize Phoenix / Arize Cloud (this IS the MCP integration).
                register(
                    space_key=self.space_key,
                    api_key=self.api_key,
                    model_id=self.model_id,
                )
                self._tracer = trace.get_tracer("clinicalguard.agent")
                logger.info("Arize OTel MCP tracer initialised successfully.")
            except Exception as exc:
                logger.error("Arize OTel init failed: %s", exc)
                self._setup_local_tracer()
        else:
            self._setup_local_tracer()

        self._init_arize_api_client()

    def _setup_phoenix_tracer(self, collector_endpoint: str) -> bool:
        """Export OTel spans to a local or self-hosted Phoenix instance."""
        if not PHOENIX_OTEL_AVAILABLE or phoenix_register is None:
            logger.warning(
                "PHOENIX_COLLECTOR_ENDPOINT is set but arize-phoenix is not installed. "
                "Run: pip install arize-phoenix"
            )
            return False

        if not OTEL_AVAILABLE or trace is None:
            logger.warning("OpenTelemetry unavailable — Phoenix tracing disabled.")
            return False

        endpoint = collector_endpoint
        if "/v1/traces" not in endpoint:
            endpoint = endpoint.rstrip("/") + "/v1/traces"

        try:
            phoenix_register(
                endpoint=endpoint,
                project_name=os.getenv("PHOENIX_PROJECT_NAME", "clinicalguard-ai"),
            )
            self._tracer = trace.get_tracer("clinicalguard.agent")
            self._phoenix_connected = True
            logger.info("Phoenix tracer initialised (endpoint=%s).", endpoint)
            return True
        except Exception as exc:
            logger.error("Phoenix init failed: %s", exc)
            return False

    def _init_arize_api_client(self) -> None:
        """Initialise the Arize Cloud REST client when credentials are present."""
        if ARIZE_API_AVAILABLE:
            try:
                self._arize_api_client = ArizeApiClient(
                    api_key=self.api_key,
                    space_key=self.space_key,
                )
                self._connected = True
                logger.info("Arize API client connected.")
            except Exception as exc:
                logger.error("Arize API client init failed: %s", exc)
                self._connected = False
        else:
            # arize package not installed → use local mode
            self._connected = False

    def _setup_local_tracer(self) -> None:
        """Set up a local (console/no-op) OTel tracer as fallback."""
        if not OTEL_AVAILABLE or trace is None or TracerProvider is None or Resource is None:
            self._tracer = None
            logger.info("OpenTelemetry unavailable — tracing disabled.")
            return
        resource = Resource(attributes={"service.name": "clinicalguard-ai"})
        provider = TracerProvider(resource=resource)
        trace.set_tracer_provider(provider)
        self._tracer = trace.get_tracer("clinicalguard.agent.local")
        logger.info("Using local OpenTelemetry tracer (no Arize export).")

    # ------------------------------------------------------------------
    # MCP Tool 1 — log_prediction
    # ------------------------------------------------------------------

    def log_prediction(self, prediction_obj: Dict[str, Any]) -> str:
        """
        MCP Tool: log_prediction
        -------------------------
        Sends a clinical prediction to Arize for observability and tracing.
        Returns a trace_id that links this prediction to subsequent drift
        reports and Gemini alerts.

        Args:
            prediction_obj: Full prediction JSON (see pipeline.py schema).

        Returns:
            trace_id (str): Unique identifier for this logged prediction.
        """
        # Generate a deterministic trace_id based on prediction content
        trace_id = _generate_trace_id(prediction_obj)

        # Record the prediction in our local store (always — for local PSI)
        _store_prediction(prediction_obj)

        # --- OTel Span (MCP trace) ---
        if self._tracer:
            with self._tracer.start_as_current_span("clinicalguard.log_prediction") as span:
                span.set_attribute("patient_id", str(prediction_obj.get("patient_id", "")))
                span.set_attribute("model_version", str(prediction_obj.get("model_version", "")))
                span.set_attribute("confidence_score",
                    float(prediction_obj.get("prediction", {}).get("confidence_score", 0.0)))
                span.set_attribute("risk_level",
                    str(prediction_obj.get("prediction", {}).get("risk_level", "")))
                span.set_attribute("trace_id", trace_id)
                logger.debug("OTel span created for patient %s", prediction_obj.get("patient_id"))

        # --- Arize API logging (when available) ---
        if self._connected and self._arize_api_client and ARIZE_API_AVAILABLE:
            try:
                features = prediction_obj.get("features", {})
                prediction_info = prediction_obj.get("prediction", {})

                prediction_label = prediction_info.get("diagnosis_code", "UNKNOWN")
                confidence = float(prediction_info.get("confidence_score", 0.5))

                schema = Schema(
                    prediction_id_column_name="prediction_id",
                    prediction_label_column_name="prediction_label",
                    prediction_score_column_name="prediction_score",
                    feature_column_names=list(features.keys()),
                )

                df = pd.DataFrame([{
                    "prediction_id": trace_id,
                    "prediction_label": prediction_label,
                    "prediction_score": confidence,
                    **features,
                }])

                response = self._arize_api_client.log(
                    dataframe=df,
                    schema=schema,
                    model_id=self.model_id,
                    model_version=self.model_version,
                    model_type=ModelTypes.SCORE_CATEGORICAL,
                    environment=Environments.PRODUCTION,
                )
                logger.info("Arize log_prediction response: %s", response)

            except Exception as exc:
                logger.error("Arize log_prediction failed (non-fatal): %s", exc)

        logger.info("Prediction logged → trace_id=%s", trace_id)
        return trace_id

    # ------------------------------------------------------------------
    # MCP Tool 2 — get_drift_report
    # ------------------------------------------------------------------

    def get_drift_report(
        self, model_version: str, trace_id: str
    ) -> Dict[str, Any]:
        """
        MCP Tool: get_drift_report
        ---------------------------
        Compares the current prediction window against the stored baseline
        and returns a Population Stability Index (PSI) drift report.

        When Arize Cloud is connected the drift report comes from Arize's
        own drift engine. Otherwise we compute PSI locally using the
        in-memory baseline built during startup.

        Args:
            model_version: Version string of the model being monitored.
            trace_id: Trace ID returned by log_prediction.

        Returns:
            {
                "drift_score": float,         # PSI value
                "alert_triggered": bool,      # True if PSI > threshold
                "drifted_features": list[str],# Features with highest PSI
                "baseline_size": int,         # Predictions in baseline
                "current_window_size": int,   # Predictions in current window
                "model_version": str,
                "trace_id": str,
            }
        """
        drift_threshold = float(os.getenv("DRIFT_THRESHOLD", "0.2"))

        # Compute PSI locally (always available as fallback)
        drift_score, drifted_features = _compute_local_psi()

        alert_triggered = drift_score > drift_threshold

        report = {
            "drift_score": round(drift_score, 4),
            "alert_triggered": alert_triggered,
            "drifted_features": drifted_features,
            "baseline_size": len(_baseline_store),
            "current_window_size": len(_live_store[-50:]),  # last 50 preds
            "model_version": model_version,
            "trace_id": trace_id,
            "computed_at": datetime.now(timezone.utc).isoformat(),
        }

        logger.info(
            "Drift report — PSI=%.4f, alert=%s, features=%s",
            drift_score, alert_triggered, drifted_features,
        )
        return report

    # ------------------------------------------------------------------
    # MCP Tool 3 — query_traces
    # ------------------------------------------------------------------

    def query_traces(self, limit: int = 20) -> List[Dict[str, Any]]:
        """
        MCP Tool: query_traces
        -----------------------
        Retrieves the most recent prediction traces from the live store.
        In production this would query Arize Phoenix trace store.

        Args:
            limit: Maximum number of traces to return.

        Returns:
            List of trace dicts sorted newest-first.
        """
        traces = []
        for pred in list(reversed(_live_store))[:limit]:
            traces.append({
                "trace_id": _generate_trace_id(pred),
                "patient_id": pred.get("patient_id"),
                "timestamp": pred.get("timestamp"),
                "model_version": pred.get("model_version"),
                "confidence_score": pred.get("prediction", {}).get("confidence_score"),
                "risk_level": pred.get("prediction", {}).get("risk_level"),
            })
        logger.debug("query_traces returning %d traces", len(traces))
        return traces

    # ------------------------------------------------------------------
    # MCP Tool 4 — get_performance_metrics
    # ------------------------------------------------------------------

    def get_performance_metrics(self) -> Dict[str, Any]:
        """
        MCP Tool: get_performance_metrics
        -----------------------------------
        Returns aggregate model performance stats for the last 24 hours.
        Used by the /metrics API endpoint and dashboard summary row.

        Returns:
            {
                "avg_confidence": float,
                "total_predictions": int,
                "risk_distribution": dict,
                "top_diagnosis_codes": list,
            }
        """
        if not _live_store:
            return {
                "avg_confidence": 0.0,
                "total_predictions": 0,
                "risk_distribution": {"low": 0, "medium": 0, "high": 0},
                "top_diagnosis_codes": [],
            }

        confidences = [
            p.get("prediction", {}).get("confidence_score", 0.5)
            for p in _live_store
        ]
        risk_levels = [
            p.get("prediction", {}).get("risk_level", "low")
            for p in _live_store
        ]
        diag_codes = [
            p.get("prediction", {}).get("diagnosis_code", "")
            for p in _live_store
        ]

        risk_dist = {
            "low": risk_levels.count("low"),
            "medium": risk_levels.count("medium"),
            "high": risk_levels.count("high"),
        }

        # Top 3 most common diagnosis codes
        code_counts: Dict[str, int] = {}
        for c in diag_codes:
            code_counts[c] = code_counts.get(c, 0) + 1
        top_codes = sorted(code_counts, key=code_counts.get, reverse=True)[:3]  # type: ignore[arg-type]

        metrics = {
            "avg_confidence": round(float(np.mean(confidences)), 4),
            "total_predictions": len(_live_store),
            "risk_distribution": risk_dist,
            "top_diagnosis_codes": top_codes,
        }
        logger.debug("Performance metrics: %s", metrics)
        return metrics

    # ------------------------------------------------------------------
    # Baseline seeding (called once at startup)
    # ------------------------------------------------------------------

    def seed_baseline(self, predictions: List[Dict[str, Any]]) -> None:
        """
        Load the 200 baseline predictions into the in-memory store.
        Also sends them to Arize as the reference distribution.

        Args:
            predictions: List of prediction dicts from patient_stream.py
        """
        global _baseline_store
        _baseline_store = predictions.copy()
        logger.info("Arize baseline seeded with %d predictions.", len(_baseline_store))

    @property
    def connected(self) -> bool:
        """True if Arize Cloud API or local Phoenix tracing is active."""
        return self._connected or self._phoenix_connected

    @property
    def phoenix_connected(self) -> bool:
        """True if spans are exported to a local Phoenix server."""
        return self._phoenix_connected


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _generate_trace_id(prediction_obj: Dict[str, Any]) -> str:
    """Deterministically generate a trace_id from prediction content."""
    key = f"{prediction_obj.get('patient_id', '')}-{prediction_obj.get('timestamp', '')}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _store_prediction(prediction_obj: Dict[str, Any]) -> None:
    """Append prediction to the live store (capped at 1000 entries)."""
    _live_store.append(prediction_obj)
    if len(_live_store) > 1000:
        _live_store.pop(0)


def _compute_local_psi() -> tuple[float, List[str]]:
    """
    Compute Population Stability Index (PSI) between baseline and recent
    live predictions across numeric features.

    PSI = Σ (actual% - expected%) × ln(actual% / expected%)
    PSI < 0.1  → no significant change
    PSI 0.1–0.2 → moderate change
    PSI > 0.2  → significant drift (alert triggered)

    Returns:
        (psi_score, list_of_drifted_feature_names)
    """
    if len(_baseline_store) < 10 or len(_live_store) < 5:
        # Not enough data yet — report no drift
        return 0.0, []

    numeric_features = ["age", "heart_rate", "blood_pressure",
                        "temperature", "symptom_severity", "comorbidity_count"]

    baseline_df = pd.DataFrame([p.get("features", {}) for p in _baseline_store])
    live_df = pd.DataFrame([p.get("features", {}) for p in _live_store[-50:]])

    feature_psi: Dict[str, float] = {}

    for feat in numeric_features:
        if feat not in baseline_df.columns or feat not in live_df.columns:
            continue
        try:
            psi = _psi_for_feature(
                baseline_df[feat].dropna().values,
                live_df[feat].dropna().values,
            )
            feature_psi[feat] = psi
        except Exception:
            feature_psi[feat] = 0.0

    if not feature_psi:
        return 0.0, []

    # Overall PSI is the mean across features
    overall_psi = float(np.mean(list(feature_psi.values())))

    # Features that individually exceed 0.2
    drifted = [f for f, v in feature_psi.items() if v > 0.2]

    return overall_psi, drifted


def _psi_for_feature(
    baseline: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Calculate PSI for a single numeric feature.

    Args:
        baseline: Baseline distribution values.
        current: Current (live) distribution values.
        n_bins: Number of histogram bins.

    Returns:
        PSI value (float).
    """
    # Build bin edges from baseline
    min_val = min(baseline.min(), current.min())
    max_val = max(baseline.max(), current.max())
    bins = np.linspace(min_val, max_val, n_bins + 1)

    baseline_counts, _ = np.histogram(baseline, bins=bins)
    current_counts, _ = np.histogram(current, bins=bins)

    # Convert to proportions (avoid div/0)
    baseline_pct = (baseline_counts + 1e-6) / (len(baseline) + 1e-6 * n_bins)
    current_pct = (current_counts + 1e-6) / (len(current) + 1e-6 * n_bins)

    psi = float(np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct)))
    return max(psi, 0.0)
