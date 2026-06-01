# api/server.py
# ============================================================
# ClinicalGuard AI — FastAPI REST Server
#
# Exposes the agent pipeline over HTTP. All endpoints are designed
# for consumption by the Streamlit dashboard and external integrations.
#
# Endpoints:
#   POST /predict          → Run full agent pipeline
#   GET  /alerts           → List stored alerts (Firestore or memory)
#   POST /simulate-drift   → Inject distribution drift for demo
#   GET  /health           → System health check
#   GET  /metrics          → 24h prediction summary
#   GET  /stream-status    → Current stream and drift state
#
# CORS is enabled for all origins so the Streamlit dashboard can call this.
# Request/response logging middleware is included.
# Runs on port 8000.
# ============================================================

import asyncio
import logging
import os
import sys
import time
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

# ─── Project imports ───────────────────────────────────────────────────────────
# Add project root to path so `agent` and `mock_data` can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.pipeline import ClinicalGuardPipeline
from mock_data.patient_stream import PatientStream
from mock_data.drift_injector import DriftInjector

load_dotenv()

# ─── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Global singletons (initialised in lifespan) ───────────────────────────────
pipeline: Optional[ClinicalGuardPipeline] = None
patient_stream: Optional[PatientStream] = None
drift_injector: Optional[DriftInjector] = None

# Background stream state
_stream_thread: Optional[threading.Thread] = None
_stream_running = False


# ─── Lifespan (startup / shutdown) ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan handler.
    Runs startup logic before the server accepts requests,
    and cleanup logic on shutdown.
    """
    global pipeline, patient_stream, drift_injector

    logger.info("=== ClinicalGuard AI starting up ===")

    # Initialise core pipeline
    pipeline = ClinicalGuardPipeline()

    # Initialise mock data generators
    patient_stream = PatientStream(
        model_version=os.getenv("ARIZE_MODEL_VERSION", "1.0.0")
    )
    drift_injector = DriftInjector(patient_stream)

    # Seed baseline predictions into Arize
    logger.info("Seeding Arize baseline (200 predictions)…")
    baseline = patient_stream.generate_baseline(n=200)
    pipeline.arize.seed_baseline(baseline)

    # Also run the baseline through the local PSI store by logging them
    for pred in baseline[:200]:
        try:
            pipeline.arize.log_prediction(pred)
        except Exception:
            pass  # Non-fatal — baseline seeding is best-effort

    logger.info("=== ClinicalGuard AI ready on port %s ===",
                os.getenv("API_PORT", "8000"))
    yield  # App is running

    # Shutdown
    global _stream_running
    _stream_running = False
    logger.info("=== ClinicalGuard AI shutting down ===")


# ─── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="ClinicalGuard AI",
    description=(
        "Real-time AI monitoring and auditing agent for healthcare clinical "
        "decision systems. Powered by Gemini 2.5 Pro and Arize AI."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ─── CORS Middleware ────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # Allow all origins (dashboard + external tools)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request Logging Middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log every incoming request with method, path, and response time."""
    start = time.perf_counter()
    response: Response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "%s %s → %d (%.1fms)",
        request.method, request.url.path, response.status_code, elapsed_ms,
    )
    return response


# ─── Pydantic Models ────────────────────────────────────────────────────────────

class PatientFeatures(BaseModel):
    age: int = Field(..., ge=0, le=120, description="Patient age in years")
    heart_rate: int = Field(..., ge=20, le=300, description="Heart rate (bpm)")
    blood_pressure: int = Field(..., ge=50, le=300, description="Systolic BP (mmHg)")
    temperature: float = Field(..., ge=30.0, le=45.0, description="Temperature (°C)")
    symptom_severity: int = Field(..., ge=1, le=10, description="Symptom severity score")
    comorbidity_count: int = Field(..., ge=0, le=20, description="Number of comorbidities")


class ClinicalPrediction(BaseModel):
    diagnosis_code: str = Field(..., description="ICD-10 diagnosis code")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Model confidence 0–1")
    risk_level: str = Field(..., description="Risk level: low | medium | high")

    @field_validator("risk_level")
    @classmethod
    def validate_risk_level(cls, v: str) -> str:
        if v.lower() not in {"low", "medium", "high"}:
            raise ValueError("risk_level must be 'low', 'medium', or 'high'")
        return v.lower()


class PredictionRequest(BaseModel):
    patient_id: Optional[str] = Field(None, description="Patient identifier")
    timestamp: Optional[str] = Field(None, description="ISO-8601 timestamp")
    model_version: Optional[str] = Field("1.0.0", description="Model version string")
    features: PatientFeatures
    prediction: ClinicalPrediction


class SimulateDriftRequest(BaseModel):
    duration_seconds: int = Field(
        default=30,
        ge=5,
        le=300,
        description="How long to inject drift (5–300 seconds)",
    )


# ─── Endpoints ──────────────────────────────────────────────────────────────────

@app.post(
    "/predict",
    summary="Run clinical AI prediction through the full agent pipeline",
    tags=["Pipeline"],
)
async def predict(request: PredictionRequest) -> Dict[str, Any]:
    """
    Accepts a clinical AI prediction and runs it through the full
    6-step ClinicalGuard agent pipeline:

    1. Validate prediction
    2. Log to Arize (MCP: log_prediction)
    3. Get drift report (MCP: get_drift_report)
    4. If drift → Gemini generates clinical alert
    5. Store alert in Firestore
    6. Return alert or OK status

    Returns the full alert object if drift is detected, otherwise
    returns a status:ok response with the drift score.
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialised.")

    prediction_dict = request.model_dump()

    # Run pipeline synchronously in a thread pool to avoid blocking the event loop
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, pipeline.run, prediction_dict)

    return result


@app.get(
    "/alerts",
    summary="List recent clinical drift alerts",
    tags=["Alerts"],
)
async def get_alerts(
    severity: Optional[str] = Query(None, description="Filter by severity: Low|Medium|High|Critical"),
    limit: int = Query(default=50, ge=1, le=200, description="Max alerts to return"),
) -> Dict[str, Any]:
    """
    Returns the most recent clinical AI drift alerts from Firestore
    (or in-memory store if Firestore is unavailable), sorted newest-first.

    Query params:
      ?severity=High   — filter to a specific severity level
      ?limit=20        — return only N alerts
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialised.")

    # Validate severity filter
    valid_severities = {"Low", "Medium", "High", "Critical"}
    if severity and severity not in valid_severities:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid severity. Must be one of: {', '.join(valid_severities)}",
        )

    loop = asyncio.get_event_loop()
    alerts = await loop.run_in_executor(
        None, pipeline.get_alerts, limit, severity
    )

    return {
        "alerts": alerts,
        "count": len(alerts),
        "filter_severity": severity,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }


@app.post(
    "/simulate-drift",
    summary="Inject a distribution drift for demo purposes",
    tags=["Demo"],
)
async def simulate_drift(request: SimulateDriftRequest) -> Dict[str, Any]:
    """
    Activates the drift injector, which shifts the patient data distribution:
      - age mean: 45 → 72
      - symptom_severity mean: 4 → 8

    This causes PSI > 0.2, triggering the full alert pipeline on the
    next prediction. After `duration_seconds`, the distribution reverts.

    Used by the "Simulate Drift" button in the Streamlit dashboard.
    """
    if not drift_injector or not patient_stream:
        raise HTTPException(status_code=503, detail="Drift injector not initialised.")

    result = drift_injector.inject_drift(
        duration_seconds=request.duration_seconds
    )

    logger.warning(
        "Drift simulation activated via API (duration=%ds).",
        request.duration_seconds,
    )
    return result


@app.post(
    "/start-stream",
    summary="Start the background patient prediction stream",
    tags=["Demo"],
)
async def start_stream(
    interval_seconds: float = Query(default=5.0, ge=1.0, le=60.0),
) -> Dict[str, Any]:
    """
    Starts a background thread that generates one patient prediction every
    `interval_seconds` and runs it through the full pipeline.

    Predictions are stored and alerts appear in the dashboard in real time.
    """
    global _stream_thread, _stream_running

    if _stream_running:
        return {"status": "already_running", "interval_seconds": interval_seconds}

    if not pipeline or not patient_stream:
        raise HTTPException(status_code=503, detail="Pipeline not initialised.")

    _stream_running = True

    def stream_loop():
        global _stream_running
        logger.info("Background stream started (interval=%.1fs).", interval_seconds)
        for prediction in patient_stream.stream(interval_seconds=interval_seconds):
            if not _stream_running:
                break
            try:
                result = pipeline.run(prediction)
                logger.debug("Stream prediction result: status=%s", result.get("status"))
            except Exception as exc:
                logger.error("Stream prediction error: %s", exc)
        logger.info("Background stream stopped.")

    _stream_thread = threading.Thread(
        target=stream_loop,
        daemon=True,
        name="patient-stream",
    )
    _stream_thread.start()

    return {
        "status": "stream_started",
        "interval_seconds": interval_seconds,
        "drift_active": drift_injector.is_active if drift_injector else False,
    }


@app.post(
    "/stop-stream",
    summary="Stop the background prediction stream",
    tags=["Demo"],
)
async def stop_stream() -> Dict[str, Any]:
    """Stop the background patient prediction stream."""
    global _stream_running
    _stream_running = False
    return {"status": "stream_stopped"}


@app.get(
    "/health",
    summary="System health check",
    tags=["System"],
)
async def health() -> Dict[str, Any]:
    """
    Returns the health status of all ClinicalGuard sub-systems:
      - API server
      - Arize AI connection
      - Gemini / Vertex AI connection
      - Firestore connection
    """
    if not pipeline:
        return {"status": "starting", "arize_connected": False, "gemini_connected": False}

    return pipeline.health_check()


@app.get(
    "/metrics",
    summary="24-hour prediction summary metrics",
    tags=["System"],
)
async def metrics() -> Dict[str, Any]:
    """
    Returns aggregate metrics for the last 24 hours:
      - total_predictions
      - total_alerts
      - alerts_by_severity
      - avg_drift_score
      - avg_confidence_score

    Used by the dashboard metrics row.
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialised.")

    # Get performance metrics from Arize client
    loop = asyncio.get_event_loop()
    arize_metrics = await loop.run_in_executor(
        None, pipeline.arize.get_performance_metrics
    )

    # Get alerts for severity breakdown
    all_alerts = await loop.run_in_executor(
        None, pipeline.get_alerts, 200, None
    )

    severity_counts = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
    drift_scores = []
    for alert in all_alerts:
        sev = alert.get("severity", "")
        if sev in severity_counts:
            severity_counts[sev] += 1
        ds = alert.get("drift_report", {}).get("drift_score")
        if ds is not None:
            drift_scores.append(float(ds))

    avg_drift = round(sum(drift_scores) / len(drift_scores), 4) if drift_scores else 0.0

    return {
        "total_predictions": arize_metrics.get("total_predictions", 0),
        "total_alerts": len(all_alerts),
        "alerts_by_severity": severity_counts,
        "avg_drift_score": avg_drift,
        "avg_confidence_score": arize_metrics.get("avg_confidence", 0.0),
        "risk_distribution": arize_metrics.get("risk_distribution", {}),
        "top_diagnosis_codes": arize_metrics.get("top_diagnosis_codes", []),
        "computed_at": datetime.now(timezone.utc).isoformat(),
    }


@app.get(
    "/stream-status",
    summary="Current stream and drift injection state",
    tags=["Demo"],
)
async def stream_status() -> Dict[str, Any]:
    """Returns current state of the patient stream and drift injector."""
    return {
        "stream_running": _stream_running,
        "drift_active": drift_injector.is_active if drift_injector else False,
        "drift_remaining_seconds": drift_injector.remaining_seconds if drift_injector else 0,
        "patient_stream_drifted": patient_stream.is_drifted if patient_stream else False,
    }


@app.get(
    "/traces",
    summary="Query recent prediction traces from Arize",
    tags=["Observability"],
)
async def query_traces(
    limit: int = Query(default=20, ge=1, le=100),
) -> Dict[str, Any]:
    """
    Returns recent prediction traces via Arize MCP tool: query_traces.
    Used for observability and debugging.
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialised.")

    loop = asyncio.get_event_loop()
    traces = await loop.run_in_executor(
        None, pipeline.arize.query_traces, limit
    )
    return {"traces": traces, "count": len(traces)}


@app.post(
    "/nl-query",
    summary="Natural language query about alerts (Gemini powered)",
    tags=["AI"],
)
async def nl_query(body: Dict[str, str]) -> Dict[str, Any]:
    """
    Answer a natural-language question about recent alerts using Gemini.

    Body: { "question": "Why was Patient 304 flagged?" }
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialised.")

    question = body.get("question", "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="question field is required.")

    # Get context from recent alerts
    loop = asyncio.get_event_loop()
    recent_alerts = await loop.run_in_executor(None, pipeline.get_alerts, 5, None)

    answer = await loop.run_in_executor(
        None, pipeline.gemini.answer_nl_query, question, recent_alerts
    )

    return {
        "question": question,
        "answer": answer,
        "context_alerts_used": len(recent_alerts),
        "answered_at": datetime.now(timezone.utc).isoformat(),
    }


# ─── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "api.server:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        reload=False,
        log_level="info",
    )
