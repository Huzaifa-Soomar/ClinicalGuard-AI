# agent/pipeline.py
# ============================================================
# ClinicalGuard AI — Main Agent Orchestration Pipeline
#
# This is the CORE of the ClinicalGuard AI agent. It orchestrates
# the complete multi-step autonomous pipeline:
#
#   STEP 1 → Receive & validate clinical prediction
#   STEP 2 → Log to Arize AI via MCP (log_prediction)
#   STEP 3 → Get drift report from Arize (get_drift_report)
#   STEP 4 → If drift detected → Call Gemini 2.5 Pro for alert
#   STEP 5 → Store full alert in Google Cloud Firestore
#   STEP 6 → Return alert object to API layer
#
# Target: complete in < 15 seconds end-to-end.
#
# This pipeline is NOT a chatbot. It reasons and executes
# autonomously. No human triggers are needed between steps.
# ============================================================

import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from dotenv import load_dotenv

from agent.arize_client import ArizeClient
from agent.gemini_client import GeminiClient
from agent.alert_engine import AlertEngine

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Firestore import — graceful degradation if not installed / no credentials
# ---------------------------------------------------------------------------
try:
    from google.cloud import firestore as _firestore
    FIRESTORE_AVAILABLE = True
except ImportError:
    FIRESTORE_AVAILABLE = False
    logger.warning("google-cloud-firestore not installed. Alerts stored in memory only.")


class ClinicalGuardPipeline:
    """
    The central agent pipeline for ClinicalGuard AI.

    Instantiate once at application startup and call `run()` for each
    incoming clinical prediction.  All sub-clients (Arize, Gemini,
    AlertEngine) are initialised in __init__ so they can be reused
    across many predictions without re-connecting.

    Example:
        pipeline = ClinicalGuardPipeline()
        result = await pipeline.run(prediction_obj)
    """

    def __init__(self):
        logger.info("Initialising ClinicalGuard pipeline…")

        # Sub-clients
        self.arize = ArizeClient()
        self.gemini = GeminiClient()
        self.alert_engine = AlertEngine(
            drift_threshold=float(os.getenv("DRIFT_THRESHOLD", "0.2"))
        )

        # Firestore client
        self._db: Optional[Any] = None
        self._firestore_collection = os.getenv(
            "FIRESTORE_COLLECTION", "clinicalguard_alerts"
        )
        self._init_firestore()

        # In-memory alert store (fallback when Firestore is unavailable)
        self._memory_alerts: list[Dict[str, Any]] = []

        logger.info(
            "Pipeline ready — Arize connected=%s, Gemini connected=%s",
            self.arize.connected,
            self.gemini.connected,
        )

    # ------------------------------------------------------------------
    # Firestore setup
    # ------------------------------------------------------------------

    def _init_firestore(self) -> None:
        """Initialise the Firestore client if credentials are available."""
        if not FIRESTORE_AVAILABLE:
            return

        project = os.getenv("GOOGLE_CLOUD_PROJECT")
        if not project:
            logger.warning("GOOGLE_CLOUD_PROJECT not set — Firestore disabled.")
            return

        try:
            self._db = _firestore.Client(project=project)
            logger.info("Firestore client initialised (project=%s).", project)
        except Exception as exc:
            logger.error("Firestore init failed (non-fatal): %s", exc)
            self._db = None

    # ------------------------------------------------------------------
    # MAIN PIPELINE ENTRY POINT
    # ------------------------------------------------------------------

    def run(self, prediction_obj: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the full 6-step ClinicalGuard agent pipeline synchronously.

        This method is designed to complete within 15 seconds under normal
        network conditions (Arize + Gemini combined latency).

        Args:
            prediction_obj: A clinical prediction dict with schema:
                {
                    patient_id: str,
                    timestamp: str (ISO-8601),
                    model_version: str,
                    features: {
                        age: int,
                        heart_rate: int,
                        blood_pressure: int,
                        temperature: float,
                        symptom_severity: int,
                        comorbidity_count: int,
                    },
                    prediction: {
                        diagnosis_code: str,
                        confidence_score: float,
                        risk_level: str ("low" | "medium" | "high"),
                    }
                }

        Returns:
            If drift detected:
                {
                    status: "alert",
                    alert_id: str,
                    patient_id: str,
                    timestamp: str,
                    prediction: dict,
                    drift_report: dict,
                    gemini_explanation: dict,
                    severity: str,
                    recommended_action: str,
                    model_version: str,
                }
            If no drift:
                {
                    status: "ok",
                    drift_score: float,
                    message: "within normal range",
                    patient_id: str,
                    timestamp: str,
                }
        """
        pipeline_start = datetime.now(timezone.utc)
        patient_id = prediction_obj.get("patient_id", "unknown")
        logger.info("=== Pipeline START — patient_id=%s ===", patient_id)

        try:
            # ----------------------------------------------------------------
            # STEP 1 — RECEIVE & VALIDATE PREDICTION
            # ----------------------------------------------------------------
            prediction_obj = self._step1_validate(prediction_obj)

            # ----------------------------------------------------------------
            # STEP 2 — LOG TO ARIZE (MCP: log_prediction)
            # ----------------------------------------------------------------
            trace_id = self._step2_log_to_arize(prediction_obj)

            # ----------------------------------------------------------------
            # STEP 3 — GET DRIFT REPORT (MCP: get_drift_report)
            # ----------------------------------------------------------------
            drift_report = self._step3_get_drift_report(
                prediction_obj.get("model_version", "1.0.0"), trace_id
            )

            # ----------------------------------------------------------------
            # STEP 4 — CONDITIONAL GEMINI REASONING
            # ----------------------------------------------------------------
            evaluation = self.alert_engine.evaluate(drift_report, prediction_obj)

            if not evaluation["should_alert"]:
                # No drift — return lightweight OK response
                elapsed = (datetime.now(timezone.utc) - pipeline_start).total_seconds()
                logger.info(
                    "=== Pipeline OK (no drift) — %.2fs — patient=%s ===",
                    elapsed, patient_id,
                )
                return {
                    "status": "ok",
                    "drift_score": drift_report.get("drift_score", 0.0),
                    "message": "Prediction within normal distribution range.",
                    "patient_id": patient_id,
                    "timestamp": prediction_obj.get("timestamp"),
                    "trace_id": trace_id,
                }

            # Drift detected → call Gemini
            gemini_alert = self._step4_gemini_reasoning(
                prediction_obj, drift_report, evaluation
            )

            # ----------------------------------------------------------------
            # STEP 5 — STORE ALERT IN FIRESTORE
            # ----------------------------------------------------------------
            alert_id = str(uuid.uuid4())
            full_alert = self._build_full_alert(
                alert_id, prediction_obj, drift_report, gemini_alert, evaluation
            )
            self._step5_store_alert(alert_id, full_alert)

            # ----------------------------------------------------------------
            # STEP 6 — RETURN RESPONSE
            # ----------------------------------------------------------------
            elapsed = (datetime.now(timezone.utc) - pipeline_start).total_seconds()
            logger.info(
                "=== Pipeline ALERT — severity=%s, %.2fs — patient=%s ===",
                full_alert.get("severity"), elapsed, patient_id,
            )
            return {**full_alert, "status": "alert", "pipeline_elapsed_seconds": elapsed}

        except Exception as exc:
            logger.exception("Pipeline error for patient=%s: %s", patient_id, exc)
            # Return a safe error response — never crash the API
            return {
                "status": "error",
                "patient_id": patient_id,
                "error": str(exc),
                "timestamp": prediction_obj.get("timestamp", datetime.now(timezone.utc).isoformat()),
            }

    # ------------------------------------------------------------------
    # STEP 1 — Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _step1_validate(prediction_obj: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate and normalise the incoming prediction object.
        Fills in defaults for missing optional fields.
        """
        # Ensure timestamp exists
        if not prediction_obj.get("timestamp"):
            prediction_obj["timestamp"] = datetime.now(timezone.utc).isoformat()

        # Ensure patient_id exists
        if not prediction_obj.get("patient_id"):
            prediction_obj["patient_id"] = f"PT-{uuid.uuid4().hex[:6].upper()}"

        # Ensure model_version exists
        if not prediction_obj.get("model_version"):
            prediction_obj["model_version"] = os.getenv("ARIZE_MODEL_VERSION", "1.0.0")

        # Validate required sections exist
        if "features" not in prediction_obj:
            raise ValueError("Prediction object missing 'features' section.")
        if "prediction" not in prediction_obj:
            raise ValueError("Prediction object missing 'prediction' section.")

        logger.debug("Step 1 — prediction validated for patient=%s",
                     prediction_obj["patient_id"])
        return prediction_obj

    # ------------------------------------------------------------------
    # STEP 2 — Log to Arize
    # ------------------------------------------------------------------

    def _step2_log_to_arize(self, prediction_obj: Dict[str, Any]) -> str:
        """
        Call arize_client.log_prediction() and return the trace_id.
        Errors here are non-fatal — the pipeline continues.
        """
        try:
            trace_id = self.arize.log_prediction(prediction_obj)
            logger.debug("Step 2 — logged to Arize, trace_id=%s", trace_id)
            return trace_id
        except Exception as exc:
            logger.error("Step 2 (Arize log) failed (non-fatal): %s", exc)
            # Generate a fallback trace_id
            return uuid.uuid4().hex[:16]

    # ------------------------------------------------------------------
    # STEP 3 — Get drift report
    # ------------------------------------------------------------------

    def _step3_get_drift_report(
        self, model_version: str, trace_id: str
    ) -> Dict[str, Any]:
        """
        Call arize_client.get_drift_report() and return the drift report.
        """
        try:
            report = self.arize.get_drift_report(model_version, trace_id)
            logger.debug(
                "Step 3 — drift report: PSI=%.4f, alert=%s",
                report.get("drift_score", 0), report.get("alert_triggered", False),
            )
            return report
        except Exception as exc:
            logger.error("Step 3 (drift report) failed (non-fatal): %s", exc)
            return {
                "drift_score": 0.0,
                "alert_triggered": False,
                "drifted_features": [],
                "error": str(exc),
            }

    # ------------------------------------------------------------------
    # STEP 4 — Gemini reasoning
    # ------------------------------------------------------------------

    def _step4_gemini_reasoning(
        self,
        prediction_obj: Dict[str, Any],
        drift_report: Dict[str, Any],
        evaluation: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Call gemini_client.generate_alert(). Falls back to the alert engine's
        static fallback if Gemini is unavailable or returns invalid JSON.
        """
        try:
            gemini_result = self.gemini.generate_alert(
                prediction=prediction_obj,
                drift_report=drift_report,
                patient_context={"evaluation": evaluation},
            )

            if gemini_result and self.alert_engine.validate_alert(gemini_result):
                logger.debug("Step 4 — Gemini alert validated OK.")
                return gemini_result
            else:
                logger.warning("Step 4 — Gemini response invalid, using fallback.")
                return self.alert_engine.build_fallback_alert(
                    drift_report,
                    evaluation.get("preliminary_severity", "Medium"),
                )
        except Exception as exc:
            logger.error("Step 4 (Gemini) failed (non-fatal): %s", exc)
            return self.alert_engine.build_fallback_alert(
                drift_report,
                evaluation.get("preliminary_severity", "Medium"),
            )

    # ------------------------------------------------------------------
    # STEP 5 — Store in Firestore
    # ------------------------------------------------------------------

    def _step5_store_alert(self, alert_id: str, alert: Dict[str, Any]) -> None:
        """
        Save the full alert to Firestore. Falls back to in-memory store.
        """
        try:
            if self._db:
                doc_ref = self._db.collection(self._firestore_collection).document(alert_id)
                doc_ref.set(alert)
                logger.info("Step 5 — alert saved to Firestore (id=%s).", alert_id)
            else:
                # Memory fallback
                self._memory_alerts.append(alert)
                if len(self._memory_alerts) > 500:
                    self._memory_alerts.pop(0)
                logger.info("Step 5 — alert saved to memory store (id=%s).", alert_id)
        except Exception as exc:
            logger.error("Step 5 (Firestore store) failed (non-fatal): %s", exc)
            self._memory_alerts.append(alert)

    # ------------------------------------------------------------------
    # Alert assembly
    # ------------------------------------------------------------------

    @staticmethod
    def _build_full_alert(
        alert_id: str,
        prediction_obj: Dict[str, Any],
        drift_report: Dict[str, Any],
        gemini_alert: Dict[str, Any],
        evaluation: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Assemble the canonical alert object that gets stored in Firestore
        and returned to the API.
        """
        return {
            "alert_id": alert_id,
            "patient_id": prediction_obj.get("patient_id"),
            "timestamp": prediction_obj.get("timestamp"),
            "model_version": prediction_obj.get("model_version"),
            "prediction": prediction_obj.get("prediction", {}),
            "features": prediction_obj.get("features", {}),
            "drift_report": drift_report,
            "gemini_explanation": gemini_alert,
            "severity": gemini_alert.get("severity", evaluation.get("preliminary_severity", "Medium")),
            "recommended_action": gemini_alert.get("recommended_action", "Review AI decisions manually."),
            "affected_features": gemini_alert.get("affected_features", drift_report.get("drifted_features", [])),
            "evaluation_notes": evaluation.get("evaluation_notes", ""),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    # ------------------------------------------------------------------
    # Alert retrieval (used by GET /alerts)
    # ------------------------------------------------------------------

    def get_alerts(
        self,
        limit: int = 50,
        severity_filter: Optional[str] = None,
    ) -> list[Dict[str, Any]]:
        """
        Retrieve alerts from Firestore (or memory fallback), sorted newest-first.

        Args:
            limit: Maximum number of alerts to return.
            severity_filter: Optional filter e.g. "High" or "Critical".

        Returns:
            List of alert dicts.
        """
        alerts = []

        if self._db:
            try:
                query = (
                    self._db.collection(self._firestore_collection)
                    .order_by("created_at", direction=_firestore.Query.DESCENDING)
                    .limit(limit)
                )
                if severity_filter:
                    query = query.where("severity", "==", severity_filter)

                docs = query.stream()
                alerts = [doc.to_dict() for doc in docs]
                logger.debug("Retrieved %d alerts from Firestore.", len(alerts))
                return alerts
            except Exception as exc:
                logger.error("Firestore read failed (falling back to memory): %s", exc)

        # Memory fallback
        alerts = list(reversed(self._memory_alerts))
        if severity_filter:
            alerts = [a for a in alerts if a.get("severity") == severity_filter]
        return alerts[:limit]

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def health_check(self) -> Dict[str, Any]:
        """Return health status of all sub-systems."""
        return {
            "status": "ok",
            "arize_connected": self.arize.connected,
            "phoenix_connected": self.arize.phoenix_connected,
            "gemini_connected": self.gemini.connected,
            "firestore_connected": self._db is not None,
            "memory_alerts_count": len(self._memory_alerts),
        }
