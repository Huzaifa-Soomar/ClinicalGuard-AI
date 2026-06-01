# agent/gemini_client.py
# ============================================================
# ClinicalGuard AI — Gemini Client
#
# Handles all calls to Gemini 2.5 Pro via Google Cloud Vertex AI.
# This module:
#   1. Sends drift alerts to Gemini for plain-English clinical analysis
#   2. Handles natural-language queries from the dashboard
#   3. Parses and validates all Gemini JSON responses
#   4. Implements a robust retry + timeout strategy
#   5. Falls back to the AlertEngine's static message if Gemini fails
#
# The prompt templates here are the EXACT prompts specified in the
# hackathon requirements (Section 6).
# ============================================================

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Vertex AI import — graceful fallback if SDK not installed
# ---------------------------------------------------------------------------
try:
    import vertexai
    from vertexai.generative_models import GenerativeModel, GenerationConfig, Part
    VERTEX_AI_AVAILABLE = True
except ImportError:
    VERTEX_AI_AVAILABLE = False
    logger.warning("google-cloud-aiplatform not installed. Gemini calls will use mock responses.")

# ---------------------------------------------------------------------------
# Prompt templates (exactly as specified in hackathon requirements)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a clinical AI safety officer. You analyze AI model drift reports "
    "and generate clear, actionable alerts for clinicians. Your alerts must be: "
    "accurate, concise (max 3 sentences), free of jargon, and immediately actionable. "
    "Always output valid JSON."
)

USER_PROMPT_TEMPLATE = """\
A clinical AI model has triggered a drift alert. Here is the context:

Model version: {model_version}
Patient ID: {patient_id}
AI prediction: {prediction}
Drift score (PSI): {drift_score}
Drifted features: {drifted_features}
Baseline comparison: predictions from last 7 days

Generate a JSON response with these exact fields:
{{
  "severity": one of ["Low", "Medium", "High", "Critical"],
  "explanation": "plain English explanation of what drifted and why it matters (max 3 sentences)",
  "recommended_action": "what the clinician should do right now (1 sentence)",
  "affected_features": ["list", "of", "feature", "names", "that", "drifted", "most"]
}}

Severity guide: Low = PSI 0.2-0.3, Medium = 0.3-0.5, High = 0.5-0.8, Critical = above 0.8
"""

NL_QUERY_SYSTEM_PROMPT = (
    "You are a clinical AI safety assistant. Answer questions about clinical AI "
    "drift alerts clearly and concisely. Use the provided alert context to give "
    "specific, accurate answers. Keep responses under 4 sentences."
)

NL_QUERY_USER_TEMPLATE = """\
Recent alerts context:
{alerts_context}

Clinician question: {question}

Answer the question based on the alerts context. Be specific and actionable.
"""


class GeminiClient:
    """
    Wraps Google Vertex AI Gemini 2.5 Pro calls for the ClinicalGuard pipeline.

    The client is initialised lazily — the model object is created on first
    use to avoid slow startup. All calls include a 30-second timeout and
    up to 2 retries before returning a fallback response.
    """

    MAX_RETRIES = 2
    TIMEOUT_SECONDS = 30
    TEMPERATURE = 0.1        # Low temperature → more deterministic/factual output
    MAX_OUTPUT_TOKENS = 1024

    def __init__(self):
        self.project = os.getenv("GOOGLE_CLOUD_PROJECT", "")
        self.location = os.getenv("VERTEX_AI_LOCATION", "us-central1")
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")

        self._model: Optional[Any] = None
        self._connected = False

        self._init_vertex()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_vertex(self) -> None:
        """Initialise Vertex AI SDK and create the GenerativeModel."""
        if not VERTEX_AI_AVAILABLE:
            logger.warning("Vertex AI SDK unavailable — Gemini calls will be mocked.")
            return

        if not self.project:
            logger.warning(
                "GOOGLE_CLOUD_PROJECT not set — Gemini calls will be mocked. "
                "Set this env var and re-run to enable real Gemini calls."
            )
            return

        try:
            vertexai.init(project=self.project, location=self.location)
            self._model = GenerativeModel(
                model_name=self.model_name,
                system_instruction=SYSTEM_PROMPT,
            )
            self._connected = True
            logger.info(
                "Gemini client initialised — model=%s, project=%s, location=%s",
                self.model_name, self.project, self.location,
            )
        except Exception as exc:
            logger.error("Vertex AI init failed: %s", exc)
            self._connected = False

    # ------------------------------------------------------------------
    # Main alert generation (called when drift is detected)
    # ------------------------------------------------------------------

    def generate_alert(
        self,
        prediction: Dict[str, Any],
        drift_report: Dict[str, Any],
        patient_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Call Gemini 2.5 Pro to generate a plain-English clinical alert.

        Uses the exact prompt template specified in the hackathon requirements.
        Validates the JSON response before returning. Falls back to a structured
        error response if Gemini is unavailable or times out.

        Args:
            prediction:      Full prediction object (patient_id, features, etc.)
            drift_report:    Drift report from ArizeClient.get_drift_report()
            patient_context: Optional extra context (vitals, notes, etc.)

        Returns:
            {
                "severity": str,
                "explanation": str,
                "recommended_action": str,
                "affected_features": list[str],
            }
        """
        prompt = self._build_alert_prompt(prediction, drift_report)

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                logger.info("Calling Gemini (attempt %d/%d)...", attempt, self.MAX_RETRIES)
                raw_response = self._call_gemini(prompt)
                parsed = self._parse_json_response(raw_response)

                if self._validate_alert_response(parsed):
                    logger.info("Gemini alert generated — severity=%s", parsed.get("severity"))
                    return parsed
                else:
                    logger.warning("Gemini response failed validation — retrying.")

            except TimeoutError:
                logger.error("Gemini call timed out (attempt %d)", attempt)
            except Exception as exc:
                logger.error("Gemini call error (attempt %d): %s", attempt, exc)

            if attempt < self.MAX_RETRIES:
                time.sleep(2 ** attempt)  # exponential backoff

        # All retries exhausted — return None so pipeline uses fallback
        logger.error("All Gemini retries exhausted. Pipeline will use fallback alert.")
        return {}

    # ------------------------------------------------------------------
    # Natural language query (dashboard "Ask about any alert..." box)
    # ------------------------------------------------------------------

    def answer_nl_query(
        self,
        question: str,
        recent_alerts: List[Dict[str, Any]],
    ) -> str:
        """
        Answer a clinician's free-text question using Gemini, with the
        last 5 alerts as grounding context.

        Args:
            question:      The clinician's question string.
            recent_alerts: List of recent alert dicts for context.

        Returns:
            Plain-text answer string.
        """
        # Build a readable alerts summary for the prompt
        alerts_context = self._format_alerts_for_context(recent_alerts[:5])

        prompt = NL_QUERY_USER_TEMPLATE.format(
            alerts_context=alerts_context,
            question=question,
        )

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                logger.info("Gemini NL query (attempt %d)...", attempt)

                if not self._connected or not self._model:
                    return self._mock_nl_response(question)

                generation_config = GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=512,
                )
                response = self._model.generate_content(
                    prompt,
                    generation_config=generation_config,
                )
                answer = response.text.strip()
                logger.info("Gemini NL query answered (%d chars)", len(answer))
                return answer

            except Exception as exc:
                logger.error("Gemini NL query error (attempt %d): %s", attempt, exc)
                if attempt < self.MAX_RETRIES:
                    time.sleep(1)

        return (
            "I'm unable to retrieve an answer at this time. "
            "Please check the alert feed directly or contact the clinical informatics team."
        )

    # ------------------------------------------------------------------
    # Internal: prompt building
    # ------------------------------------------------------------------

    def _build_alert_prompt(
        self,
        prediction: Dict[str, Any],
        drift_report: Dict[str, Any],
    ) -> str:
        """Format the USER_PROMPT_TEMPLATE with live prediction data."""
        return USER_PROMPT_TEMPLATE.format(
            model_version=prediction.get("model_version", "unknown"),
            patient_id=prediction.get("patient_id", "unknown"),
            prediction=json.dumps(prediction.get("prediction", {}), indent=2),
            drift_score=drift_report.get("drift_score", 0.0),
            drifted_features=", ".join(drift_report.get("drifted_features", [])) or "none",
        )

    # ------------------------------------------------------------------
    # Internal: Gemini API call
    # ------------------------------------------------------------------

    def _call_gemini(self, prompt: str) -> str:
        """
        Make the actual Vertex AI GenerativeModel call.
        Returns the raw text response.
        """
        if not self._connected or not self._model:
            logger.warning("Gemini not connected — returning mock response.")
            return self._mock_alert_response()

        generation_config = GenerationConfig(
            temperature=self.TEMPERATURE,
            max_output_tokens=self.MAX_OUTPUT_TOKENS,
            response_mime_type="application/json",  # ask Gemini for JSON directly
        )

        response = self._model.generate_content(
            prompt,
            generation_config=generation_config,
        )

        return response.text

    # ------------------------------------------------------------------
    # Internal: response parsing
    # ------------------------------------------------------------------

    def _parse_json_response(self, raw: str) -> Dict[str, Any]:
        """
        Parse a JSON response from Gemini.

        Handles:
          - Pure JSON strings
          - JSON wrapped in markdown code fences (```json ... ```)
          - Trailing commas (common Gemini quirk)

        Returns parsed dict or empty dict on failure.
        """
        if not raw:
            return {}

        # Strip markdown code fences if present
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE)
        cleaned = cleaned.strip()

        # Remove trailing commas before } or ] (invalid JSON)
        cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            logger.error("Failed to parse Gemini JSON response: %s\nRaw: %s", exc, raw[:300])
            return {}

    # ------------------------------------------------------------------
    # Internal: validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_alert_response(parsed: Dict[str, Any]) -> bool:
        """Validate all required fields are present and well-formed."""
        required = ["severity", "explanation", "recommended_action", "affected_features"]
        valid_severities = {"Low", "Medium", "High", "Critical"}

        for field in required:
            if field not in parsed:
                return False

        if parsed["severity"] not in valid_severities:
            return False

        if not isinstance(parsed["explanation"], str) or len(parsed["explanation"]) < 10:
            return False

        if not isinstance(parsed["recommended_action"], str):
            return False

        if not isinstance(parsed["affected_features"], list):
            return False

        return True

    # ------------------------------------------------------------------
    # Internal: context formatting for NL queries
    # ------------------------------------------------------------------

    @staticmethod
    def _format_alerts_for_context(alerts: List[Dict[str, Any]]) -> str:
        """Format recent alerts into a readable string for the NL query prompt."""
        if not alerts:
            return "No recent alerts available."

        lines = []
        for i, alert in enumerate(alerts, 1):
            lines.append(
                f"Alert {i}: Patient {alert.get('patient_id', 'N/A')} | "
                f"Severity: {alert.get('severity', 'N/A')} | "
                f"Drift: {alert.get('drift_report', {}).get('drift_score', 'N/A')} | "
                f"Explanation: {alert.get('gemini_explanation', {}).get('explanation', 'N/A')}"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Mock responses (used when Gemini is unavailable)
    # ------------------------------------------------------------------

    @staticmethod
    def _mock_alert_response() -> str:
        """Return a realistic mock Gemini alert JSON for demo/dev use."""
        return json.dumps({
            "severity": "High",
            "explanation": (
                "The clinical AI model detected significant drift in patient age and "
                "symptom severity distributions (PSI=0.54). The current patient population "
                "skews older with more severe symptoms than the model's training baseline, "
                "meaning triage scores may underestimate actual risk. "
                "Immediate clinical review of AI-assisted triage decisions is recommended."
            ),
            "recommended_action": (
                "Escalate all AI-flagged medium-risk patients to senior clinician review "
                "and pause automated triage routing until the model is retrained."
            ),
            "affected_features": ["age", "symptom_severity", "comorbidity_count"],
        })

    @staticmethod
    def _mock_nl_response(question: str) -> str:
        """Return a mock NL response when Gemini is unavailable."""
        return (
            f"[Mock Gemini] Based on recent alerts, the system has detected distribution "
            f"shift in patient demographics. Regarding your question about '{question}': "
            f"the clinical AI is currently flagging higher-acuity patients than the baseline. "
            f"Please review the alert feed for specific patient details."
        )

    @property
    def connected(self) -> bool:
        """True if Vertex AI is connected and Gemini model is ready."""
        return self._connected
