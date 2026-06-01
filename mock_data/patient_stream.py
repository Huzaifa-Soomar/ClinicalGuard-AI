# mock_data/patient_stream.py
# ============================================================
# ClinicalGuard AI — Realistic Patient Triage Data Generator
#
# Generates synthetic but clinically plausible patient triage
# predictions for demo and testing purposes.
#
# Two modes:
#   1. Baseline generation — 200 "normal" predictions used to
#      seed the Arize baseline distribution.
#   2. Live stream — generates 1 new prediction every N seconds
#      when running as a background process.
#
# Patient features follow realistic clinical distributions:
#   age             : 18–90  (normal dist, mean=45, sd=15)
#   heart_rate      : 50–120 (normal dist, mean=75, sd=15)
#   blood_pressure  : 90–180 (normal dist, mean=120, sd=20)
#   temperature     : 36–40  (normal dist, mean=37.0, sd=0.5)
#   symptom_severity: 1–10   (uniform-ish, mean=4)
#   comorbidity_count: 0–5   (Poisson-like, mean=1.5)
# ============================================================

import logging
import random
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ICD-10 diagnosis codes used for mock predictions
# A mix of common ER/triage conditions
# ---------------------------------------------------------------------------
ICD10_CODES = [
    "J18.9",   # Pneumonia, unspecified
    "I21.9",   # Acute MI, unspecified
    "I63.9",   # Cerebral infarction, unspecified (stroke)
    "S72.001", # Femur fracture
    "N39.0",   # Urinary tract infection
    "K35.80",  # Appendicitis
    "E11.9",   # Type 2 diabetes mellitus
    "J44.1",   # COPD with exacerbation
    "A41.9",   # Sepsis, unspecified
    "R07.9",   # Chest pain, unspecified
]

# Risk level probability weights for baseline (low-risk population)
BASELINE_RISK_WEIGHTS = {"low": 0.60, "medium": 0.30, "high": 0.10}
DRIFT_RISK_WEIGHTS = {"low": 0.20, "medium": 0.40, "high": 0.40}


class PatientStream:
    """
    Generates realistic mock clinical AI prediction records.

    The stream has two distribution modes:
      - "normal"  : Baseline healthy population (young-ish, mild symptoms)
      - "drifted" : Shifted population (older, more severe symptoms)

    The distribution is controlled externally by DriftInjector.
    """

    def __init__(self, model_version: str = "1.0.0"):
        self.model_version = model_version
        self._drifted = False
        logger.info("PatientStream initialised (model_version=%s).", model_version)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_baseline(self, n: int = 200) -> List[Dict[str, Any]]:
        """
        Generate N baseline predictions using the normal distribution.

        These are logged to Arize to establish the reference baseline.
        The pipeline uses these to compute PSI for future predictions.

        Args:
            n: Number of baseline records to generate (default 200).

        Returns:
            List of prediction dicts.
        """
        logger.info("Generating %d baseline predictions…", n)
        predictions = []
        for i in range(n):
            pred = self._generate_single(
                patient_id=f"BASELINE-{i:04d}",
                drifted=False,
            )
            predictions.append(pred)
        logger.info("Baseline generation complete (%d records).", len(predictions))
        return predictions

    def generate_one(self) -> Dict[str, Any]:
        """
        Generate a single live prediction.
        Uses the drifted distribution if drift injection is active.

        Returns:
            Prediction dict matching the pipeline schema.
        """
        return self._generate_single(drifted=self._drifted)

    def stream(self, interval_seconds: float = 5.0, count: Optional[int] = None):
        """
        Generator that yields one prediction every `interval_seconds`.

        Args:
            interval_seconds: Pause between predictions.
            count: If set, stops after this many predictions (else infinite).

        Yields:
            Prediction dicts.
        """
        generated = 0
        logger.info(
            "Patient stream started (interval=%.1fs, count=%s, drifted=%s).",
            interval_seconds, count or "∞", self._drifted,
        )
        while count is None or generated < count:
            yield self.generate_one()
            generated += 1
            if count is None or generated < count:
                time.sleep(interval_seconds)

    def set_drifted(self, drifted: bool) -> None:
        """Switch the stream between normal and drifted distributions."""
        self._drifted = drifted
        logger.info("PatientStream distribution set to: %s", "DRIFTED" if drifted else "NORMAL")

    @property
    def is_drifted(self) -> bool:
        return self._drifted

    # ------------------------------------------------------------------
    # Internal generation logic
    # ------------------------------------------------------------------

    def _generate_single(
        self,
        patient_id: Optional[str] = None,
        drifted: bool = False,
    ) -> Dict[str, Any]:
        """
        Generate a single patient prediction record.

        Args:
            patient_id: Override patient ID (auto-generated if None).
            drifted: Whether to use the drifted distribution.

        Returns:
            Complete prediction dict.
        """
        if patient_id is None:
            patient_id = f"PT-{random.randint(100, 9999):04d}"

        features = self._generate_features(drifted=drifted)
        prediction = self._generate_prediction(features, drifted=drifted)

        return {
            "patient_id": patient_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": self.model_version,
            "features": features,
            "prediction": prediction,
        }

    def _generate_features(self, drifted: bool = False) -> Dict[str, Any]:
        """
        Generate realistic patient features.

        Drifted distribution:
          - age mean shifts 45 → 72 (elderly patients)
          - symptom_severity mean shifts 4 → 8 (much sicker patients)

        This mimics the kind of population shift (e.g., post-disaster
        surge, seasonal flu wave in elderly) that would cause PSI > 0.2.
        """
        if drifted:
            # DRIFTED: older, sicker patient population
            age = int(np.clip(np.random.normal(72, 12), 55, 95))
            symptom_severity = int(np.clip(np.random.normal(8, 1.5), 6, 10))
            heart_rate = int(np.clip(np.random.normal(95, 20), 60, 145))
            blood_pressure = int(np.clip(np.random.normal(145, 25), 100, 200))
            temperature = round(float(np.clip(np.random.normal(38.2, 0.7), 37.0, 41.0)), 1)
            comorbidity_count = int(np.clip(np.random.poisson(3.5), 1, 5))
        else:
            # NORMAL: baseline healthy-ish adult population
            age = int(np.clip(np.random.normal(45, 15), 18, 85))
            symptom_severity = int(np.clip(np.random.normal(4, 2), 1, 9))
            heart_rate = int(np.clip(np.random.normal(75, 15), 50, 115))
            blood_pressure = int(np.clip(np.random.normal(120, 20), 90, 175))
            temperature = round(float(np.clip(np.random.normal(37.0, 0.5), 36.0, 39.5)), 1)
            comorbidity_count = int(np.clip(np.random.poisson(1.5), 0, 5))

        return {
            "age": age,
            "heart_rate": heart_rate,
            "blood_pressure": blood_pressure,
            "temperature": temperature,
            "symptom_severity": symptom_severity,
            "comorbidity_count": comorbidity_count,
        }

    @staticmethod
    def _generate_prediction(
        features: Dict[str, Any],
        drifted: bool = False,
    ) -> Dict[str, Any]:
        """
        Generate a clinical AI prediction based on features.

        The confidence score is deliberately lower for drifted patients
        (older + more severe symptoms → model is less certain).

        The diagnosis code is weighted by symptom severity:
        high severity → more critical conditions.
        """
        symptom_severity = features.get("symptom_severity", 4)
        age = features.get("age", 45)
        heart_rate = features.get("heart_rate", 75)

        # Higher severity → higher-acuity ICD codes (end of ICD10_CODES list)
        if symptom_severity >= 8:
            code_weights = [1, 2, 2, 1, 1, 2, 1, 2, 5, 3]  # bias toward sepsis, MI, stroke
        elif symptom_severity >= 5:
            code_weights = [3, 3, 2, 2, 3, 3, 2, 3, 2, 2]  # balanced
        else:
            code_weights = [4, 1, 1, 3, 5, 4, 5, 3, 1, 3]  # bias toward UTI, fracture, DM

        diagnosis_code = random.choices(ICD10_CODES, weights=code_weights)[0]

        # Confidence score: drifted patients → lower confidence (model out of distribution)
        if drifted:
            confidence_score = round(random.uniform(0.35, 0.72), 3)
        else:
            confidence_score = round(random.uniform(0.62, 0.97), 3)

        # Risk level based on combined factors
        risk_score = (
            (symptom_severity / 10.0) * 0.4
            + (min(age, 80) / 80.0) * 0.3
            + (max(0, heart_rate - 90) / 55.0) * 0.3
        )

        risk_weights = DRIFT_RISK_WEIGHTS if drifted else BASELINE_RISK_WEIGHTS
        risk_level = random.choices(
            list(risk_weights.keys()),
            weights=list(risk_weights.values()),
        )[0]

        # Override risk if calculated score is very high
        if risk_score > 0.75:
            risk_level = "high"
        elif risk_score > 0.50 and risk_level == "low":
            risk_level = "medium"

        return {
            "diagnosis_code": diagnosis_code,
            "confidence_score": confidence_score,
            "risk_level": risk_level,
        }
