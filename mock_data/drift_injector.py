# mock_data/drift_injector.py
# ============================================================
# ClinicalGuard AI — Drift Injector
#
# Injects a deliberate distribution shift into the patient stream
# for demo purposes. When activated:
#
#   - age mean: 45 → 72
#   - symptom_severity mean: 4 → 8
#
# This causes PSI to spike above 0.2, triggering the full alert
# pipeline — perfect for the "Simulate Drift" demo button.
#
# The injection runs for a configurable duration and then
# automatically returns the stream to its normal distribution.
# ============================================================

import logging
import threading
import time
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global drift state — shared between DriftInjector and PatientStream
# ---------------------------------------------------------------------------
_drift_active: bool = False
_drift_lock = threading.Lock()


def is_drift_active() -> bool:
    """Thread-safe check of current drift state."""
    with _drift_lock:
        return _drift_active


def _set_drift_state(active: bool) -> None:
    """Thread-safe setter for drift state."""
    global _drift_active
    with _drift_lock:
        _drift_active = active


class DriftInjector:
    """
    Controls the drift state of the PatientStream for demo purposes.

    The injector runs a background timer thread that automatically
    reverts the distribution after `duration_seconds` elapses.

    Usage:
        injector = DriftInjector(patient_stream)
        injector.inject_drift(duration_seconds=60)
        # After 60 seconds, drift is automatically turned off.
    """

    def __init__(self, patient_stream: Any):
        """
        Args:
            patient_stream: The PatientStream instance to control.
        """
        self.patient_stream = patient_stream
        self._timer_thread: Optional[threading.Thread] = None
        self._remaining_seconds: int = 0
        self._injection_active = False
        logger.info("DriftInjector initialised.")

    # ------------------------------------------------------------------
    # Main injection entry point
    # ------------------------------------------------------------------

    def inject_drift(
        self,
        duration_seconds: int = 60,
        on_complete: Optional[Callable] = None,
    ) -> dict:
        """
        Activate the drifted distribution for `duration_seconds`.

        If drift is already active, the timer is reset to the new duration.

        Args:
            duration_seconds: How long to inject drift (default 60s).
            on_complete: Optional callback called when drift ends.

        Returns:
            Status dict with injection details.
        """
        logger.warning(
            "DRIFT INJECTION STARTED — duration=%ds, features=[age, symptom_severity]",
            duration_seconds,
        )

        # Cancel any existing timer
        if self._timer_thread and self._timer_thread.is_alive():
            logger.info("Cancelling previous drift injection timer.")
            _set_drift_state(False)
            self._timer_thread.join(timeout=1.0)

        # Activate drift in the patient stream
        _set_drift_state(True)
        self.patient_stream.set_drifted(True)
        self._remaining_seconds = duration_seconds
        self._injection_active = True

        # Start countdown timer in a background thread
        self._timer_thread = threading.Thread(
            target=self._countdown_and_revert,
            args=(duration_seconds, on_complete),
            daemon=True,  # dies with the main process
            name="drift-injector-timer",
        )
        self._timer_thread.start()

        return {
            "status": "drift_injected",
            "duration_seconds": duration_seconds,
            "shifted_features": {
                "age": {"from_mean": 45, "to_mean": 72},
                "symptom_severity": {"from_mean": 4, "to_mean": 8},
            },
            "psi_expected": "> 0.2 (alert will trigger)",
        }

    def stop_drift(self) -> dict:
        """
        Manually stop the drift injection before the timer expires.

        Returns:
            Status dict.
        """
        if not self._injection_active:
            return {"status": "no_drift_active"}

        _set_drift_state(False)
        self.patient_stream.set_drifted(False)
        self._injection_active = False
        logger.info("Drift injection manually stopped.")
        return {"status": "drift_stopped"}

    @property
    def is_active(self) -> bool:
        """True if a drift injection is currently running."""
        return self._injection_active and is_drift_active()

    @property
    def remaining_seconds(self) -> int:
        """Approximate seconds remaining in the current injection."""
        return self._remaining_seconds

    # ------------------------------------------------------------------
    # Background countdown
    # ------------------------------------------------------------------

    def _countdown_and_revert(
        self,
        duration_seconds: int,
        on_complete: Optional[Callable],
    ) -> None:
        """
        Background thread that counts down and then reverts the distribution.
        Updates _remaining_seconds each second for UI progress bars.
        """
        try:
            for remaining in range(duration_seconds, 0, -1):
                self._remaining_seconds = remaining
                if not is_drift_active():
                    # External stop() was called
                    logger.info("Drift injection interrupted early.")
                    break
                time.sleep(1.0)
        finally:
            # Always revert, even if an exception occurs
            _set_drift_state(False)
            self.patient_stream.set_drifted(False)
            self._injection_active = False
            self._remaining_seconds = 0
            logger.warning("DRIFT INJECTION ENDED — distribution reverted to normal.")

            if on_complete:
                try:
                    on_complete()
                except Exception as exc:
                    logger.error("on_complete callback error: %s", exc)
