"""
Layer 4 – Verification & Feedback Loop
After each cleaning pulse, this module polls the perception layer to confirm
the blockage has been cleared. If not, it escalates pressure/duration for up
to MAX_ATTEMPTS before flagging a hard fault to the vehicle diagnostic system.

Escalation policy:
    Attempt 1 → Baseline parameters
    Attempt 2 → +25% pressure, +25% pulse
    Attempt 3 → +50% pressure, +50% pulse
    > 3       → Hard fault (physical damage; no further fluid waste)
"""

import time
import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable

logger = logging.getLogger(__name__)


class CleaningStatus(Enum):
    SUCCESS       = auto()  # Occlusion cleared
    RETRY         = auto()  # Still occluded; will retry
    HARD_FAULT    = auto()  # Exceeded max attempts; possible scratch/damage
    IN_PROGRESS   = auto()


@dataclass
class CleaningCycleResult:
    sensor_id: str
    attempts: int
    final_status: CleaningStatus
    fluid_consumed_ml: float
    duration_total_ms: float
    fault_code: str | None = None


@dataclass
class OcclusionState:
    """Tracks the state of a single ongoing cleaning cycle."""
    sensor_id: str
    pixel_coords: tuple[float, float]
    initial_confidence: float
    attempts: int = 0
    fluid_consumed_ml: float = 0.0
    started_at: float = field(default_factory=time.monotonic)


MAX_ATTEMPTS = 3
POLL_WAIT_MS = 50.0          # Post-fire settling time
DELTA_CLEAR_THRESHOLD = 0.15  # Confidence drop below this → occlusion cleared


class FeedbackController:
    """
    Orchestrates the full clean → verify → escalate loop.

    Usage:
        controller = FeedbackController(
            perception_fn=lambda sensor_id: perception_layer.check(sensor_id),
            diagnostic_fn=lambda fault: vehicle_diag.report(fault),
        )
        result = controller.run_cleaning_cycle(state, fire_fn, fluid_calc_fn)
    """

    def __init__(
        self,
        perception_fn: Callable[[str], float],
        diagnostic_fn: Callable[[str, str], None] | None = None,
        max_attempts: int = MAX_ATTEMPTS,
        poll_wait_ms: float = POLL_WAIT_MS,
        clear_threshold: float = DELTA_CLEAR_THRESHOLD,
    ):
        """
        Args:
            perception_fn:  Function that takes sensor_id and returns current
                            occlusion confidence (0.0 = clear, 1.0 = fully blocked).
            diagnostic_fn:  Optional callback to report hard faults to the vehicle
                            diagnostic bus (e.g. OBD-II, ROS2 diagnostics topic).
            max_attempts:   Number of cleaning attempts before hard fault.
            poll_wait_ms:   Milliseconds to wait after firing before re-checking.
            clear_threshold: Confidence below which we consider the lens clear.
        """
        self.perception_fn = perception_fn
        self.diagnostic_fn = diagnostic_fn
        self.max_attempts = max_attempts
        self.poll_wait_ms = poll_wait_ms
        self.clear_threshold = clear_threshold

    def run_cleaning_cycle(
        self,
        state: OcclusionState,
        fire_fn: Callable[[int], float],  # attempt_number → fluid_consumed_ml
    ) -> CleaningCycleResult:
        """
        Execute the full cleaning loop for a single occlusion.

        Args:
            state:    Occlusion tracking state object.
            fire_fn:  Callable that triggers a cleaning pulse given the attempt
                      number; returns the volume of fluid consumed (ml).

        Returns:
            CleaningCycleResult summarising the outcome.
        """
        t_start = time.monotonic()

        while state.attempts < self.max_attempts:
            state.attempts += 1
            logger.info("[%s] Cleaning attempt %d/%d",
                        state.sensor_id, state.attempts, self.max_attempts)

            fluid_used = fire_fn(state.attempts)
            state.fluid_consumed_ml += fluid_used

            # Wait for fluid to settle and clear
            time.sleep(self.poll_wait_ms / 1000.0)

            # Re-evaluate the previously occluded region
            current_confidence = self.perception_fn(state.sensor_id)
            logger.debug("[%s] Post-attempt confidence: %.3f", state.sensor_id, current_confidence)

            if current_confidence < self.clear_threshold:
                logger.info("[%s] Occlusion cleared after %d attempt(s).",
                            state.sensor_id, state.attempts)
                return CleaningCycleResult(
                    sensor_id=state.sensor_id,
                    attempts=state.attempts,
                    final_status=CleaningStatus.SUCCESS,
                    fluid_consumed_ml=state.fluid_consumed_ml,
                    duration_total_ms=(time.monotonic() - t_start) * 1000.0,
                )

        # Max attempts exceeded → hard fault
        fault_code = f"HARD_FAULT:{state.sensor_id}:OCCLUSION_PERSISTENT"
        logger.error("[%s] Hard fault after %d attempts. Code: %s",
                     state.sensor_id, self.max_attempts, fault_code)

        if self.diagnostic_fn:
            self.diagnostic_fn(state.sensor_id, fault_code)

        return CleaningCycleResult(
            sensor_id=state.sensor_id,
            attempts=state.attempts,
            final_status=CleaningStatus.HARD_FAULT,
            fluid_consumed_ml=state.fluid_consumed_ml,
            duration_total_ms=(time.monotonic() - t_start) * 1000.0,
            fault_code=fault_code,
        )


class ReservoirMonitor:
    """Tracks fluid reservoir level and warns when low."""

    def __init__(self, capacity_ml: float = 500.0, warn_threshold_pct: float = 0.15):
        self.capacity_ml = capacity_ml
        self.warn_threshold_ml = capacity_ml * warn_threshold_pct
        self._level_ml = capacity_ml

    def consume(self, volume_ml: float):
        self._level_ml = max(0.0, self._level_ml - volume_ml)
        if self._level_ml < self.warn_threshold_ml:
            logger.warning("Fluid reservoir low: %.1f ml remaining (%.0f%%)",
                           self._level_ml, self.level_pct * 100)

    @property
    def level_ml(self) -> float:
        return self._level_ml

    @property
    def level_pct(self) -> float:
        return self._level_ml / self.capacity_ml

    @property
    def is_empty(self) -> bool:
        return self._level_ml < 1.0
