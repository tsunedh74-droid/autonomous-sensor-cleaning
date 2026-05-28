"""
Layer 3 – Micro-Valve Array Controller
Manages a static ring of solid-state micro-machined fluidic valves surrounding
the camera lens. Given a nozzle target vector, it selects the optimal subset
of valves to open and fires them with precise pressure and timing.

Physical layout:
    N valves equally spaced around a circular ring (default N=16).
    Each valve has a fixed angular position and can be independently activated.
    Multiple adjacent valves can be fired simultaneously for wide blockages.
"""

import time
import math
import logging
from dataclasses import dataclass, field
from enum import Enum, auto

from ..localization.coord_transform import NozzleTarget
from ..localization.fluid_calculator import FluidParameters

logger = logging.getLogger(__name__)


class ValveState(Enum):
    CLOSED = auto()
    OPEN   = auto()
    FAULT  = auto()


@dataclass
class Valve:
    """Represents a single micro-valve in the ring array."""
    index: int
    azimuth_deg: float       # Fixed angular position of this valve
    elevation_deg: float     # Fixed elevation (0 = horizontal plane)
    state: ValveState = ValveState.CLOSED
    fire_count: int = 0
    fault: bool = False


@dataclass
class FireEvent:
    """Record of a single valve actuation event."""
    valve_indices: list[int]
    pressure_psi: float
    pulse_duration_ms: float
    timestamp: float = field(default_factory=time.monotonic)
    success: bool | None = None  # Set by feedback layer


class MicroValveController:
    """
    Controls the micro-valve ring array.

    Valve selection algorithm:
        1. Compute the angular difference between each valve's position
           and the target nozzle vector.
        2. Select all valves within `beam_width_deg` of the target.
        3. If no valve is within threshold, select the closest N valves.

    Hardware interface:
        In production, `_activate_valves()` and `_close_valves()` call
        the GPIO / SPI / CAN interface to the valve driver IC.
        Here they are simulated with logging stubs.
    """

    def __init__(
        self,
        num_valves: int = 16,
        ring_elevation_deg: float = 0.0,
        beam_width_deg: float = 22.5,
        max_simultaneous_valves: int = 3,
        hardware_interface=None,
    ):
        """
        Args:
            num_valves:              Number of valves in the ring.
            ring_elevation_deg:      Elevation of the valve plane (degrees).
            beam_width_deg:          Angular acceptance window for valve selection.
            max_simultaneous_valves: Safety cap on concurrent valve openings.
            hardware_interface:      Optional GPIO/SPI driver object.
        """
        self.beam_width_deg = beam_width_deg
        self.max_simultaneous_valves = max_simultaneous_valves
        self.hw = hardware_interface

        # Create uniformly spaced valve ring
        self.valves: list[Valve] = [
            Valve(
                index=i,
                azimuth_deg=(360.0 / num_valves) * i,
                elevation_deg=ring_elevation_deg,
            )
            for i in range(num_valves)
        ]

        self._fire_history: list[FireEvent] = []

    def fire(
        self,
        target: NozzleTarget,
        fluid_params: FluidParameters,
    ) -> FireEvent:
        """
        Select and fire the appropriate micro-valves for a given target.

        Args:
            target:       Physical nozzle aim direction (from CoordinateTransformer).
            fluid_params: Pressure + timing from FluidDynamicsCalculator.

        Returns:
            FireEvent record (also appended to internal history).
        """
        selected = self._select_valves(target.azimuth_deg, target.elevation_deg)

        if not selected:
            logger.warning("No valves selected for target az=%.1f° el=%.1f° — skipping",
                           target.azimuth_deg, target.elevation_deg)
            return FireEvent([], 0.0, 0.0)

        event = FireEvent(
            valve_indices=[v.index for v in selected],
            pressure_psi=fluid_params.pressure_psi,
            pulse_duration_ms=fluid_params.pulse_duration_ms,
        )

        logger.info("Firing valves %s | %.1f PSI | %.0f ms",
                    event.valve_indices, event.pressure_psi, event.pulse_duration_ms)

        self._set_pump_pressure(fluid_params.pressure_psi)
        self._activate_valves(selected)
        time.sleep(fluid_params.pulse_duration_ms / 1000.0)
        self._close_valves(selected)

        for v in selected:
            v.fire_count += 1

        self._fire_history.append(event)
        return event

    def _select_valves(
        self, target_az: float, target_el: float
    ) -> list[Valve]:
        """Return valves within beam_width_deg of the target direction."""
        scored = []
        for valve in self.valves:
            if valve.fault:
                continue
            dist = self._angular_dist(
                target_az, target_el,
                valve.azimuth_deg, valve.elevation_deg,
            )
            scored.append((dist, valve))

        scored.sort(key=lambda t: t[0])
        selected = [v for dist, v in scored if dist <= self.beam_width_deg]

        # Always pick at least 1, never exceed safety cap
        if not selected:
            selected = [scored[0][1]] if scored else []
        return selected[: self.max_simultaneous_valves]

    def get_fault_valves(self) -> list[Valve]:
        return [v for v in self.valves if v.fault]

    def reset_faults(self):
        for v in self.valves:
            v.fault = False
            v.state = ValveState.CLOSED

    # --- Hardware stubs (replace with real GPIO/SPI calls) ---

    def _set_pump_pressure(self, psi: float):
        logger.debug("PUMP: target pressure %.1f PSI", psi)
        if self.hw:
            self.hw.set_pressure(psi)

    def _activate_valves(self, valves: list[Valve]):
        for v in valves:
            v.state = ValveState.OPEN
            logger.debug("VALVE %d: OPEN", v.index)
            if self.hw:
                self.hw.open_valve(v.index)

    def _close_valves(self, valves: list[Valve]):
        for v in valves:
            v.state = ValveState.CLOSED
            logger.debug("VALVE %d: CLOSED", v.index)
            if self.hw:
                self.hw.close_valve(v.index)

    @staticmethod
    def _angular_dist(az1: float, el1: float, az2: float, el2: float) -> float:
        d_az = math.radians(az2 - az1)
        d_el = math.radians(el2 - el1)
        a = math.sin(d_el / 2)**2 + math.cos(math.radians(el1)) * math.cos(math.radians(el2)) * math.sin(d_az / 2)**2
        return math.degrees(2 * math.asin(math.sqrt(max(0.0, min(1.0, a)))))
