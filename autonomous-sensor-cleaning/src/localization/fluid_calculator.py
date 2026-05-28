"""
Layer 2 – Fluid Dynamics Calculator
Determines optimal pump pressure (PSI) and valve pulse duration (ms) to
dislodge a specific occlusion, accounting for vehicle speed (wind resistance)
and the physical position of the blockage on the lens.

Model overview:
    Required jet momentum = f(material_class, lens_position, adhesion_model)
    Required pressure     = jet_momentum / (nozzle_area × efficiency × wind_factor)
    Pulse duration        = required_volume / (flow_rate(pressure))
"""

import math
from dataclasses import dataclass
from enum import IntEnum


class OcclusionMaterial(IntEnum):
    CLEAN        = 0
    DIRT         = 1   # Dry dust / loose particulate
    MUD          = 2   # Wet clay-based adhesion
    ICE          = 3   # Frozen water film
    WATER_DROPLET = 4  # Standing water bead


@dataclass
class FluidParameters:
    """Computed actuation parameters for a single cleaning pulse."""
    pressure_psi: float         # Target manifold pressure
    pulse_duration_ms: float    # Valve open time in milliseconds
    flow_rate_ml_per_s: float   # Expected volumetric flow at this pressure
    estimated_volume_ml: float  # Fluid to be consumed per pulse
    wind_compensation: float    # Multiplier applied to pressure for wind resistance
    material: OcclusionMaterial


# --- Material adhesion properties (empirically tuned) ---
_MATERIAL_CONFIG = {
    OcclusionMaterial.DIRT:          {"base_psi": 25.0,  "base_ms": 80.0,  "viscosity": 1.0},
    OcclusionMaterial.MUD:           {"base_psi": 45.0,  "base_ms": 150.0, "viscosity": 3.5},
    OcclusionMaterial.ICE:           {"base_psi": 60.0,  "base_ms": 200.0, "viscosity": 1.2},
    OcclusionMaterial.WATER_DROPLET: {"base_psi": 15.0,  "base_ms": 40.0,  "viscosity": 1.0},
    OcclusionMaterial.CLEAN:         {"base_psi":  0.0,  "base_ms":  0.0,  "viscosity": 1.0},
}

# Nozzle hardware constants
NOZZLE_ORIFICE_DIAMETER_MM = 0.3   # Micro-valve orifice
NOZZLE_EFFICIENCY           = 0.82  # Discharge coefficient
FLUID_DENSITY_KG_M3         = 998.0 # Water at 20°C
MAX_PUMP_PSI                = 120.0
MAX_PULSE_MS                = 500.0


class FluidDynamicsCalculator:
    """
    Computes required pressure and pulse duration for targeted lens cleaning.

    Wind resistance model:
        At high vehicle speed, an opposing air stream reduces effective jet
        momentum at the lens surface. Pressure is scaled by:
            wind_factor = 1 + (v_vehicle / v_reference)²
        where v_reference = 30 m/s (≈108 km/h).
    """

    REFERENCE_SPEED_MS = 30.0  # m/s

    def __init__(
        self,
        max_pump_psi: float = MAX_PUMP_PSI,
        nozzle_orifice_mm: float = NOZZLE_ORIFICE_DIAMETER_MM,
        efficiency: float = NOZZLE_EFFICIENCY,
    ):
        self.max_pump_psi = max_pump_psi
        self.nozzle_orifice_m = nozzle_orifice_mm * 1e-3
        self.nozzle_area_m2 = math.pi * (self.nozzle_orifice_m / 2.0) ** 2
        self.efficiency = efficiency

    def compute(
        self,
        material: OcclusionMaterial,
        vehicle_speed_ms: float = 0.0,
        lens_position_norm: tuple[float, float] = (0.0, 0.0),
        attempt_number: int = 1,
    ) -> FluidParameters:
        """
        Compute actuation parameters for a single cleaning pulse.

        Args:
            material:             Detected occlusion material class.
            vehicle_speed_ms:     Current vehicle speed in m/s.
            lens_position_norm:   (x, y) position on lens in [-1, 1] range;
                                  edges may require higher pressure.
            attempt_number:       Escalates pressure on repeated attempts (1–3).

        Returns:
            FluidParameters with pressure, duration, and volume estimates.
        """
        if material == OcclusionMaterial.CLEAN:
            return FluidParameters(0.0, 0.0, 0.0, 0.0, 1.0, material)

        config = _MATERIAL_CONFIG[material]
        base_psi = config["base_psi"]
        base_ms  = config["base_ms"]

        # Edge penalty: blockages at the lens periphery need more momentum
        r = math.sqrt(lens_position_norm[0]**2 + lens_position_norm[1]**2)
        edge_factor = 1.0 + 0.3 * min(r, 1.0)

        # Wind compensation: opposing airstream reduces jet effectiveness
        wind_factor = 1.0 + (vehicle_speed_ms / self.REFERENCE_SPEED_MS) ** 2

        # Escalation on repeated attempts (max 3 before hard fault)
        attempt_factor = 1.0 + 0.25 * (attempt_number - 1)

        # Final pressure
        required_psi = base_psi * edge_factor * wind_factor * attempt_factor
        required_psi = min(required_psi, self.max_pump_psi)

        # Convert PSI → Pa for flow rate calculation
        pressure_pa = required_psi * 6894.76

        # Torricelli's theorem: v_jet = √(2 × P / ρ)  (simplified)
        v_jet_ms = math.sqrt(2.0 * pressure_pa / FLUID_DENSITY_KG_M3) * self.efficiency

        # Volumetric flow rate (m³/s) → ml/s
        flow_rate_m3_s = self.nozzle_area_m2 * v_jet_ms
        flow_rate_ml_s = flow_rate_m3_s * 1e6

        # Pulse duration: scale base_ms by material viscosity, edge, and attempt
        pulse_ms = base_ms * config["viscosity"] * edge_factor * attempt_factor
        pulse_ms = min(pulse_ms, MAX_PULSE_MS)

        # Fluid consumed per pulse
        volume_ml = flow_rate_ml_s * (pulse_ms / 1000.0)

        return FluidParameters(
            pressure_psi=round(required_psi, 2),
            pulse_duration_ms=round(pulse_ms, 1),
            flow_rate_ml_per_s=round(flow_rate_ml_s, 4),
            estimated_volume_ml=round(volume_ml, 4),
            wind_compensation=round(wind_factor, 3),
            material=material,
        )
