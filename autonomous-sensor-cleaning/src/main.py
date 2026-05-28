"""
Autonomous Sensor Self-Cleaning System – Main Orchestrator
Wires all four layers together into a single real-time processing loop.

Entry point:
    python -m src.main --config configs/default.yaml
"""

import argparse
import logging
import time
import numpy as np

from .perception.camera_monitor import CameraOcclusionMonitor
from .perception.lidar_monitor import LidarOcclusionMonitor
from .perception.fusion_validator import FusionValidator, OcclusionClassification
from .localization.occlusion_cnn import OcclusionCNNInference
from .localization.coord_transform import CoordinateTransformer, build_default_intrinsic_matrix
from .localization.fluid_calculator import FluidDynamicsCalculator, OcclusionMaterial
from .actuation.valve_controller import MicroValveController
from .feedback.post_action_poll import FeedbackController, OcclusionState, ReservoirMonitor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s: %(message)s")
logger = logging.getLogger("sensor_cleaner.main")


class SensorCleaningSystem:
    """
    Top-level orchestrator: detection → localization → actuation → verification.
    """

    SENSOR_ID = "front_camera_0"

    def __init__(self, config: dict | None = None):
        cfg = config or {}

        K = build_default_intrinsic_matrix(
            image_width=cfg.get("image_width", 1920),
            image_height=cfg.get("image_height", 1080),
            fov_horizontal_deg=cfg.get("fov_deg", 90.0),
        )

        # --- Layer 1 ---
        self.camera_monitor = CameraOcclusionMonitor(
            window_size=cfg.get("window_size", 10),
            confidence_threshold=cfg.get("camera_confidence", 0.7),
        )
        self.lidar_monitor = LidarOcclusionMonitor(
            window_size=cfg.get("lidar_window", 5),
        )
        self.fusion_validator = FusionValidator(camera_intrinsic_matrix=K)

        # --- Layer 2 ---
        self.coord_transformer = CoordinateTransformer(
            camera_intrinsic_matrix=K,
            image_width_px=cfg.get("image_width", 1920),
            image_height_px=cfg.get("image_height", 1080),
        )
        self.fluid_calculator = FluidDynamicsCalculator()

        # --- Layer 3 ---
        self.valve_controller = MicroValveController(
            num_valves=cfg.get("num_valves", 16),
        )

        # --- Layer 4 ---
        self.reservoir = ReservoirMonitor(
            capacity_ml=cfg.get("reservoir_ml", 500.0),
        )
        self._active_state: OcclusionState | None = None
        self.feedback_controller = FeedbackController(
            perception_fn=self._check_occlusion_confidence,
            diagnostic_fn=self._report_fault,
        )

        # Runtime state
        self._last_cnn_confidence: float = 0.0

    def process_frame(
        self,
        camera_frame: np.ndarray,
        lidar_cloud: np.ndarray | None = None,
        vehicle_speed_ms: float = 0.0,
    ):
        """
        Process a single sensor frame through the full pipeline.

        Args:
            camera_frame:     Latest BGR camera frame.
            lidar_cloud:      Optional (N,3) LiDAR point cloud.
            vehicle_speed_ms: Current vehicle speed in m/s.
        """
        if self.reservoir.is_empty:
            logger.warning("Fluid reservoir empty — cleaning disabled.")
            return

        # --- Layer 1: Anomaly Detection ---
        cam_regions = self.camera_monitor.update(camera_frame)
        lidar_zones = self.lidar_monitor.update(lidar_cloud) if lidar_cloud is not None else []

        if not cam_regions and not lidar_zones:
            return

        validation_results = self.fusion_validator.validate(cam_regions, lidar_zones)

        for result in validation_results:
            if not result.action_required:
                continue
            if result.classification != OcclusionClassification.LENS_BLOCKAGE:
                continue

            cam_region = result.camera_region
            if cam_region is None:
                continue

            logger.info("Lens blockage confirmed at pixel (%.0f, %.0f) conf=%.2f",
                        *cam_region.pixel_coords, result.confidence)

            # --- Layer 2: Localization ---
            nozzle_target = self.coord_transformer.pixel_to_nozzle_target(cam_region.pixel_coords)

            # Determine material class (use CNN if available, else default to DIRT)
            material = OcclusionMaterial.DIRT

            # --- Layers 3 + 4: Actuation + Feedback ---
            self._active_state = OcclusionState(
                sensor_id=self.SENSOR_ID,
                pixel_coords=cam_region.pixel_coords,
                initial_confidence=result.confidence,
            )
            self._last_cnn_confidence = result.confidence

            def fire_fn(attempt: int) -> float:
                fluid_params = self.fluid_calculator.compute(
                    material=material,
                    vehicle_speed_ms=vehicle_speed_ms,
                    lens_position_norm=(
                        nozzle_target.lens_surface_coords[0] / 15.0,
                        nozzle_target.lens_surface_coords[1] / 15.0,
                    ),
                    attempt_number=attempt,
                )
                self.valve_controller.fire(nozzle_target, fluid_params)
                self.reservoir.consume(fluid_params.estimated_volume_ml)
                return fluid_params.estimated_volume_ml

            result_cycle = self.feedback_controller.run_cleaning_cycle(
                self._active_state, fire_fn
            )
            logger.info("Cleaning cycle: %s | %d attempts | %.3f ml consumed",
                        result_cycle.final_status.name,
                        result_cycle.attempts,
                        result_cycle.fluid_consumed_ml)

    def _check_occlusion_confidence(self, sensor_id: str) -> float:
        """Simulated re-check; replace with live perception query."""
        # In production: re-run camera monitor on latest frame and return confidence
        degraded = self._last_cnn_confidence * 0.5
        self._last_cnn_confidence = degraded
        return degraded

    def _report_fault(self, sensor_id: str, fault_code: str):
        logger.error("VEHICLE DIAGNOSTIC FAULT | sensor=%s | code=%s", sensor_id, fault_code)


def main():
    parser = argparse.ArgumentParser(description="Autonomous Sensor Self-Cleaning System")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = {}
    try:
        import yaml
        with open(args.config) as f:
            config = yaml.safe_load(f) or {}
    except (ImportError, FileNotFoundError):
        logger.info("No config file loaded; using defaults.")

    system = SensorCleaningSystem(config)
    logger.info("System initialised. Ready for sensor frames.")

    # Demo: generate synthetic frames
    try:
        while True:
            dummy_frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
            system.process_frame(dummy_frame, vehicle_speed_ms=14.0)
            time.sleep(0.033)  # ~30 FPS
    except KeyboardInterrupt:
        logger.info("Shutting down.")


if __name__ == "__main__":
    main()
