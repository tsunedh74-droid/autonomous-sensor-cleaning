"""
Layer 1 – Sensor Fusion Cross-Validation
Compares camera occlusion reports against LiDAR shadow zones to determine
whether an anomaly is a lens blockage vs. a real physical object in the scene.
"""

import numpy as np
from dataclasses import dataclass
from enum import Enum, auto

from .camera_monitor import OcclusionRegion
from .lidar_monitor import LidarShadowZone


class OcclusionClassification(Enum):
    LENS_BLOCKAGE = auto()       # Camera occlusion NOT confirmed by LiDAR → lens dirt
    REAL_OBJECT = auto()         # Both sensors agree → physical object in world
    LIDAR_BLOCKAGE = auto()      # LiDAR shadow without camera match → LiDAR aperture blocked
    UNRESOLVED = auto()          # Insufficient evidence


@dataclass
class ValidationResult:
    classification: OcclusionClassification
    camera_region: OcclusionRegion | None
    lidar_zone: LidarShadowZone | None
    confidence: float
    action_required: bool


class FusionValidator:
    """
    Cross-validates anomalies between camera and LiDAR to distinguish
    lens-level occlusions from genuine objects in the environment.

    Key Logic:
    - Camera flags top-left quadrant as blocked.
    - LiDAR shows a clear path in that exact spatial vector.
    → Confirmed isolated lens occlusion; cleaning is appropriate.

    - Camera flags AND LiDAR shadow in the same vector.
    → Physical object; AV should navigate, NOT clean.
    """

    def __init__(
        self,
        camera_intrinsic_matrix: np.ndarray,
        angular_tolerance_deg: float = 5.0,
        agreement_threshold: float = 0.6,
    ):
        """
        Args:
            camera_intrinsic_matrix: 3×3 K matrix for the primary camera.
            angular_tolerance_deg: How close (in degrees) a LiDAR zone must be
                to a camera occlusion centroid to count as spatial agreement.
            agreement_threshold: Confidence above which we commit to classification.
        """
        self.K = camera_intrinsic_matrix
        self.K_inv = np.linalg.inv(camera_intrinsic_matrix)
        self.angular_tolerance = angular_tolerance_deg
        self.agreement_threshold = agreement_threshold

    def validate(
        self,
        camera_regions: list[OcclusionRegion],
        lidar_zones: list[LidarShadowZone],
    ) -> list[ValidationResult]:
        """
        Cross-validate all reported anomalies and classify each one.

        Returns a list of ValidationResult, one per camera_region (plus any
        unmatched LiDAR zones flagged as LIDAR_BLOCKAGE).
        """
        results = []
        matched_lidar_indices: set[int] = set()

        for cam_region in camera_regions:
            cam_vector = self._pixel_to_ray(cam_region.pixel_coords)
            cam_az, cam_el = self._ray_to_angular(cam_vector)

            best_match_idx = None
            best_angular_dist = float("inf")

            for idx, lidar_zone in enumerate(lidar_zones):
                lidar_az, lidar_el = lidar_zone.angular_centroid
                dist = self._angular_distance(
                    cam_az, cam_el, lidar_az, lidar_el
                )
                if dist < best_angular_dist:
                    best_angular_dist = dist
                    best_match_idx = idx

            if best_match_idx is not None and best_angular_dist <= self.angular_tolerance:
                # Spatial agreement → likely a real-world object
                matched_lidar_indices.add(best_match_idx)
                confidence = cam_region.confidence * (
                    1.0 - best_angular_dist / self.angular_tolerance
                )
                results.append(
                    ValidationResult(
                        classification=OcclusionClassification.REAL_OBJECT,
                        camera_region=cam_region,
                        lidar_zone=lidar_zones[best_match_idx],
                        confidence=float(np.clip(confidence, 0.0, 1.0)),
                        action_required=False,
                    )
                )
            else:
                # No LiDAR match → camera sees something the world doesn't → lens dirt
                confidence = cam_region.confidence
                results.append(
                    ValidationResult(
                        classification=(
                            OcclusionClassification.LENS_BLOCKAGE
                            if confidence >= self.agreement_threshold
                            else OcclusionClassification.UNRESOLVED
                        ),
                        camera_region=cam_region,
                        lidar_zone=None,
                        confidence=confidence,
                        action_required=confidence >= self.agreement_threshold,
                    )
                )

        # Flag unmatched LiDAR zones as potential LiDAR aperture blockages
        for idx, lidar_zone in enumerate(lidar_zones):
            if idx not in matched_lidar_indices:
                results.append(
                    ValidationResult(
                        classification=OcclusionClassification.LIDAR_BLOCKAGE,
                        camera_region=None,
                        lidar_zone=lidar_zone,
                        confidence=0.5,
                        action_required=True,
                    )
                )

        return results

    def _pixel_to_ray(self, pixel_coords: tuple[float, float]) -> np.ndarray:
        """Back-project pixel (u,v) to a unit ray using inverse K matrix."""
        u, v = pixel_coords
        homogeneous = np.array([u, v, 1.0])
        ray = self.K_inv @ homogeneous
        return ray / (np.linalg.norm(ray) + 1e-9)

    @staticmethod
    def _ray_to_angular(ray: np.ndarray) -> tuple[float, float]:
        """Convert a unit 3D ray to (azimuth_deg, elevation_deg)."""
        x, y, z = ray
        azimuth = float(np.degrees(np.arctan2(y, x))) % 360.0
        r_xy = np.sqrt(x**2 + y**2)
        elevation = float(np.degrees(np.arctan2(z, r_xy + 1e-9)))
        return azimuth, elevation

    @staticmethod
    def _angular_distance(az1: float, el1: float, az2: float, el2: float) -> float:
        """Great-circle-like angular distance between two (az, el) directions."""
        d_az = np.radians(az2 - az1)
        d_el = np.radians(el2 - el1)
        a = np.sin(d_el / 2)**2 + np.cos(np.radians(el1)) * np.cos(np.radians(el2)) * np.sin(d_az / 2)**2
        return float(np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))))
