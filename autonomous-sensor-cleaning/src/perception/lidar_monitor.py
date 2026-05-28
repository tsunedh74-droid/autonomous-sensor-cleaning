"""
Layer 1 – LiDAR Point Cloud Occlusion Monitor
Detects persistent zero-return shadow zones in the rotating point cloud,
which indicate a physical blockage on the LiDAR aperture.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class LidarShadowZone:
    """A persistent zero-return angular sector in the LiDAR sweep."""
    azimuth_range: tuple[float, float]   # (start_deg, end_deg)
    elevation_range: tuple[float, float] # (min_deg, max_deg)
    persistence_count: int               # Consecutive scans this persisted
    angular_centroid: tuple[float, float] # (azimuth_deg, elevation_deg)


class LidarOcclusionMonitor:
    """
    Monitors rotating LiDAR point clouds for angular sectors where
    returns consistently drop to zero across multiple full rotations.

    Algorithm:
      1. Bin each scan into an azimuth×elevation occupancy grid.
      2. Accumulate a 'return count' map over N scans.
      3. Sectors below a return-density threshold for K consecutive scans
         are flagged as shadow zones (potential blockages).
    """

    def __init__(
        self,
        azimuth_bins: int = 360,
        elevation_bins: int = 32,
        azimuth_range: tuple[float, float] = (0.0, 360.0),
        elevation_range: tuple[float, float] = (-15.0, 15.0),
        window_size: int = 5,
        min_density_threshold: float = 0.1,
        min_shadow_persistence: int = 3,
    ):
        self.azimuth_bins = azimuth_bins
        self.elevation_bins = elevation_bins
        self.azimuth_range = azimuth_range
        self.elevation_range = elevation_range
        self.window_size = window_size
        self.min_density_threshold = min_density_threshold
        self.min_shadow_persistence = min_shadow_persistence

        self._density_buffer: list[np.ndarray] = []
        self._persistence_map = np.zeros((azimuth_bins, elevation_bins), dtype=np.int32)

    def update(self, point_cloud: np.ndarray) -> list[LidarShadowZone]:
        """
        Process a single LiDAR sweep and return detected shadow zones.

        Args:
            point_cloud: (N, 3+) array of XYZ (and optional intensity) points.

        Returns:
            List of LidarShadowZone objects.
        """
        density = self._compute_density_map(point_cloud)
        self._density_buffer.append(density)
        if len(self._density_buffer) > self.window_size:
            self._density_buffer.pop(0)

        if len(self._density_buffer) < self.window_size:
            return []

        mean_density = np.mean(np.stack(self._density_buffer, axis=0), axis=0)

        shadow_mask = mean_density < self.min_density_threshold
        self._persistence_map[shadow_mask] += 1
        self._persistence_map[~shadow_mask] = 0

        return self._extract_shadow_zones()

    def _compute_density_map(self, point_cloud: np.ndarray) -> np.ndarray:
        """Convert XYZ points to a normalised azimuth×elevation density grid."""
        x, y, z = point_cloud[:, 0], point_cloud[:, 1], point_cloud[:, 2]
        r = np.sqrt(x**2 + y**2 + z**2) + 1e-9

        azimuth_deg = np.degrees(np.arctan2(y, x)) % 360.0
        elevation_deg = np.degrees(np.arcsin(np.clip(z / r, -1.0, 1.0)))

        az_min, az_max = self.azimuth_range
        el_min, el_max = self.elevation_range

        az_idx = np.clip(
            ((azimuth_deg - az_min) / (az_max - az_min) * self.azimuth_bins).astype(int),
            0, self.azimuth_bins - 1,
        )
        el_idx = np.clip(
            ((elevation_deg - el_min) / (el_max - el_min) * self.elevation_bins).astype(int),
            0, self.elevation_bins - 1,
        )

        density = np.zeros((self.azimuth_bins, self.elevation_bins), dtype=np.float32)
        np.add.at(density, (az_idx, el_idx), 1.0)

        max_count = density.max()
        if max_count > 0:
            density /= max_count

        return density

    def _extract_shadow_zones(self) -> list[LidarShadowZone]:
        persistent = self._persistence_map >= self.min_shadow_persistence

        az_min, az_max = self.azimuth_range
        el_min, el_max = self.elevation_range
        az_step = (az_max - az_min) / self.azimuth_bins
        el_step = (el_max - el_min) / self.elevation_bins

        zones = []
        labeled = np.zeros_like(persistent, dtype=np.int32)
        label = 1

        for az in range(self.azimuth_bins):
            for el in range(self.elevation_bins):
                if persistent[az, el] and labeled[az, el] == 0:
                    component = self._flood_fill(persistent, labeled, az, el, label)
                    if component:
                        az_indices, el_indices = zip(*component)
                        az_center = float(np.mean(az_indices)) * az_step + az_min
                        el_center = float(np.mean(el_indices)) * el_step + el_min
                        zones.append(
                            LidarShadowZone(
                                azimuth_range=(
                                    min(az_indices) * az_step + az_min,
                                    max(az_indices) * az_step + az_min,
                                ),
                                elevation_range=(
                                    min(el_indices) * el_step + el_min,
                                    max(el_indices) * el_step + el_min,
                                ),
                                persistence_count=int(
                                    self._persistence_map[az_indices[0], el_indices[0]]
                                ),
                                angular_centroid=(az_center, el_center),
                            )
                        )
                    label += 1

        return zones

    def _flood_fill(self, mask, labeled, start_az, start_el, label):
        stack = [(start_az, start_el)]
        component = []
        while stack:
            az, el = stack.pop()
            if az < 0 or az >= self.azimuth_bins or el < 0 or el >= self.elevation_bins:
                continue
            if not mask[az, el] or labeled[az, el] != 0:
                continue
            labeled[az, el] = label
            component.append((az, el))
            stack.extend([(az+1, el), (az-1, el), (az, el+1), (az, el-1)])
        return component
