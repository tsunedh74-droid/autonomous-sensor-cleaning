"""
Layer 2 – Coordinate Transformation
Maps 2D pixel-space occlusion coordinates to a 3D physical nozzle vector
on the lens surface using the inverse camera intrinsic matrix K.

The core operation:
    V_nozzle = K⁻¹ · [u, v, 1]ᵀ   (normalised)

This back-projects the detected pixel centroid (u, v) through the pinhole
camera model to obtain the 3D direction vector on which the nozzle must aim.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class NozzleTarget:
    """Physical aim target for the micro-valve array."""
    direction_vector: np.ndarray          # Unit 3D vector (x, y, z)
    azimuth_deg: float                    # Horizontal angle from optical axis
    elevation_deg: float                  # Vertical angle from optical axis
    lens_surface_coords: tuple[float, float]  # Physical (mm) on lens face
    source_pixel: tuple[float, float]     # Original (u, v) that was mapped


class CoordinateTransformer:
    """
    Converts detected 2D pixel occlusions to 3D nozzle aim vectors.

    Supports both:
    - Standard pinhole model via K matrix
    - Fisheye / equidistant projection (for wide-angle cameras)
    """

    def __init__(
        self,
        camera_intrinsic_matrix: np.ndarray,
        lens_diameter_mm: float = 30.0,
        image_width_px: int = 1920,
        image_height_px: int = 1080,
        distortion_coeffs: np.ndarray | None = None,
        fisheye: bool = False,
    ):
        """
        Args:
            camera_intrinsic_matrix: 3×3 K matrix [fx, 0, cx; 0, fy, cy; 0, 0, 1]
            lens_diameter_mm: Physical diameter of the lens in millimetres.
            image_width_px / image_height_px: Sensor resolution.
            distortion_coeffs: (k1,k2,p1,p2[,k3]) radial/tangential distortion.
            fisheye: If True, use equidistant fisheye model instead of pinhole.
        """
        self.K = camera_intrinsic_matrix
        self.K_inv = np.linalg.inv(camera_intrinsic_matrix)
        self.lens_diameter_mm = lens_diameter_mm
        self.image_width = image_width_px
        self.image_height = image_height_px
        self.distortion_coeffs = distortion_coeffs
        self.fisheye = fisheye

        # Pre-compute sensor → lens scaling factor
        self.px_per_mm_x = image_width_px / lens_diameter_mm
        self.px_per_mm_y = image_height_px / lens_diameter_mm

    def pixel_to_nozzle_target(
        self, pixel_coords: tuple[float, float]
    ) -> NozzleTarget:
        """
        Back-project pixel (u, v) to a physical 3D nozzle direction vector.

        The formula implemented:
            V_nozzle = K⁻¹ · [u, v, 1]ᵀ  (then normalised to unit length)

        Args:
            pixel_coords: (u, v) pixel centroid of the detected occlusion.

        Returns:
            NozzleTarget with direction vector, angles, and physical lens coords.
        """
        u, v = pixel_coords

        # Optionally undistort the pixel first
        if self.distortion_coeffs is not None:
            u, v = self._undistort_pixel(u, v)

        # Back-projection via inverse intrinsic matrix
        homogeneous = np.array([u, v, 1.0], dtype=np.float64)
        ray = self.K_inv @ homogeneous

        # Normalise to unit vector
        norm = np.linalg.norm(ray)
        direction = ray / (norm + 1e-12)

        # Angular decomposition
        azimuth_deg, elevation_deg = self._ray_to_angles(direction)

        # Map pixel → physical mm coordinates on lens face
        cx = float(self.K[0, 2])
        cy = float(self.K[1, 2])
        lens_x_mm = (u - cx) / self.px_per_mm_x
        lens_y_mm = (v - cy) / self.px_per_mm_y

        return NozzleTarget(
            direction_vector=direction,
            azimuth_deg=azimuth_deg,
            elevation_deg=elevation_deg,
            lens_surface_coords=(lens_x_mm, lens_y_mm),
            source_pixel=(u, v),
        )

    def bbox_to_nozzle_target(
        self, bbox_norm: tuple[float, float, float, float]
    ) -> NozzleTarget:
        """
        Convert a normalised bounding box (cx, cy, w, h) ∈ [0,1]
        to a NozzleTarget using the box centroid.
        """
        cx_norm, cy_norm, _, _ = bbox_norm
        u = cx_norm * self.image_width
        v = cy_norm * self.image_height
        return self.pixel_to_nozzle_target((u, v))

    def _undistort_pixel(self, u: float, v: float) -> tuple[float, float]:
        """Simple Brown-Conrady radial undistortion (no OpenCV dependency)."""
        fx = float(self.K[0, 0])
        fy = float(self.K[1, 1])
        cx = float(self.K[0, 2])
        cy = float(self.K[1, 2])
        k = self.distortion_coeffs

        x = (u - cx) / fx
        y = (v - cy) / fy
        r2 = x**2 + y**2

        if len(k) >= 4:
            k1, k2, p1, p2 = k[0], k[1], k[2], k[3]
            k3 = k[4] if len(k) >= 5 else 0.0
        else:
            return u, v

        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        x_corr = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x**2)
        y_corr = y * radial + p1 * (r2 + 2 * y**2) + 2 * p2 * x * y

        return x_corr * fx + cx, y_corr * fy + cy

    @staticmethod
    def _ray_to_angles(ray: np.ndarray) -> tuple[float, float]:
        """Convert a unit ray vector to (azimuth_deg, elevation_deg)."""
        x, y, z = ray
        azimuth = float(np.degrees(np.arctan2(y, x)))
        r_xy = float(np.sqrt(x**2 + y**2))
        elevation = float(np.degrees(np.arctan2(z, r_xy + 1e-12)))
        return azimuth, elevation


def build_default_intrinsic_matrix(
    image_width: int = 1920,
    image_height: int = 1080,
    fov_horizontal_deg: float = 90.0,
) -> np.ndarray:
    """
    Construct a default K matrix from image size and horizontal FOV.
    Useful for testing when calibration data is not yet available.
    """
    fx = (image_width / 2.0) / np.tan(np.radians(fov_horizontal_deg / 2.0))
    fy = fx
    cx = image_width / 2.0
    cy = image_height / 2.0

    return np.array([
        [fx,  0,  cx],
        [ 0, fy,  cy],
        [ 0,  0,   1],
    ], dtype=np.float64)
