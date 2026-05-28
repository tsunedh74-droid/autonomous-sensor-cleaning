"""
Layer 1 – Camera Degradation Detection
Monitors incoming video frames for static, out-of-focus occlusions by
comparing edge-map deltas against expected motion from vehicle ego-motion.
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class OcclusionRegion:
    """A detected static region suspected to be a lens occlusion."""
    bbox: tuple[int, int, int, int]   # (x, y, w, h) in pixel space
    confidence: float                  # 0.0 – 1.0
    frame_count: int                   # Frames this region has persisted
    pixel_coords: tuple[float, float]  # (u, v) centroid


class CameraOcclusionMonitor:
    """
    Detects lens blockages by tracking regions that remain statically blurred
    across multiple frames despite vehicle ego-motion.

    Algorithm:
      1. Compute edge map per frame (Canny).
      2. Track per-region edge variance across a rolling window.
      3. Regions with near-zero variance (static) but surrounding high variance
         (vehicle is moving) are flagged as occlusions.
    """

    def __init__(
        self,
        window_size: int = 10,
        edge_variance_threshold: float = 5.0,
        min_occlusion_area: int = 500,
        confidence_threshold: float = 0.7,
    ):
        self.window_size = window_size
        self.edge_variance_threshold = edge_variance_threshold
        self.min_occlusion_area = min_occlusion_area
        self.confidence_threshold = confidence_threshold

        self._frame_buffer: list[np.ndarray] = []
        self._edge_variance_map: Optional[np.ndarray] = None

    def update(self, frame: np.ndarray) -> list[OcclusionRegion]:
        """
        Process a new frame and return detected occlusion regions.

        Args:
            frame: BGR or grayscale image as a NumPy array.

        Returns:
            List of OcclusionRegion objects (may be empty).
        """
        gray = self._to_gray(frame)
        edges = cv2.Canny(gray, threshold1=50, threshold2=150)

        self._frame_buffer.append(edges.astype(np.float32))
        if len(self._frame_buffer) > self.window_size:
            self._frame_buffer.pop(0)

        if len(self._frame_buffer) < self.window_size:
            return []

        stack = np.stack(self._frame_buffer, axis=0)          # (T, H, W)
        self._edge_variance_map = np.var(stack, axis=0)        # (H, W)

        return self._extract_occlusions(self._edge_variance_map, frame.shape)

    def _extract_occlusions(
        self, variance_map: np.ndarray, frame_shape: tuple
    ) -> list[OcclusionRegion]:
        static_mask = (variance_map < self.edge_variance_threshold).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        static_mask = cv2.morphologyEx(static_mask, cv2.MORPH_CLOSE, kernel)
        static_mask = cv2.morphologyEx(static_mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(
            static_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        regions = []
        global_variance = float(np.mean(variance_map))

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_occlusion_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            roi_variance = float(np.mean(variance_map[y : y + h, x : x + w]))

            # Confidence: how static is the region vs the global frame motion?
            if global_variance < 1e-3:
                confidence = 0.0
            else:
                confidence = float(
                    np.clip(1.0 - (roi_variance / global_variance), 0.0, 1.0)
                )

            if confidence < self.confidence_threshold:
                continue

            centroid_u = x + w / 2.0
            centroid_v = y + h / 2.0

            regions.append(
                OcclusionRegion(
                    bbox=(x, y, w, h),
                    confidence=confidence,
                    frame_count=self.window_size,
                    pixel_coords=(centroid_u, centroid_v),
                )
            )

        return regions

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 3 and frame.shape[2] == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame
