"""Local feature detection and description.

A thin wrapper that exposes SIFT (default), ORB and AKAZE behind one interface so
the rest of the pipeline is detector-agnostic. SIFT gives the most robust matches
for planar shelf fronts; ORB is fastest; AKAZE is a good binary-descriptor middle
ground. The choice also fixes the correct descriptor distance for matching
(L2 for SIFT, Hamming for ORB/AKAZE).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

_DETECTORS = ("sift", "orb", "akaze")


@dataclass
class Features:
    """Detected keypoints (as an (N, 2) float32 array) and their descriptors."""

    keypoints: np.ndarray          # (N, 2) x, y pixel coordinates
    descriptors: np.ndarray        # (N, D)
    norm_type: int                 # cv2.NORM_L2 or cv2.NORM_HAMMING
    size: Tuple[int, int]          # (height, width) of the source image

    def __len__(self) -> int:
        return int(self.keypoints.shape[0])


class FeatureExtractor:
    """Detect-and-describe wrapper for SIFT / ORB / AKAZE."""

    def __init__(self, detector: str = "sift", max_features: int = 4000) -> None:
        detector = detector.lower()
        if detector not in _DETECTORS:
            raise ValueError(f"detector must be one of {_DETECTORS}, got {detector!r}")
        self.detector_name = detector
        if detector == "sift":
            self._impl = cv2.SIFT_create(nfeatures=max_features)
            self.norm_type = cv2.NORM_L2
        elif detector == "orb":
            self._impl = cv2.ORB_create(nfeatures=max_features)
            self.norm_type = cv2.NORM_HAMMING
        else:  # akaze
            self._impl = cv2.AKAZE_create()
            self.norm_type = cv2.NORM_HAMMING

    def detect(self, image: np.ndarray) -> Features:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        # CLAHE improves keypoint repeatability under the per-capture brightness jitter
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        kps, desc = self._impl.detectAndCompute(gray, None)
        if desc is None or len(kps) == 0:
            pts = np.zeros((0, 2), np.float32)
            desc = np.zeros((0, 128 if self.detector_name == "sift" else 32),
                            np.float32 if self.norm_type == cv2.NORM_L2 else np.uint8)
            return Features(pts, desc, self.norm_type, gray.shape[:2])
        pts = np.array([kp.pt for kp in kps], dtype=np.float32)
        if self.norm_type == cv2.NORM_L2 and desc.dtype != np.float32:
            desc = desc.astype(np.float32)
        return Features(pts, desc, self.norm_type, gray.shape[:2])

    def detect_many(self, images: Sequence[np.ndarray]) -> List[Features]:
        return [self.detect(img) for img in images]
