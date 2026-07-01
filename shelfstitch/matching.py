"""Pairwise feature matching with geometric verification.

Matching is the heart of "detect where each image belongs": two captures overlap if
and only if their descriptors match *and* those matches are consistent with a single
homography. We use Lowe's ratio test to reject ambiguous matches, then RANSAC
homography estimation to keep only geometrically-consistent inliers. The surviving
inlier count is a robust overlap score used to build the placement graph.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .features import Features


@dataclass
class PairMatch:
    """Result of matching image ``i`` against image ``j``.

    ``H`` maps homogeneous points in image ``i`` to image ``j``.
    """

    i: int
    j: int
    H: np.ndarray
    num_inliers: int
    src_pts: np.ndarray   # inlier points in image i  (N, 2)
    dst_pts: np.ndarray   # inlier points in image j  (N, 2)


def _make_matcher(norm_type: int) -> cv2.DescriptorMatcher:
    """Brute-force matcher; correct distance is chosen from the descriptor type."""
    return cv2.BFMatcher(norm_type, crossCheck=False)


def match_pair(fa: Features, fb: Features, i: int, j: int,
               ratio: float = 0.75, min_inliers: int = 15,
               ransac_thresh: float = 4.0) -> Optional[PairMatch]:
    """Match features of image ``i`` to image ``j``; ``None`` if no reliable overlap."""
    if len(fa) < 4 or len(fb) < 4:
        return None
    matcher = _make_matcher(fa.norm_type)
    knn = matcher.knnMatch(fa.descriptors, fb.descriptors, k=2)

    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    if len(good) < min_inliers:
        return None

    src = np.float32([fa.keypoints[m.queryIdx] for m in good]).reshape(-1, 1, 2)
    dst = np.float32([fb.keypoints[m.trainIdx] for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh,
                                 maxIters=5000, confidence=0.999)
    if H is None or mask is None:
        return None
    mask = mask.ravel().astype(bool)
    num_inliers = int(mask.sum())
    if num_inliers < min_inliers:
        return None

    return PairMatch(
        i=i, j=j, H=H, num_inliers=num_inliers,
        src_pts=src[mask].reshape(-1, 2),
        dst_pts=dst[mask].reshape(-1, 2),
    )
