"""Canvas layout and perspective correction.

Once every capture has a homography into the reference frame, we project all four
corners of each image to find the union bounding box, add a translation so the mosaic
starts at the origin, and warp each capture (and a coverage mask) into that shared
canvas. ``warpPerspective`` applies the full projective transform, so perspective
distortion between captures is removed in the process.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class WarpResult:
    warped: List[np.ndarray]        # each capture warped into the canvas (BGR uint8)
    masks: List[np.ndarray]         # uint8 coverage mask (0/255) per capture
    nodes: List[int]                # node index for each entry above
    canvas_size: Tuple[int, int]    # (width, height)
    placements: Dict[int, np.ndarray]  # node -> (4, 2) corner coords in the canvas


def _image_corners(h: int, w: int) -> np.ndarray:
    return np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)


def compute_canvas(images: Sequence[np.ndarray], H_global: Dict[int, np.ndarray],
                   nodes: Sequence[int]) -> Tuple[np.ndarray, Tuple[int, int],
                                                  Dict[int, np.ndarray]]:
    """Return (offset transform T, (canvas_w, canvas_h), corner placements)."""
    all_corners = []
    projected: Dict[int, np.ndarray] = {}
    for node in nodes:
        h, w = images[node].shape[:2]
        corners = _image_corners(h, w)
        proj = cv2.perspectiveTransform(corners, H_global[node]).reshape(-1, 2)
        projected[node] = proj
        all_corners.append(proj)
    pts = np.concatenate(all_corners, axis=0)
    xmin, ymin = np.floor(pts.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(pts.max(axis=0)).astype(int)
    T = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], dtype=np.float64)
    canvas_w = int(xmax - xmin)
    canvas_h = int(ymax - ymin)
    placements = {node: (proj - [xmin, ymin]) for node, proj in projected.items()}
    return T, (canvas_w, canvas_h), placements


def rectify_to_reference(composite: np.ndarray, reference: np.ndarray,
                         min_matches: int = 30) -> np.ndarray:
    """Rectify ``composite`` to the fronto-parallel geometry of a reference view.

    The capture-anchored mosaic inherits the reference capture's perspective (a global
    keystone). A fronto-parallel *overview* of the whole bay lets us remove that with
    one homography, giving a rectangular, planogram-ready composite — without losing
    resolution: the reference geometry is scaled back up to the composite's own scale.
    Returns the input unchanged if a reliable homography cannot be found.
    """
    ref_h, ref_w = reference.shape[:2]
    f = ref_h / composite.shape[0]                     # composite -> reference scale
    small = cv2.resize(composite, (max(1, int(composite.shape[1] * f)), ref_h),
                       interpolation=cv2.INTER_AREA)

    sift = cv2.SIFT_create(6000)
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), None)
    if d1 is None or d2 is None:
        return composite
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < min_matches:
        return composite
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H_s, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H_s is None:
        return composite

    # H(composite -> reference) then scale reference frame back up by 1/f
    down = np.diag([f, f, 1.0])
    up = np.diag([1.0 / f, 1.0 / f, 1.0])
    H_full = up @ H_s @ down
    out_w, out_h = int(round(ref_w / f)), int(round(ref_h / f))
    return cv2.warpPerspective(composite, H_full, (out_w, out_h), flags=cv2.INTER_LINEAR)


def warp_all(images: Sequence[np.ndarray], H_global: Dict[int, np.ndarray],
             nodes: Sequence[int],
             max_canvas_px: int = 60_000_000) -> WarpResult:
    """Warp every capture into the common canvas, returning images + masks."""
    T, (cw, ch), placements = compute_canvas(images, H_global, nodes)
    if cw * ch > max_canvas_px:
        raise ValueError(
            f"Canvas {cw}x{ch} exceeds {max_canvas_px} px; lower --sr or check inputs")

    warped: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    kept: List[int] = []
    for node in nodes:
        H = T @ H_global[node]
        w_img = cv2.warpPerspective(images[node], H, (cw, ch), flags=cv2.INTER_LINEAR)
        ones = np.full(images[node].shape[:2], 255, np.uint8)
        w_mask = cv2.warpPerspective(ones, H, (cw, ch), flags=cv2.INTER_NEAREST)
        warped.append(w_img)
        masks.append(w_mask)
        kept.append(node)
    return WarpResult(warped=warped, masks=masks, nodes=kept,
                      canvas_size=(cw, ch), placements=placements)
