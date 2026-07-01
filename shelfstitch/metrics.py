"""Quantitative evaluation against ground truth (synthetic-demo mode only).

When a bay carries a ``ground_truth.png`` (produced by the demo generator), we score
the composite objectively. The composite and ground truth differ in size, framing and
residual perspective, so we register the composite onto the ground truth with a SIFT
homography and compute PSNR / SSIM only over the validly-covered region.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


@dataclass
class Scores:
    psnr: float
    ssim: float
    coverage: float  # fraction of ground-truth pixels covered by the composite

    def __str__(self) -> str:
        return (f"PSNR={self.psnr:.2f} dB  SSIM={self.ssim:.4f}  "
                f"coverage={self.coverage * 100:.1f}%")


def _register(image: np.ndarray, reference: np.ndarray
              ) -> Tuple[np.ndarray, np.ndarray]:
    """Warp ``image`` onto ``reference`` via a SIFT homography.

    Returns the warped composite and its validity mask (both at reference size). Falls
    back to a plain resize (full mask) if not enough matches are found.
    """
    ref_h, ref_w = reference.shape[:2]
    resized = cv2.resize(image, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
    full_mask = np.full((ref_h, ref_w), 255, np.uint8)

    sift = cv2.SIFT_create(6000)
    g1 = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return resized, full_mask

    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 20:
        return resized, full_mask

    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return resized, full_mask

    warped = cv2.warpPerspective(resized, H, (ref_w, ref_h))
    mask = cv2.warpPerspective(np.full(resized.shape[:2], 255, np.uint8), H, (ref_w, ref_h))
    return warped, mask


def evaluate(composite: np.ndarray, ground_truth: np.ndarray) -> Scores:
    """Return PSNR/SSIM of ``composite`` vs ``ground_truth`` over the covered region."""
    aligned, mask = _register(composite, ground_truth)
    valid = mask > 0
    coverage = float(valid.mean())
    if coverage < 0.05:
        return Scores(psnr=0.0, ssim=0.0, coverage=coverage)

    # PSNR over valid pixels only
    a = aligned.astype(np.float32)
    g = ground_truth.astype(np.float32)
    mse = float(((a - g) ** 2)[valid].mean())
    psnr = 99.0 if mse < 1e-6 else float(10 * np.log10((255.0 ** 2) / mse))

    # SSIM: full map, averaged over valid pixels
    _, ssim_map = structural_similarity(ground_truth, aligned, channel_axis=2, full=True)
    ssim = float(ssim_map[valid].mean())
    return Scores(psnr=psnr, ssim=ssim, coverage=coverage)
