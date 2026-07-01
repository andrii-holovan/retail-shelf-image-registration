"""Seamless compositing of the warped captures.

Two blenders are provided:

* :func:`feather_blend` — fast distance-transform weighted average (a good baseline).
* :func:`multiband_blend` — Laplacian-pyramid multi-band blending, which blends low
  spatial frequencies over a wide transition and high frequencies over a narrow one.
  This removes both exposure seams and ghosting, and is the default.

Both are preceded by a lightweight per-image gain compensation that equalises overall
brightness (the captures carry a deliberate exposure/white-balance jitter). The
multi-band implementation is hand-rolled on top of ``cv2.pyrUp``/``pyrDown`` so it has
no dependency on the sometimes-fiddly ``cv2.detail`` bindings and clearly documents the
algorithm.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .io_utils import LOG


def _weight_maps(masks: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Per-image blend weights from the distance transform of each coverage mask.

    Distance-to-edge weighting makes a capture contribute most at its centre and fade
    towards its borders, which is exactly what feather / multi-band blending want.
    """
    weights = []
    for m in masks:
        dt = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 3)
        weights.append(dt.astype(np.float32))
    return weights


def _gain_compensate(images: Sequence[np.ndarray], masks: Sequence[np.ndarray]
                     ) -> List[np.ndarray]:
    """Equalise per-image, per-channel brightness/white-balance to a common target."""
    means = []  # (3,) BGR mean per image over its covered pixels
    for img, m in zip(images, masks):
        sel = m > 0
        means.append(img[sel].reshape(-1, 3).mean(axis=0) if sel.any()
                     else np.zeros(3, np.float32))
    stacked = np.array([mu for mu in means if mu.sum() > 0], np.float32)
    target = np.median(stacked, axis=0) if len(stacked) else np.ones(3, np.float32)
    out = []
    for img, mu in zip(images, means):
        gain = np.where(mu > 0, np.clip(target / np.maximum(mu, 1e-3), 0.7, 1.4), 1.0)
        out.append(np.clip(img.astype(np.float32) * gain.astype(np.float32), 0, 255))
    return out


def feather_blend(images: Sequence[np.ndarray], masks: Sequence[np.ndarray]
                  ) -> np.ndarray:
    """Weighted average using normalised distance-transform weights."""
    imgs = _gain_compensate(images, masks)
    weights = _weight_maps(masks)
    h, w = imgs[0].shape[:2]
    acc = np.zeros((h, w, 3), np.float32)
    wsum = np.zeros((h, w), np.float32)
    for img, wt in zip(imgs, weights):
        acc += img * wt[..., None]
        wsum += wt
    wsum = np.maximum(wsum, 1e-6)
    return np.clip(acc / wsum[..., None], 0, 255).astype(np.uint8)


def _gaussian_pyr(img: np.ndarray, levels: int) -> List[np.ndarray]:
    pyr = [img]
    for _ in range(levels):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _laplacian_pyr(img: np.ndarray, levels: int) -> List[np.ndarray]:
    gp = _gaussian_pyr(img, levels)
    lp = []
    for i in range(levels):
        size = (gp[i].shape[1], gp[i].shape[0])
        up = cv2.pyrUp(gp[i + 1], dstsize=size)
        lp.append(gp[i] - up)
    lp.append(gp[-1])
    return lp


def multiband_blend(images: Sequence[np.ndarray], masks: Sequence[np.ndarray],
                    num_bands: int = 5) -> np.ndarray:
    """Multi-band (Laplacian-pyramid) blend of the warped captures.

    Weights are normalised across all images per pixel, then each image's Laplacian
    pyramid is accumulated with its Gaussian-blurred weight pyramid. Accumulating on
    the fly avoids holding every image's full pyramid in memory at once.
    """
    if len(images) == 1:
        return images[0].copy()

    imgs = _gain_compensate(images, masks)
    h, w = imgs[0].shape[:2]
    # cap levels so the smallest pyramid level stays >= 1 px
    max_levels = int(np.floor(np.log2(max(1, min(h, w))))) - 1
    levels = int(np.clip(num_bands, 1, max(1, max_levels)))

    raw_weights = _weight_maps(masks)
    wsum = np.maximum(sum(raw_weights), 1e-6)

    lap_acc = None      # accumulator per pyramid level
    for img, rw in zip(imgs, raw_weights):
        norm_w = (rw / wsum).astype(np.float32)
        lp = _laplacian_pyr(img.astype(np.float32), levels)
        wg = _gaussian_pyr(norm_w, levels)
        if lap_acc is None:
            lap_acc = [np.zeros_like(l) for l in lp]
        for lvl in range(len(lp)):
            lap_acc[lvl] += lp[lvl] * wg[lvl][..., None]

    # collapse the blended pyramid
    out = lap_acc[-1]
    for lvl in range(len(lap_acc) - 2, -1, -1):
        size = (lap_acc[lvl].shape[1], lap_acc[lvl].shape[0])
        out = cv2.pyrUp(out, dstsize=size) + lap_acc[lvl]
    return np.clip(out, 0, 255).astype(np.uint8)


def blend(images: Sequence[np.ndarray], masks: Sequence[np.ndarray],
          method: str = "multiband", num_bands: int = 5) -> np.ndarray:
    """Dispatch to the requested blender, falling back to feather on any error."""
    if method == "feather":
        return feather_blend(images, masks)
    try:
        return multiband_blend(images, masks, num_bands=num_bands)
    except Exception as exc:  # pragma: no cover - defensive fallback
        LOG.warning("multi-band blend failed (%s); falling back to feather", exc)
        return feather_blend(images, masks)
