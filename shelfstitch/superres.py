"""Multi-image super-resolution over the overlapping captures.

Each capture samples the shelf below the true resolution and from a slightly
different sub-pixel position (see :mod:`shelfstitch.demo_generator`). When the
per-image homographies are pre-scaled by the SR factor (see
:func:`shelfstitch.registration.scale_homographies`), warping every capture onto the
enlarged canvas and fusing them is a classic *shift-and-add* multi-frame
super-resolution: overlapping frames average out noise and their sub-pixel diversity
recovers detail no single up-sampled frame contains.

Interpolation during warping still softens edges, so we finish with a high-frequency
restoration step (an unsharp / back-projection-style pass). True iterative
back-projection and deep single-image SR (Real-ESRGAN) are noted as production
upgrades in ``docs/approach.md``.
"""
from __future__ import annotations

import cv2
import numpy as np


def restore_high_frequency(img: np.ndarray, amount: float = 0.6,
                           radius: float = 1.2, iterations: int = 2) -> np.ndarray:
    """Sharpen a fused SR composite to counteract interpolation blur.

    Implemented as an iterated unsharp mask, which is a single-image approximation of
    iterative back-projection's high-frequency recovery: each pass adds back a scaled
    copy of the residual between the image and its blurred self.
    """
    out = img.astype(np.float32)
    for _ in range(max(1, iterations)):
        blurred = cv2.GaussianBlur(out, (0, 0), radius)
        out = out + amount * (out - blurred)
        out = np.clip(out, 0, 255)
    return out.astype(np.uint8)


def bicubic_baseline(low_res: np.ndarray, scale: float) -> np.ndarray:
    """Naive single-image up-scale — the baseline that multi-frame SR must beat."""
    h, w = low_res.shape[:2]
    return cv2.resize(low_res, (int(round(w * scale)), int(round(h * scale))),
                      interpolation=cv2.INTER_CUBIC)
