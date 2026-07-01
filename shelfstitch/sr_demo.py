"""Controlled multi-image super-resolution demonstration.

The full-mosaic PSNR mixes registration drift with super-resolution, which makes the
SR contribution hard to read. This module isolates it: it renders one high-resolution
shelf region (ground truth), simulates several sub-pixel-shifted, down-sampled,
noisy captures of it, and compares

    single-frame bicubic up-scaling   vs   multi-frame shift-and-add SR

against the ground truth. It writes a side-by-side crop image and returns the scores,
which is the honest way to show what multi-frame fusion buys.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .demo_generator import render_shelf
from .io_utils import LOG, imwrite
from .superres import restore_high_frequency


@dataclass
class SRResult:
    bicubic_psnr: float
    bicubic_ssim: float
    sr_psnr: float
    sr_ssim: float
    frames: int
    scale: int


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean())
    return 99.0 if mse < 1e-6 else float(10 * np.log10(255.0 ** 2 / mse))


def multiframe_super_resolve(frames: List[np.ndarray], shifts: List[Tuple[float, float]],
                             scale: int, out_size: Tuple[int, int]) -> np.ndarray:
    """Shift-and-add multi-frame SR: up-sample every frame, register, average, restore."""
    w, h = out_size
    acc = np.zeros((h, w, 3), np.float32)
    cnt = np.zeros((h, w, 1), np.float32)
    for lr, (dx, dy) in zip(frames, shifts):
        up = cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)
        # shifts are expressed in output (ground-truth) pixels, so de-shift directly
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        up = cv2.warpAffine(up, M, (w, h), flags=cv2.INTER_CUBIC)
        acc += up
        cnt += 1
    fused = (acc / np.maximum(cnt, 1)).astype(np.uint8)
    return restore_high_frequency(fused, amount=0.35, radius=1.0, iterations=1)


def run_sr_demo(out_path: Optional[Path] = None, frames: int = 12, scale: int = 2,
                seed: int = 3, region: Tuple[int, int] = (1200, 600)) -> SRResult:
    """Run the controlled SR comparison; optionally write a side-by-side crop image."""
    rng = np.random.default_rng(seed)
    # sharp target: the SR demo simulates the camera degradation itself, per frame
    gt = render_shelf(region[0], region[1], rng, camera_look=False)
    h, w = gt.shape[:2]

    lr_frames: List[np.ndarray] = []
    shifts: List[Tuple[float, float]] = []
    for _ in range(frames):
        dx, dy = (float(v) for v in rng.uniform(-3, 3, 2))
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(gt, M, (w, h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REFLECT)
        # camera forward model: mild sensor blur, then *undersample* (INTER_LINEAR
        # leaves aliasing that a single frame cannot invert but many shifted ones can),
        # plus read noise.
        shifted = cv2.GaussianBlur(shifted, (0, 0), 0.5)
        lr = cv2.resize(shifted, (w // scale, h // scale), interpolation=cv2.INTER_LINEAR)
        lr = np.clip(lr.astype(np.float32) + rng.normal(0, 2, lr.shape), 0, 255).astype(np.uint8)
        lr_frames.append(lr)
        shifts.append((dx, dy))

    # single-frame bicubic baseline (de-shifted for a fair comparison)
    bicubic = cv2.resize(lr_frames[0], (w, h), interpolation=cv2.INTER_CUBIC)
    dx0, dy0 = shifts[0]
    bicubic = cv2.warpAffine(bicubic, np.float32([[1, 0, -dx0], [0, 1, -dy0]]), (w, h))

    sr = multiframe_super_resolve(lr_frames, shifts, scale, (w, h))

    result = SRResult(
        bicubic_psnr=round(_psnr(bicubic, gt), 2),
        bicubic_ssim=round(float(structural_similarity(bicubic, gt, channel_axis=2)), 4),
        sr_psnr=round(_psnr(sr, gt), 2),
        sr_ssim=round(float(structural_similarity(sr, gt, channel_axis=2)), 4),
        frames=frames, scale=scale)
    LOG.info("SR demo (%d frames, x%d): bicubic %.2f dB / %.3f  ->  multi-frame %.2f dB / %.3f",
             frames, scale, result.bicubic_psnr, result.bicubic_ssim,
             result.sr_psnr, result.sr_ssim)

    if out_path is not None:
        _write_comparison(out_path, gt, bicubic, sr, result)
    return result


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _write_comparison(out_path: Path, gt: np.ndarray, bicubic: np.ndarray,
                      sr: np.ndarray, r: SRResult) -> None:
    """Stack a zoomed crop of bicubic / multi-frame SR / ground truth for the proposal."""
    h, w = gt.shape[:2]
    cw, ch = w // 3, h // 3           # zoom into a corner to make detail visible
    crop = lambda im: im[ch:2 * ch, cw:2 * cw]
    panels = [
        _label(crop(bicubic), f"bicubic x{r.scale}  {r.bicubic_psnr}dB / {r.bicubic_ssim}"),
        _label(crop(sr), f"multi-frame SR ({r.frames} fr)  {r.sr_psnr}dB / {r.sr_ssim}"),
        _label(crop(gt), "ground truth"),
    ]
    imwrite(out_path, np.vstack(panels))
    LOG.info("Wrote SR comparison %s", out_path)
