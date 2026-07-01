"""Self-contained synthetic demo data.

Because a proposal POC should run with zero external assets, this module
procedurally renders a high-resolution "retail shelf" (the *ground truth*) and then
slices it into 20-40 overlapping, perspective-warped, photometrically-jittered,
down-sampled "smartphone captures".

Two properties make this a strong demo:

* **Rich, matchable texture** — product boxes, text labels, barcode-like stripes and
  price tags give SIFT/ORB/AKAZE plenty of keypoints, just like real shelf photos.
* **Known ground truth** — because captures are sampled *below* the ground-truth
  resolution (``capture_downscale``), multi-image super-resolution has genuine
  high-frequency detail to recover, and the result can be scored with PSNR/SSIM.

The same pipeline that runs on this synthetic data also runs on real image folders.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .io_utils import LOG, imwrite

# ---------------------------------------------------------------------------
# Procedural shelf rendering
# ---------------------------------------------------------------------------

_BRANDS = [
    "NOVA", "PRIMO", "FRESCO", "AURA", "ZEST", "PURE", "VITA", "OMEGA",
    "LUMEN", "TERRA", "KOKO", "MAX", "BOLD", "SOL", "RIO", "ARC",
]
_KINDS = ["CEREAL", "COFFEE", "TEA", "PASTA", "SOUP", "SNACK", "JUICE", "OATS"]
_TAGS = ["PREMIUM", "ORGANIC", "CLASSIC", "NET 500g", "FAMILY PACK", "NEW",
         "NO ADDED SUGAR", "GLUTEN FREE", "VALUE", "250ml"]


def _rand_color(rng: np.random.Generator, lo: int = 40, hi: int = 235) -> Tuple[int, int, int]:
    return tuple(int(v) for v in rng.integers(lo, hi, size=3))


def _shade(color: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    return tuple(int(np.clip(c * factor, 0, 255)) for c in color)


def _grad_fill(img: np.ndarray, x0: int, y0: int, x1: int, y1: int,
               c_top: Tuple[int, int, int], c_bot: Tuple[int, int, int]) -> None:
    """Fill a rectangle with a smooth vertical gradient (top -> bottom colour)."""
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return
    t = np.linspace(0.0, 1.0, y1 - y0)[:, None]
    col = ((1 - t) * np.float32(c_top) + t * np.float32(c_bot))  # (h, 3)
    img[y0:y1, x0:x1] = np.repeat(col[:, None, :], x1 - x0, axis=1).astype(np.uint8)


def _overlay(img: np.ndarray, x0: int, y0: int, x1: int, y1: int,
             color: Tuple[int, int, int], alpha: float) -> None:
    """Alpha-blend a solid colour over a region (for highlights and shadows)."""
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    roi[:] = cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, color), alpha, 0)


def _draw_barcode(img: np.ndarray, x0: int, y0: int, w: int, h: int,
                  rng: np.random.Generator) -> None:
    """Draw a realistic barcode: white sticker, quiet zone, thicker bars, digits."""
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (252, 252, 250), -1)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (180, 180, 180), 1, cv2.LINE_AA)
    qz = max(3, w // 12)                       # quiet zone
    bar_h = int(h * 0.72)
    x = x0 + qz
    while x < x0 + w - qz:
        bw = int(rng.integers(2, 6))           # band-limited: bars >= 2px
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y0 + 2), (min(x + bw, x0 + w - qz), y0 + bar_h),
                          (28, 28, 30), -1)
        x += bw
    digits = "".join(str(int(d)) for d in rng.integers(0, 10, size=max(6, w // 14)))
    cv2.putText(img, digits, (x0 + qz, y0 + h - 2), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.28, h / 60.0), (40, 40, 45), 1, cv2.LINE_AA)


def _draw_product(img: np.ndarray, x0: int, y0: int, w: int, h: int,
                  rng: np.random.Generator) -> None:
    """Render a photo-realistic product facing: shaded package, hero graphic,
    label, barcode, price tag, glossy highlight and a soft drop shadow."""
    # soft drop shadow onto the shelf behind/right of the package
    sh = max(2, w // 18)
    _overlay(img, x0 + sh, y0 + sh, x0 + w + sh, y0 + h + sh, (25, 25, 30), 0.28)

    base = _rand_color(rng, 45, 220)
    # package body: vertical gradient (lit top -> shaded bottom) for a 3D look
    _grad_fill(img, x0, y0, x0 + w, y0 + h, _shade(base, 1.18), _shade(base, 0.72))
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), _shade(base, 0.55), 1, cv2.LINE_AA)

    pad = max(3, w // 18)
    # hero graphic area (upper package) — a contrasting shape = product imagery
    gx0, gy0, gx1, gy1 = x0 + pad, y0 + pad, x0 + w - pad, y0 + int(h * 0.30)
    accent = _rand_color(rng, 60, 240)
    _grad_fill(img, gx0, gy0, gx1, gy1, _shade(accent, 1.1), _shade(accent, 0.8))
    cx, cy = (gx0 + gx1) // 2, (gy0 + gy1) // 2
    rad = max(4, min((gx1 - gx0), (gy1 - gy0)) // 3)
    shape = int(rng.integers(0, 3))
    hero = _shade(_rand_color(rng, 80, 250), 1.0)
    if shape == 0:
        cv2.circle(img, (cx, cy), rad, hero, -1, cv2.LINE_AA)
    elif shape == 1:
        cv2.rectangle(img, (cx - rad, cy - rad), (cx + rad, cy + rad), hero, -1)
    else:
        pts = np.array([[cx, cy - rad], [cx - rad, cy + rad], [cx + rad, cy + rad]])
        cv2.fillConvexPoly(img, pts, hero, cv2.LINE_AA)

    # label band with brand + kind + tagline
    ly0 = y0 + int(h * 0.36)
    ly1 = y0 + int(h * 0.62)
    _grad_fill(img, x0 + pad, ly0, x0 + w - pad, ly1, (250, 250, 248), (232, 232, 228))
    cv2.rectangle(img, (x0 + pad, ly0), (x0 + w - pad, ly1), (200, 200, 195), 1, cv2.LINE_AA)
    brand = _BRANDS[int(rng.integers(len(_BRANDS)))]
    kind = _KINDS[int(rng.integers(len(_KINDS)))]
    tag = _TAGS[int(rng.integers(len(_TAGS)))]
    fs = max(0.34, w / 240.0)
    ink = _shade(base, 0.35)
    cv2.putText(img, brand, (x0 + pad + 4, ly0 + int(24 * fs)),
                cv2.FONT_HERSHEY_DUPLEX, fs, ink, max(1, int(fs)), cv2.LINE_AA)
    cv2.putText(img, kind, (x0 + pad + 4, ly0 + int(46 * fs)),
                cv2.FONT_HERSHEY_SIMPLEX, fs * 0.62, (55, 55, 60), 1, cv2.LINE_AA)
    cv2.putText(img, tag, (x0 + pad + 4, ly1 - int(6 * fs)),
                cv2.FONT_HERSHEY_SIMPLEX, fs * 0.42, (90, 90, 95), 1, cv2.LINE_AA)

    # barcode + price tag near the bottom
    bc_h = max(10, h // 8)
    bc_w = max(12, int(w * 0.5))
    _draw_barcode(img, x0 + pad, y0 + h - bc_h - pad, bc_w, bc_h, rng)
    tag_color = _rand_color(rng, 150, 240)
    tx0 = x0 + w - pad - int(w * 0.32)
    _grad_fill(img, tx0, y0 + h - bc_h - pad, x0 + w - pad, y0 + h - pad,
               _shade(tag_color, 1.1), _shade(tag_color, 0.85))
    price = f"${rng.integers(1, 20)}.{rng.integers(0, 100):02d}"
    cv2.putText(img, price, (tx0 + 4, y0 + h - pad - int(bc_h * 0.28)),
                cv2.FONT_HERSHEY_DUPLEX, fs * 0.6, (20, 20, 30), 1, cv2.LINE_AA)

    # glossy specular highlight — a soft bright band down the left of the package
    _overlay(img, x0 + int(w * 0.05), y0 + 1, x0 + int(w * 0.22), y0 + h - 1,
             (255, 255, 255), 0.12)


def _apply_camera_look(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Global lighting, vignette, grain and a mild MTF blur for a photographic look."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    # soft top-down lighting gradient
    light = np.linspace(1.08, 0.92, h, dtype=np.float32)[:, None, None]
    out *= light
    # radial vignette
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    out *= (1.0 - 0.18 * np.clip(r, 0, 1))[..., None]
    # sensor grain
    out += rng.normal(0, 1.6, out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    # camera MTF: real lenses/sensors band-limit — removes sub-pixel-impossible edges
    return cv2.GaussianBlur(out, (0, 0), 0.7)


def render_shelf(width: int = 4000, height: int = 1500,
                 rng: Optional[np.random.Generator] = None,
                 camera_look: bool = True) -> np.ndarray:
    """Render a full-resolution, photo-realistic synthetic shelf (ground truth).

    ``camera_look`` applies global lighting, vignette, grain and a mild MTF blur. Set
    it to ``False`` for a perfectly sharp target (used by the super-resolution demo,
    which simulates the camera degradation itself, per frame).
    """
    rng = rng or np.random.default_rng()
    # neutral back-wall with a faint horizontal gradient
    img = np.empty((height, width, 3), np.uint8)
    _grad_fill(img, 0, 0, width, height, (206, 208, 210), (188, 190, 194))

    n_rows = int(rng.integers(3, 6))
    row_h = height // n_rows
    for r in range(n_rows):
        ry0 = r * row_h
        ry1 = ry0 + row_h
        # shelf backing panel with subtle gradient
        panel = _rand_color(rng, 150, 200)
        _grad_fill(img, 0, ry0, width, ry1, _shade(panel, 1.05), _shade(panel, 0.9))
        # products along the row
        x = int(rng.integers(5, 40))
        prod_top = ry0 + int(row_h * 0.06)
        prod_h = int(row_h * 0.80)
        while x < width - 30:
            pw = int(rng.integers(int(row_h * 0.45), int(row_h * 0.95)))
            pw = min(pw, width - 5 - x)
            if pw < 20:
                break
            _draw_product(img, x, prod_top, pw, prod_h, rng)
            x += pw + int(rng.integers(2, 12))
        # 3D shelf rail: highlight edge, metal core, shadow line
        rail = max(5, row_h // 18)
        cv2.rectangle(img, (0, ry1 - rail), (width, ry1), (150, 152, 158), -1)
        cv2.line(img, (0, ry1 - rail), (width, ry1 - rail), (205, 207, 210), 1, cv2.LINE_AA)
        cv2.line(img, (0, ry1 - 1), (width, ry1 - 1), (70, 70, 78), 1, cv2.LINE_AA)

    return _apply_camera_look(img, rng) if camera_look else img


# ---------------------------------------------------------------------------
# Capture simulation
# ---------------------------------------------------------------------------


@dataclass
class CaptureSpec:
    n_tiles: int = 30
    overlap: float = 0.5          # fraction of overlap between neighbours
    capture_downscale: float = 1.0  # >1 samples captures below ground-truth resolution
    perspective: float = 0.06     # max corner jitter as fraction of tile size
    brightness_jitter: float = 0.15
    blur_prob: float = 0.5
    noise_sigma: float = 3.0


def _grid_dims(n_tiles: int, width: int, height: int) -> Tuple[int, int]:
    """Choose (rows, cols) whose product is close to ``n_tiles`` given aspect."""
    aspect = width / height
    rows = max(1, int(round((n_tiles / aspect) ** 0.5)))
    cols = max(1, int(np.ceil(n_tiles / rows)))
    return rows, cols


def simulate_captures(source: np.ndarray, spec: CaptureSpec,
                      rng: Optional[np.random.Generator] = None,
                      ) -> List[np.ndarray]:
    """Slice ``source`` into overlapping, warped, down-sampled captures."""
    rng = rng or np.random.default_rng()
    H, W = source.shape[:2]
    rows, cols = _grid_dims(spec.n_tiles, W, H)

    ov = spec.overlap
    tw = W / (1 + (cols - 1) * (1 - ov))
    th = H / (1 + (rows - 1) * (1 - ov))
    step_x = tw * (1 - ov)
    step_y = th * (1 - ov)

    ds = spec.capture_downscale
    out_w = max(32, int(round(tw / ds)))
    out_h = max(32, int(round(th / ds)))

    captures: List[np.ndarray] = []
    for r in range(rows):
        for c in range(cols):
            # window position with small random jitter for sub-pixel diversity
            jx = float(rng.uniform(-0.15, 0.15) * step_x)
            jy = float(rng.uniform(-0.15, 0.15) * step_y)
            x0 = float(np.clip(c * step_x + jx, 0, max(0, W - tw)))
            y0 = float(np.clip(r * step_y + jy, 0, max(0, H - th)))

            src_corners = np.float32([
                [x0, y0], [x0 + tw, y0], [x0 + tw, y0 + th], [x0, y0 + th],
            ])
            # destination = capture plane with slight perspective jitter
            m = spec.perspective
            dst_corners = np.float32([
                [0, 0], [out_w, 0], [out_w, out_h], [0, out_h],
            ])
            dst_corners += rng.uniform(-m, m, size=(4, 2)).astype(np.float32) * \
                np.float32([out_w, out_h])
            Hmat = cv2.getPerspectiveTransform(src_corners, dst_corners)
            cap = cv2.warpPerspective(source, Hmat, (out_w, out_h),
                                      flags=cv2.INTER_AREA,
                                      borderMode=cv2.BORDER_REFLECT)

            cap = _apply_photometrics(cap, spec, rng)
            captures.append(cap)
    return captures


def _apply_photometrics(img: np.ndarray, spec: CaptureSpec,
                        rng: np.random.Generator) -> np.ndarray:
    """Apply per-capture brightness/white-balance shift, blur and sensor noise."""
    out = img.astype(np.float32)
    # global brightness + per-channel white-balance jitter
    gain = 1.0 + float(rng.uniform(-spec.brightness_jitter, spec.brightness_jitter))
    wb = 1.0 + rng.uniform(-0.05, 0.05, size=3).astype(np.float32)
    out *= gain * wb[None, None, :]
    if rng.random() < spec.blur_prob:
        k = int(rng.choice([3, 3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    if spec.noise_sigma > 0:
        out += rng.normal(0, spec.noise_sigma, size=out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def generate_demo_bay(out_dir: Path, spec: Optional[CaptureSpec] = None,
                      source: Optional[np.ndarray] = None,
                      gt_size: Tuple[int, int] = (4000, 1500),
                      make_overview: bool = True,
                      seed: Optional[int] = None) -> Path:
    """Generate one synthetic bay folder with captures + ``ground_truth.png``.

    Returns the bay directory. ``gt_size`` is ``(width, height)``.
    """
    spec = spec or CaptureSpec()
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if source is None:
        source = render_shelf(gt_size[0], gt_size[1], rng)

    captures = simulate_captures(source, spec, rng)
    for i, cap in enumerate(captures):
        imwrite(out_dir / f"capture_{i:03d}.jpg", cap)

    # ground truth is kept for quantitative evaluation (not fed to the stitcher)
    imwrite(out_dir / "ground_truth.png", source)

    if make_overview:
        oh = 900
        ow = int(round(source.shape[1] * oh / source.shape[0]))
        overview = cv2.resize(source, (ow, oh), interpolation=cv2.INTER_AREA)
        overview = _apply_photometrics(overview, spec, rng)
        imwrite(out_dir / "overview.jpg", overview)

    LOG.info("Generated bay '%s': %d captures (grid ~%s), gt=%dx%d",
             out_dir.name, len(captures), _grid_dims(spec.n_tiles, *gt_size),
             source.shape[1], source.shape[0])
    return out_dir


def generate_demo_set(root: Path, n_bays: int = 2, spec: Optional[CaptureSpec] = None,
                      seed: Optional[int] = 0) -> List[Path]:
    """Generate ``n_bays`` synthetic bays under ``root`` (bay01, bay02, ...)."""
    root = Path(root)
    bays = []
    for b in range(n_bays):
        bay_seed = None if seed is None else seed + b
        # vary shelf dimensions a little between bays
        rng = np.random.default_rng(bay_seed)
        w = int(rng.integers(3400, 4600))
        h = int(rng.integers(1300, 1700))
        bays.append(generate_demo_bay(root / f"bay{b + 1:02d}", spec=spec,
                                      gt_size=(w, h), seed=bay_seed))
    return bays
