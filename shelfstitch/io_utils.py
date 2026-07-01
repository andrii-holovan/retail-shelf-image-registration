"""I/O helpers: image loading/saving, logging, and per-bay folder discovery.

A "bay" is a single retail shelf section. On disk it is represented as one folder
of overlapping images, optionally containing an ``overview.*`` image that shows the
whole bay at once and is used as a global anchor during registration.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_OVERVIEW_STEMS = {"overview", "_overview", "bay_overview"}
# demo-only evaluation reference — never fed to the stitcher
_GROUND_TRUTH_STEMS = {"ground_truth", "groundtruth", "gt"}


def get_logger(name: str = "shelfstitch", level: int = logging.INFO) -> logging.Logger:
    """Return a module logger with a single stream handler (idempotent)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


LOG = get_logger()


@dataclass
class BayImages:
    """A loaded bay: its close-up captures plus an optional overview anchor."""

    name: str
    images: List[np.ndarray] = field(default_factory=list)
    names: List[str] = field(default_factory=list)
    overview: Optional[np.ndarray] = None

    def __len__(self) -> int:  # number of close-up captures
        return len(self.images)


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in _IMG_EXTS


def imread(path: os.PathLike | str) -> np.ndarray:
    """Read an image as BGR uint8, raising a clear error on failure.

    Uses ``np.fromfile`` + ``cv2.imdecode`` so non-ASCII paths work cross-platform.
    """
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def imwrite(path: os.PathLike | str, img: np.ndarray) -> None:
    """Write an image, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError(f"Could not encode image for: {path}")
    buf.tofile(str(path))


def load_bay(folder: os.PathLike | str, name: Optional[str] = None) -> BayImages:
    """Load a single bay folder into a :class:`BayImages`.

    Any file whose stem is one of ``overview``/``bay_overview`` (or ends in
    ``_overview``) is treated as the overview anchor rather than a capture.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"Bay folder not found: {folder}")

    files = sorted(p for p in folder.iterdir() if p.is_file() and is_image_file(p))
    bay = BayImages(name=name or folder.name)
    for p in files:
        stem = p.stem.lower()
        if stem in _GROUND_TRUTH_STEMS:
            continue  # evaluation reference, not an input capture
        is_overview = stem in _OVERVIEW_STEMS or stem.endswith("_overview")
        img = imread(p)
        if is_overview and bay.overview is None:
            bay.overview = img
        else:
            bay.images.append(img)
            bay.names.append(p.name)

    if len(bay) == 0:
        raise ValueError(f"No capture images found in bay folder: {folder}")
    return bay


def discover_bays(root: os.PathLike | str) -> List[Path]:
    """Return sub-folders of ``root`` that look like bays (contain images).

    If ``root`` itself directly contains images (and no image sub-folders), it is
    treated as a single bay.
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"Input folder not found: {root}")

    subdirs = sorted(d for d in root.iterdir() if d.is_dir())
    bays = [d for d in subdirs if any(is_image_file(p) for p in d.iterdir() if p.is_file())]
    if bays:
        return bays

    # No bay sub-folders — treat root as a single bay if it holds images directly.
    if any(is_image_file(p) for p in root.iterdir() if p.is_file()):
        return [root]
    raise ValueError(f"No bays (image folders) found under: {root}")
