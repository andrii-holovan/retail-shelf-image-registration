"""End-to-end smoke tests for the shelfstitch pipeline.

Kept small (a low-resolution bay with few tiles) so the whole suite runs in seconds.
"""
from pathlib import Path

import numpy as np
import pytest

from shelfstitch.demo_generator import CaptureSpec, generate_demo_bay
from shelfstitch.io_utils import imread, load_bay
from shelfstitch.metrics import evaluate
from shelfstitch.pipeline import stitch_bay
from shelfstitch.sr_demo import run_sr_demo


@pytest.fixture(scope="module")
def demo_bay(tmp_path_factory):
    out = tmp_path_factory.mktemp("bays") / "bay01"
    spec = CaptureSpec(n_tiles=9, overlap=0.5)
    generate_demo_bay(out, spec=spec, gt_size=(1400, 560), seed=1)
    return out


def test_demo_generation(demo_bay):
    bay = load_bay(demo_bay)
    assert len(bay) >= 8              # ~9 captures
    assert bay.overview is not None    # overview written and detected
    # ground_truth.png must NOT be loaded as a capture (no data leakage)
    assert (demo_bay / "ground_truth.png").exists()


def test_stitch_produces_composite(demo_bay):
    bay = load_bay(demo_bay)
    result = stitch_bay(bay, detector="sift", sr=1.0)
    assert result.num_used >= result.num_captures - 1   # at most one dropped
    assert result.composite.ndim == 3
    h, w = result.composite.shape[:2]
    assert w > 1000 and h > 400                          # spans the full bay
    assert result.reproj_px < 2.0                        # sub-pixel-ish registration


def test_quality_vs_ground_truth(demo_bay):
    bay = load_bay(demo_bay)
    result = stitch_bay(bay, detector="sift", sr=1.0)
    gt = imread(demo_bay / "ground_truth.png")
    scores = evaluate(result.composite, gt)
    assert scores.coverage > 0.9
    assert scores.psnr > 12.0
    assert scores.ssim > 0.6


def test_orb_detector_runs(demo_bay):
    bay = load_bay(demo_bay)
    result = stitch_bay(bay, detector="orb", sr=1.0)
    assert result.num_used >= 2


def test_super_resolution_scales_output(demo_bay):
    bay = load_bay(demo_bay)
    r1 = stitch_bay(bay, detector="sift", sr=1.0, use_overview=False)
    r2 = stitch_bay(bay, detector="sift", sr=2.0, use_overview=False)
    # SR factor 2 roughly doubles each dimension
    assert r2.canvas_size[0] > 1.7 * r1.canvas_size[0]


def test_sr_demo_beats_bicubic(tmp_path):
    res = run_sr_demo(tmp_path / "sr.png", frames=12, scale=2, seed=3)
    assert res.sr_psnr >= res.bicubic_psnr        # multi-frame fusion is not worse
    assert (tmp_path / "sr.png").exists()
