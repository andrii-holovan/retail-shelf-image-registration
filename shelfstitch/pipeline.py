"""End-to-end stitching pipeline for a single bay.

Ties the stages together:

    features -> pairwise matching -> placement graph -> global alignment
    -> (SR scaling) -> warp to canvas -> blend -> (SR restoration) -> composite

``stitch_bay`` returns the composite plus a :class:`StitchResult` with the
information needed for diagnostics and evaluation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .blending import blend
from .features import FeatureExtractor
from .graph import (build_match_graph, largest_component, max_spanning_tree)
from .io_utils import LOG, BayImages, imwrite
from .registration import compose_global, scale_homographies
from .superres import restore_high_frequency
from .warping import WarpResult, rectify_to_reference, warp_all


@dataclass
class StitchResult:
    composite: np.ndarray
    num_captures: int
    num_used: int
    canvas_size: tuple
    detector: str
    sr: float
    elapsed_s: float
    reproj_px: float = 0.0
    placements: Dict[int, np.ndarray] = field(default_factory=dict)
    warp: Optional[WarpResult] = None


def stitch_bay(bay: BayImages, detector: str = "sift", sr: float = 1.0,
               blend_method: str = "auto", num_bands: int = 5,
               max_features: int = 4000, min_inliers: int = 15,
               use_overview: bool = True) -> StitchResult:
    """Stitch one loaded bay into a single high-resolution composite."""
    t0 = time.time()
    captures = list(bay.images)
    n_cap = len(captures)
    all_images = list(captures)
    has_overview = use_overview and bay.overview is not None
    LOG.info("Stitching bay '%s': %d captures%s, detector=%s, sr=%.1f",
             bay.name, n_cap, " (+overview rectify)" if has_overview else "",
             detector, sr)

    # 1. features (captures only; the overview is used later for rectification)
    extractor = FeatureExtractor(detector=detector, max_features=max_features)
    features = extractor.detect_many(all_images)

    # 2-3. match graph + largest connected component
    graph = build_match_graph(features, min_inliers=min_inliers)
    component = largest_component(graph)
    if len(component) < 2:
        raise RuntimeError(
            f"Bay '{bay.name}': could not register images (too few overlaps). "
            "Check capture overlap / try --detector sift.")

    # 4-5. spanning tree + global alignment. The reference is the best-connected
    # capture, so the mosaic is built at native capture resolution.
    tree_edges, root = max_spanning_tree(graph, component)
    H_global = compose_global(graph, tree_edges, root)
    reproj_px = _mean_reprojection_error(graph, tree_edges)

    # only warp capture nodes that were successfully placed
    warp_nodes = [c for c in component if c < n_cap and c in H_global]

    # 6. super-resolution scaling of the coordinate frame
    H_scaled = scale_homographies(H_global, sr)

    # 7. warp everything into the shared canvas
    warp = warp_all(all_images, H_scaled, warp_nodes)

    # 8. blend (multi-band for crisp single-scale; feather averages overlaps for SR)
    method = blend_method
    if method == "auto":
        method = "feather" if sr > 1.0 else "multiband"
    composite = blend(warp.warped, warp.masks, method=method, num_bands=num_bands)

    # 9. restore high frequency lost to interpolation when super-resolving
    if sr > 1.0:
        composite = restore_high_frequency(composite)

    # 10. optional fronto-parallel rectification against the overview (planogram-ready)
    if has_overview:
        composite = rectify_to_reference(composite, bay.overview)

    # after rectification the canvas size may change; report the actual output size
    out_size = (composite.shape[1], composite.shape[0])
    elapsed = time.time() - t0
    LOG.info("Bay '%s' done: used %d/%d captures, out=%dx%d, reproj=%.2fpx, %.1fs",
             bay.name, len(warp_nodes), n_cap, out_size[0], out_size[1],
             reproj_px, elapsed)
    return StitchResult(
        composite=composite, num_captures=n_cap, num_used=len(warp_nodes),
        canvas_size=out_size, detector=detector, sr=sr, elapsed_s=elapsed,
        reproj_px=reproj_px, placements=warp.placements, warp=warp)


def _mean_reprojection_error(graph, tree_edges) -> float:
    """RMS reprojection error (px) of RANSAC inliers over the spanning-tree edges."""
    errs = []
    for a, b in tree_edges:
        pm = graph.edges.get((a, b)) or graph.edges.get((b, a))
        if pm is None:
            continue
        src = pm.src_pts.reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(src, pm.H).reshape(-1, 2)
        errs.append(np.sqrt(((proj - pm.dst_pts) ** 2).sum(axis=1)))
    if not errs:
        return 0.0
    return float(np.sqrt((np.concatenate(errs) ** 2).mean()))


def save_diagnostics(result: StitchResult, out_dir: Path) -> None:
    """Write placement-map and coverage-heatmap diagnostics for the proposal."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if result.warp is None:
        return
    cw, ch = result.warp.canvas_size  # placements are in the pre-rectification frame

    # placement map: outline of where each capture was located on the canvas
    placement = np.full((ch, cw, 3), 30, np.uint8)
    rng = np.random.default_rng(0)
    for node, corners in result.placements.items():
        color = tuple(int(v) for v in rng.integers(60, 255, size=3))
        cv2.polylines(placement, [corners.astype(np.int32)], True, color, 2, cv2.LINE_AA)
        c = corners.mean(axis=0).astype(int)
        cv2.putText(placement, str(node), tuple(c), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, color, 2, cv2.LINE_AA)
    imwrite(out_dir / "placement_map.png", placement)

    # coverage heatmap: how many captures overlap each pixel
    if result.warp is not None:
        cov = np.zeros((ch, cw), np.float32)
        for m in result.warp.masks:
            cov += (m > 0).astype(np.float32)
        cov_norm = cv2.normalize(cov, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heat = cv2.applyColorMap(cov_norm, cv2.COLORMAP_JET)
        imwrite(out_dir / "coverage_heatmap.png", heat)
