"""Global alignment: chain pairwise homographies into one coordinate frame.

Given the maximum-weight spanning tree from :mod:`shelfstitch.graph`, we anchor the
root capture at identity and walk the tree, composing each child's transform with its
parent's so every capture is expressed in the single reference frame. Chaining along
the *max-weight* tree keeps drift low without a full bundle adjustment (which is the
documented production upgrade).
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .graph import MatchGraph


def compose_global(graph: MatchGraph, tree_edges: Sequence[Tuple[int, int]],
                   root: int) -> Dict[int, np.ndarray]:
    """Return ``{node: H}`` where ``H`` maps that image's pixels to the reference frame."""
    children: Dict[int, List[int]] = {}
    for a, b in tree_edges:
        children.setdefault(a, []).append(b)
        children.setdefault(b, []).append(a)

    H_global: Dict[int, np.ndarray] = {root: np.eye(3, dtype=np.float64)}
    visited = {root}
    queue = deque([root])
    while queue:
        parent = queue.popleft()
        for child in children.get(parent, []):
            if child in visited:
                continue
            H_child_to_parent = graph.transform(child, parent)
            if H_child_to_parent is None:
                continue
            H_global[child] = H_global[parent] @ H_child_to_parent
            visited.add(child)
            queue.append(child)
    return H_global


def scale_homographies(H_global: Dict[int, np.ndarray], scale: float
                       ) -> Dict[int, np.ndarray]:
    """Pre-multiply every homography by an isotropic scale (for super-resolution)."""
    if scale == 1.0:
        return H_global
    S = np.diag([scale, scale, 1.0]).astype(np.float64)
    return {k: S @ H for k, H in H_global.items()}
