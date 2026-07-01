"""Match graph: decide which captures overlap and how they connect.

Every capture is a node; a verified :class:`~shelfstitch.matching.PairMatch` is an
edge weighted by its inlier count. From this graph we:

* find the largest connected component (the set of captures that actually belong to
  the mosaic — outliers/blurry frames drop out), and
* build a maximum-weight spanning tree, giving a robust, low-drift set of pairwise
  transforms to chain into a global alignment.

All-pairs matching is O(n^2); for 20-40 captures that is a few hundred pairs, which is
fine for a POC. The production roadmap (docs/approach.md) notes how to prune this with
a coarse global descriptor or the optional overview anchor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from tqdm import tqdm

from .features import FeatureExtractor, Features
from .io_utils import LOG
from .matching import PairMatch, match_pair


@dataclass
class MatchGraph:
    n: int
    edges: Dict[Tuple[int, int], PairMatch] = field(default_factory=dict)
    adj: Dict[int, List[int]] = field(default_factory=dict)

    def add(self, pm: PairMatch) -> None:
        self.edges[(pm.i, pm.j)] = pm
        self.adj.setdefault(pm.i, []).append(pm.j)
        self.adj.setdefault(pm.j, []).append(pm.i)

    def weight(self, a: int, b: int) -> int:
        pm = self.edges.get((a, b)) or self.edges.get((b, a))
        return pm.num_inliers if pm else 0

    def transform(self, a: int, b: int) -> Optional[np.ndarray]:
        """Homography mapping points in ``a`` to ``b`` (inverting stored direction)."""
        pm = self.edges.get((a, b))
        if pm is not None:
            return pm.H
        pm = self.edges.get((b, a))
        if pm is not None:
            return np.linalg.inv(pm.H)
        return None


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def build_match_graph(features: Sequence[Features], min_inliers: int = 15,
                      ratio: float = 0.75, show_progress: bool = True) -> MatchGraph:
    """Match all image pairs and return the verified match graph."""
    n = len(features)
    graph = MatchGraph(n=n)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    it = tqdm(pairs, desc="matching pairs", disable=not show_progress)
    for i, j in it:
        pm = match_pair(features[i], features[j], i, j,
                        ratio=ratio, min_inliers=min_inliers)
        if pm is not None:
            graph.add(pm)
    LOG.info("Match graph: %d nodes, %d verified edges", n, len(graph.edges))
    return graph


def largest_component(graph: MatchGraph) -> List[int]:
    """Return node indices of the largest connected component."""
    uf = _UnionFind(graph.n)
    for (i, j) in graph.edges:
        uf.union(i, j)
    comps: Dict[int, List[int]] = {}
    for node in range(graph.n):
        comps.setdefault(uf.find(node), []).append(node)
    if not comps:
        return []
    best = max(comps.values(), key=len)
    if len(best) < graph.n:
        dropped = graph.n - len(best)
        LOG.warning("%d capture(s) could not be connected and were dropped", dropped)
    return sorted(best)


def max_spanning_tree(graph: MatchGraph, nodes: Sequence[int],
                      allowed_roots: Optional[Sequence[int]] = None
                      ) -> Tuple[List[Tuple[int, int]], int]:
    """Maximum-weight spanning tree over ``nodes`` (Prim's algorithm).

    Returns the list of tree edges and the chosen reference (root) node — the node
    with the highest total inlier weight, i.e. the most central, best-connected
    capture, which minimises accumulated homography drift. ``allowed_roots`` limits
    which nodes may be the reference (e.g. exclude a low-resolution overview anchor).
    """
    nodeset = list(nodes)
    if not nodeset:
        return [], -1
    strength = {v: sum(graph.weight(v, u) for u in graph.adj.get(v, [])) for v in nodeset}
    root_pool = [v for v in nodeset if allowed_roots is None or v in set(allowed_roots)]
    root = max(root_pool or nodeset, key=lambda v: strength[v])

    in_tree = {root}
    tree_edges: List[Tuple[int, int]] = []
    remaining = set(nodeset) - in_tree
    while remaining:
        best_edge = None
        best_w = -1
        for a in in_tree:
            for b in graph.adj.get(a, []):
                if b in remaining and graph.weight(a, b) > best_w:
                    best_w = graph.weight(a, b)
                    best_edge = (a, b)
        if best_edge is None:  # disconnected (shouldn't happen within a component)
            break
        a, b = best_edge
        tree_edges.append((a, b))
        in_tree.add(b)
        remaining.discard(b)
    return tree_edges, root
