"""
Geometric conflict detection at signalized intersections.

Per the PDF: two simultaneous movements (src1 -> node -> dst1) and
(src2 -> node -> dst2) conflict iff the chord from src1 to dst1 and the
chord from src2 to dst2 properly cross. Movements that share an approach
(same source) or share an exit (same destination) never conflict.

We precompute, for every signalized node, a conflict matrix indexed by
(src, dst) pairs that are actually feasible at that node.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from .io_utils import Coords, Dataset


def _orient(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_properly_cross(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    p4: Tuple[float, float],
) -> bool:
    """Strict (proper) segment intersection: no shared endpoints, no collinear."""
    d1 = _orient(p3[0], p3[1], p4[0], p4[1], p1[0], p1[1])
    d2 = _orient(p3[0], p3[1], p4[0], p4[1], p2[0], p2[1])
    d3 = _orient(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1])
    d4 = _orient(p1[0], p1[1], p2[0], p2[1], p4[0], p4[1])
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True
    return False


def movements_conflict(
    src1: int, dst1: int, src2: int, dst2: int, coords: Coords
) -> bool:
    if src1 == src2 or dst1 == dst2:
        return False
    p1 = coords.xy[src1]
    p2 = coords.xy[dst1]
    p3 = coords.xy[src2]
    p4 = coords.xy[dst2]
    return _segments_properly_cross(p1, p2, p3, p4)


class ConflictTables:
    """
    For each signalized node, holds:
      movements: list of (src, dst) pairs feasible there (one per (incoming, outgoing) combo)
      conflict[(src,dst)] -> set of (src',dst') that conflict with it
    """

    def __init__(self, ds: Dataset) -> None:
        self.ds = ds
        self.movements: Dict[int, List[Tuple[int, int]]] = {}
        self.conflict: Dict[int, Dict[Tuple[int, int], set]] = {}
        for node in ds.lights.nodes:
            in_eids = ds.graph.in_edges.get(node, [])
            out_eids = ds.graph.out_edges.get(node, [])
            sources = sorted({ds.graph.edges[e].u for e in in_eids})
            dests = sorted({ds.graph.edges[e].v for e in out_eids})
            movs: List[Tuple[int, int]] = []
            for s in sources:
                for d in dests:
                    if s == d:
                        continue  # skip U-turn back to immediate predecessor
                    movs.append((s, d))
            self.movements[node] = movs
            cmap: Dict[Tuple[int, int], set] = {m: set() for m in movs}
            for i in range(len(movs)):
                for j in range(i + 1, len(movs)):
                    a = movs[i]
                    b = movs[j]
                    if movements_conflict(a[0], a[1], b[0], b[1], ds.coords):
                        cmap[a].add(b)
                        cmap[b].add(a)
            self.conflict[node] = cmap
