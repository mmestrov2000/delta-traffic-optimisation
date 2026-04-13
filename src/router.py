"""
Dijkstra routing on the graph using free-flow travel times.

All vehicles — regardless of departure time — route on the FULL graph.
If their chosen path passes through a closed edge they will be frozen on it
until the closure lifts (handled in simulator._depart_vehicle and
simulator._apply_closure).  Mid-trip rerouting at t=CLOSURE_START still
uses exclude_closed=True (called directly via _dijkstra), so vehicles
already moving in the open network find alternate paths around the closure.
"""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Set, Tuple

from .io_utils import Dataset


class Router:
    def __init__(self, ds: Dataset) -> None:
        self.ds = ds
        self.g = ds.graph
        self.closed_set: Set[Tuple[int, int]] = set(ds.closed.pairs)
        self._cache_full: Dict[Tuple[int, int], Optional[List[int]]] = {}

    def _dijkstra(
        self, origin: int, dest: int, exclude_closed: bool
    ) -> Optional[List[int]]:
        g = self.g
        if origin == dest:
            return []
        dist: Dict[int, int] = {origin: 0}
        prev_edge: Dict[int, int] = {}
        heap: List[Tuple[int, int]] = [(0, origin)]
        while heap:
            d, u = heapq.heappop(heap)
            if d != dist.get(u, -1):
                continue
            if u == dest:
                break
            for eid in g.out_edges.get(u, []):
                e = g.edges[eid]
                if exclude_closed and (e.u, e.v) in self.closed_set:
                    continue
                w = g.fft(eid)
                nd = d + w
                if nd < dist.get(e.v, 10**18):
                    dist[e.v] = nd
                    prev_edge[e.v] = eid
                    heapq.heappush(heap, (nd, e.v))
        if dest not in dist:
            return None
        route: List[int] = []
        cur = dest
        while cur != origin:
            eid = prev_edge[cur]
            route.append(eid)
            cur = g.edges[eid].u
        route.reverse()
        return route

    def route(
        self, origin: int, dest: int, departure_time: int  # noqa: ARG002
    ) -> Optional[List[int]]:
        """Return shortest-fft route on the FULL graph (closure-unaware).

        departure_time is accepted for API compatibility but no longer alters
        which graph is used — vehicles plan on the full network and wait on
        any closed edge they encounter.
        """
        key = (origin, dest)
        if key in self._cache_full:
            return self._cache_full[key]
        r = self._dijkstra(origin, dest, exclude_closed=False)
        self._cache_full[key] = r
        return r
