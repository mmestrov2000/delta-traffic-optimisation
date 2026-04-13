"""
I/O utilities for Delta 2026 Task D.

Strict parsers for the five data files plus a writer for the solution
file in the exact format described in problem_statement.pdf.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class Edge:
    eid: int
    u: int
    v: int
    length: int
    lanes: int
    speed: int

    @property
    def fft(self) -> int:
        return max(1, math.ceil(self.length * 3.6 / self.speed))


def _capacity(length: int, lanes: int) -> int:
    return max(1, math.floor(length / 5.5)) * lanes


@dataclass
class Graph:
    n_nodes: int
    edges: List[Edge]
    # Adjacency: out_edges[node] -> list of edge ids
    out_edges: Dict[int, List[int]] = field(default_factory=dict)
    in_edges: Dict[int, List[int]] = field(default_factory=dict)
    # (u,v) -> edge id
    edge_index: Dict[Tuple[int, int], int] = field(default_factory=dict)

    def edge(self, u: int, v: int) -> Edge:
        return self.edges[self.edge_index[(u, v)]]

    def fft(self, eid: int) -> int:
        e = self.edges[eid]
        return max(1, math.ceil(e.length * 3.6 / e.speed))

    def capacity(self, eid: int) -> int:
        e = self.edges[eid]
        return _capacity(e.length, e.lanes)


@dataclass
class Coords:
    xy: Dict[int, Tuple[float, float]]


@dataclass
class Lights:
    nodes: List[int]  # ascending order, signalized intersections


@dataclass
class Trip:
    departure: int
    origin: int
    dest: int


@dataclass
class Trips:
    trips: List[Trip]


@dataclass
class ClosedEdges:
    pairs: List[Tuple[int, int]]
    window: Tuple[int, int] = (1800, 10000)


@dataclass
class Phase:
    green: int
    sources: List[int]


@dataclass
class SignalConfig:
    node: int
    offset: int
    phases: List[Phase]

    @property
    def cycle(self) -> int:
        return sum(p.green for p in self.phases) + 3 * len(self.phases)


@dataclass
class Solution:
    signals: Dict[int, SignalConfig]  # keyed by node id


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------


def _read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f.readlines() if ln.strip() != ""]


def parse_graph(path: str) -> Graph:
    lines = _read_lines(path)
    n, m = map(int, lines[0].split())
    edges: List[Edge] = []
    out_edges: Dict[int, List[int]] = {}
    in_edges: Dict[int, List[int]] = {}
    edge_index: Dict[Tuple[int, int], int] = {}
    for i in range(m):
        parts = lines[1 + i].split()
        u, v, length, lanes, speed = (int(x) for x in parts)
        e = Edge(eid=i, u=u, v=v, length=length, lanes=lanes, speed=speed)
        edges.append(e)
        out_edges.setdefault(u, []).append(i)
        in_edges.setdefault(v, []).append(i)
        edge_index[(u, v)] = i
    g = Graph(
        n_nodes=n,
        edges=edges,
        out_edges=out_edges,
        in_edges=in_edges,
        edge_index=edge_index,
    )
    return g


def parse_coords(path: str) -> Coords:
    lines = _read_lines(path)
    n = int(lines[0])
    xy: Dict[int, Tuple[float, float]] = {}
    for i in range(n):
        parts = lines[1 + i].split()
        nid = int(parts[0])
        x = float(parts[1])
        y = float(parts[2])
        xy[nid] = (x, y)
    return Coords(xy=xy)


def parse_lights(path: str) -> Lights:
    lines = _read_lines(path)
    k = int(lines[0])
    nodes = [int(lines[1 + i]) for i in range(k)]
    return Lights(nodes=sorted(nodes))


def parse_trips(path: str) -> Trips:
    lines = _read_lines(path)
    v = int(lines[0])
    trips: List[Trip] = []
    for i in range(v):
        d, o, dest = map(int, lines[1 + i].split())
        trips.append(Trip(departure=d, origin=o, dest=dest))
    return Trips(trips=trips)


def parse_closed(path: str) -> ClosedEdges:
    lines = _read_lines(path)
    c = int(lines[0])
    pairs = []
    for i in range(c):
        u, v = map(int, lines[1 + i].split())
        pairs.append((u, v))
    return ClosedEdges(pairs=pairs)


def parse_solution(path: str) -> Solution:
    lines = _read_lines(path)
    k = int(lines[0])
    idx = 1
    signals: Dict[int, SignalConfig] = {}
    for _ in range(k):
        header = lines[idx].split()
        idx += 1
        node = int(header[0])
        p = int(header[1])
        offset = int(header[2])
        phases: List[Phase] = []
        for _p in range(p):
            parts = lines[idx].split()
            idx += 1
            g = int(parts[0])
            c = int(parts[1])
            sources = [int(x) for x in parts[2 : 2 + c]]
            phases.append(Phase(green=g, sources=sources))
        signals[node] = SignalConfig(node=node, offset=offset, phases=phases)
    return Solution(signals=signals)


# ---------------------------------------------------------------------------
# Solution writer
# ---------------------------------------------------------------------------


def write_solution(path: str, solution: Solution) -> None:
    nodes = sorted(solution.signals.keys())
    out_lines: List[str] = [str(len(nodes))]
    for node in nodes:
        sig = solution.signals[node]
        out_lines.append(f"{sig.node} {len(sig.phases)} {sig.offset}")
        for ph in sig.phases:
            out_lines.append(
                f"{ph.green} {len(ph.sources)} " + " ".join(str(s) for s in ph.sources)
            )
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")


# ---------------------------------------------------------------------------
# Bundle loader
# ---------------------------------------------------------------------------


@dataclass
class Dataset:
    graph: Graph
    coords: Coords
    lights: Lights
    trips: Trips
    closed: ClosedEdges


def load_all(data_dir: str) -> Dataset:
    return Dataset(
        graph=parse_graph(os.path.join(data_dir, "graph.txt")),
        coords=parse_coords(os.path.join(data_dir, "graph_coords.txt")),
        lights=parse_lights(os.path.join(data_dir, "traffic_lights.txt")),
        trips=parse_trips(os.path.join(data_dir, "test_trips.txt")),
        closed=parse_closed(os.path.join(data_dir, "closed_edges.txt")),
    )
