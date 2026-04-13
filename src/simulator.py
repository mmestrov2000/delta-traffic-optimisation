"""
Mesoscopic second-by-second simulator faithful to the judge's rules.

Routing (per problem statement):
  - Vehicles departing in [1800, 10000): route around closed edges
    (exclude_closed=True). If no such path exists, fall back to full-graph
    route (vehicle will queue at any closed edge it hits).
  - All other departures: full-graph routing (closed edges are open).
  - Routes are FIXED at departure and NEVER change mid-simulation.

Delay formula (per problem statement):
  * Arrived:     delay = max(0, (arrival_time - departure) - fft_total)
  * Non-arrived: delay = max(0, SIM_DURATION - departure)

Public API:
    sim = Simulator(dataset, solution)
    while not sim.done:
        sim.step()
    score = sim.score
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .conflict import ConflictTables
from .io_utils import Dataset, Solution
from .router import Router
from .stats import SimStats

SIM_DURATION = 14400  # seconds
CLOSURE_START = 1800
CLOSURE_END = 10000


# ---------------------------------------------------------------------------
# Vehicle state
# ---------------------------------------------------------------------------

PENDING = 0  # not yet departed
ON_EDGE = 1  # traveling on an edge
QUEUED = 2   # waiting at an intersection (between edges)
ARRIVED = 3
FAILED = 4   # unroutable — no path exists at all


@dataclass
class Vehicle:
    vid: int
    departure: int
    origin: int
    dest: int
    route: List[int] = field(default_factory=list)  # full edge-id list
    fft_total: int = 0
    state: int = PENDING
    edge_idx: int = -1           # index in `route` of the edge currently on
    edge_enter_time: int = 0
    edge_exit_time: int = 0
    arrival_time: int = -1
    queued_at_node: int = -1
    queued_from_source: int = -1


# ---------------------------------------------------------------------------
# Phase schedule precomputation
# ---------------------------------------------------------------------------


@dataclass
class SignalSchedule:
    cycle: int
    phase_at: np.ndarray   # int16, len=cycle; value = phase index or -1 (yellow/red)
    offset: int
    phase_sources: List[List[int]]  # per phase, ordered source nodes


def build_signal_schedules(solution: Solution) -> Dict[int, SignalSchedule]:
    sched: Dict[int, SignalSchedule] = {}
    for node, sig in solution.signals.items():
        cycle = sig.cycle
        arr = np.full(cycle, -1, dtype=np.int16)
        t = 0
        for pi, ph in enumerate(sig.phases):
            for _ in range(ph.green):
                arr[t] = pi
                t += 1
            t += 3  # yellow gap
        sched[node] = SignalSchedule(
            cycle=cycle,
            phase_at=arr,
            offset=sig.offset,
            phase_sources=[list(p.sources) for p in sig.phases],
        )
    return sched


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


class Simulator:
    def __init__(self, ds: Dataset, solution: Solution) -> None:
        self.ds = ds
        self.g = ds.graph
        self.solution = solution
        self.M = len(self.g.edges)
        self.t = 0
        self.done = False

        # Edge static arrays
        self.length = np.array([e.length for e in self.g.edges], dtype=np.int32)
        self.lanes = np.array([e.lanes for e in self.g.edges], dtype=np.int32)
        self.speed = np.array([e.speed for e in self.g.edges], dtype=np.int32)
        self.fft = np.array(
            [self.g.fft(i) for i in range(self.M)], dtype=np.int32
        )
        self.capacity = np.array(
            [self.g.capacity(i) for i in range(self.M)], dtype=np.int32
        )
        # Edge dynamic
        self.occupancy = np.zeros(self.M, dtype=np.int32)

        # Closures
        self.closed_set = set(ds.closed.pairs)
        self.closed_eids = {
            self.g.edge_index[(u, v)]
            for (u, v) in ds.closed.pairs
            if (u, v) in self.g.edge_index
        }

        # Routing
        self.router = Router(ds)

        # Vehicles
        self.vehicles: List[Vehicle] = []
        for i, trip in enumerate(ds.trips.trips):
            self.vehicles.append(
                Vehicle(vid=i, departure=trip.departure,
                        origin=trip.origin, dest=trip.dest)
            )
        # Departure buckets
        self.departures_at: Dict[int, List[int]] = {}
        for v in self.vehicles:
            self.departures_at.setdefault(v.departure, []).append(v.vid)

        # Edge-exit buckets
        self.exits_at: Dict[int, List[int]] = {}

        # Node queues:  node -> source_node -> [vid, ...]  (FIFO)
        self.queues: Dict[int, Dict[int, List[int]]] = {}

        # Signalized infra
        self.signal_nodes = set(ds.lights.nodes)
        self.schedules = build_signal_schedules(solution)
        self.conflicts = ConflictTables(ds)

        # Per-tick scratch
        self._approved_pairs: List[Tuple[int, int]] = []
        self._out_used: Dict[int, int] = {}

        self.stats = SimStats()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _is_closed_now(self, eid: int) -> bool:
        return eid in self.closed_eids and CLOSURE_START <= self.t < CLOSURE_END

    def _bpr_travel_time(self, eid: int) -> int:
        """BPR travel time computed BEFORE occupancy is incremented."""
        occ = int(self.occupancy[eid])
        cap = int(self.capacity[eid])
        fft = int(self.fft[eid])
        if cap <= 0:
            return fft
        ratio = occ / cap
        tt = fft * (1.0 + 0.15 * (ratio ** 4))
        return max(fft, math.ceil(tt))

    def _admit_vehicle_to_edge(self, v: Vehicle, eid: int) -> None:
        """Place vehicle on eid (occupancy++, schedule exit)."""
        tt = self._bpr_travel_time(eid)
        self.occupancy[eid] += 1
        v.state = ON_EDGE
        v.edge_idx += 1
        v.edge_enter_time = self.t
        v.edge_exit_time = self.t + tt
        self.exits_at.setdefault(v.edge_exit_time, []).append(v.vid)

    def _enqueue(self, v: Vehicle, node: int, source: int) -> None:
        v.state = QUEUED
        v.queued_at_node = node
        v.queued_from_source = source
        self.queues.setdefault(node, {}).setdefault(source, []).append(v.vid)

    # ------------------------------------------------------------------
    # Departure
    # ------------------------------------------------------------------

    def _depart_vehicle(self, v: Vehicle) -> None:
        """Compute route and enter the network.

        Routes are fixed at departure and never change mid-simulation.

        Routing policy:
          - In closure window [1800, 10000): exclude_closed=True; fall back
            to full graph only if no alternate path exists.
          - Outside window: full graph (closed edges treated as open).
        Always enters first edge bypassing capacity (PDF rule).
        """
        in_window = CLOSURE_START <= self.t < CLOSURE_END
        if in_window:
            route = self.router._dijkstra(v.origin, v.dest, exclude_closed=True)
            if route is None:
                route = self.router.route(v.origin, v.dest, v.departure)
        else:
            route = self.router.route(v.origin, v.dest, v.departure)

        if route is None:
            v.state = FAILED
            return

        v.route = route
        v.fft_total = sum(int(self.fft[e]) for e in route)

        if not route:
            # origin == dest
            v.state = ARRIVED
            v.arrival_time = self.t
            return

        first_eid = route[0]
        # Always enter first edge, bypassing capacity.
        tt = self._bpr_travel_time(first_eid)
        self.occupancy[first_eid] += 1
        v.state = ON_EDGE
        v.edge_idx = 0
        v.edge_enter_time = self.t
        v.edge_exit_time = self.t + tt
        self.exits_at.setdefault(v.edge_exit_time, []).append(v.vid)

    # ------------------------------------------------------------------
    # Per-tick node processing
    # ------------------------------------------------------------------

    def _process_exit(self, v: Vehicle) -> None:
        cur_eid = v.route[v.edge_idx]
        self.occupancy[cur_eid] -= 1
        cur_edge = self.g.edges[cur_eid]
        node_v = cur_edge.v
        if v.edge_idx == len(v.route) - 1:
            if node_v == v.dest:
                v.state = ARRIVED
                v.arrival_time = self.t
                return
            v.state = FAILED
            return
        self._enqueue(v, node=node_v, source=cur_edge.u)

    def _try_admit_next(self, v: Vehicle) -> bool:
        next_eid = v.route[v.edge_idx + 1]
        if self._is_closed_now(next_eid):
            return False
        if self.occupancy[next_eid] >= self.capacity[next_eid]:
            return False
        used = self._out_used.get(next_eid, 0)
        if used >= int(self.lanes[next_eid]):
            return False
        self._out_used[next_eid] = used + 1
        v.queued_at_node = -1
        v.queued_from_source = -1
        self._admit_vehicle_to_edge(v, next_eid)
        return True

    def _process_signalized_node(self, node: int) -> None:
        sched = self.schedules[node]
        tt = (self.t - sched.offset) % sched.cycle
        if tt < 0:
            tt += sched.cycle
        phase_idx = int(sched.phase_at[tt])
        if phase_idx < 0:
            return  # yellow / red — no vehicles pass
        sources = sched.phase_sources[phase_idx]
        node_queues = self.queues.get(node)
        if not node_queues:
            return
        cmap = self.conflicts.conflict.get(node, {})
        approved: List[Tuple[int, int]] = []
        for src in sources:
            q = node_queues.get(src)
            if not q:
                continue
            in_eid = self.g.edge_index.get((src, node))
            if in_eid is None:
                continue
            in_lanes = int(self.lanes[in_eid])
            considered = 0
            i = 0
            while considered < in_lanes and i < len(q):
                vid = q[i]
                v = self.vehicles[vid]
                next_eid = v.route[v.edge_idx + 1]
                dst = self.g.edges[next_eid].v
                mov = (src, dst)
                # Conflict check: does this movement conflict with any already approved?
                conflict_set = cmap.get(mov, set())
                if any(p in conflict_set for p in approved):
                    considered += 1; i += 1; continue
                if self._is_closed_now(next_eid):
                    considered += 1; i += 1; continue
                if self.occupancy[next_eid] >= self.capacity[next_eid]:
                    considered += 1; i += 1; continue
                used = self._out_used.get(next_eid, 0)
                if used >= int(self.lanes[next_eid]):
                    considered += 1; i += 1; continue
                # Admit
                self._out_used[next_eid] = used + 1
                approved.append(mov)
                q.pop(i)
                v.queued_at_node = -1
                v.queued_from_source = -1
                self._admit_vehicle_to_edge(v, next_eid)
                considered += 1
                # i not incremented — next vehicle shifted to position i

    def _process_unsignalized_node(self, node: int) -> None:
        node_queues = self.queues.get(node)
        if not node_queues:
            return
        for src in sorted(node_queues.keys()):
            q = node_queues[src]
            i = 0
            while i < len(q):
                vid = q[i]
                v = self.vehicles[vid]
                next_eid = v.route[v.edge_idx + 1]
                if self._is_closed_now(next_eid):
                    i += 1; continue
                if self.occupancy[next_eid] >= self.capacity[next_eid]:
                    i += 1; continue
                used = self._out_used.get(next_eid, 0)
                if used >= int(self.lanes[next_eid]):
                    i += 1; continue
                self._out_used[next_eid] = used + 1
                q.pop(i)
                v.queued_at_node = -1
                v.queued_from_source = -1
                self._admit_vehicle_to_edge(v, next_eid)
                # i not incremented

    # ------------------------------------------------------------------
    # Main step
    # ------------------------------------------------------------------

    def step(self) -> None:
        if self.done:
            return
        t = self.t

        # 1. Process edge exits
        exits = self.exits_at.pop(t, None)
        if exits:
            for vid in exits:
                self._process_exit(self.vehicles[vid])

        # 2. Departures
        deps = self.departures_at.pop(t, None)
        if deps:
            for vid in deps:
                v = self.vehicles[vid]
                self._depart_vehicle(v)
                if v.state == ON_EDGE:
                    self.stats.dispatched += 1

        # 3. Process intersections
        self._out_used.clear()
        for node in sorted(self.queues.keys()):
            if not self.queues[node]:
                continue
            if node in self.signal_nodes:
                self._process_signalized_node(node)
            else:
                self._process_unsignalized_node(node)

        # 4. Stats
        self._tick_stats()

        # 5. Advance
        self.t += 1
        if self.t >= SIM_DURATION:
            self._finalize()
            self.done = True

    # ------------------------------------------------------------------
    # Stats / finalize
    # ------------------------------------------------------------------

    def _tick_stats(self) -> None:
        s = self.stats
        s.sim_time = self.t
        if self.t % 60 == 0:
            in_net = 0
            arrived = 0
            for v in self.vehicles:
                if v.state in (ON_EDGE, QUEUED):
                    in_net += 1
                elif v.state == ARRIVED:
                    arrived += 1
            s.in_network = in_net
            s.arrived = arrived
            s.update_top_congested(self.occupancy, self.capacity)

    def _finalize(self) -> None:
        s = self.stats
        total_delay = 0
        arrived = 0
        stuck = 0
        arrived_delay = 0
        for v in self.vehicles:
            if v.state == ARRIVED:
                d = max(0, (v.arrival_time - v.departure) - v.fft_total)
                arrived_delay += d
                arrived += 1
            else:
                d = max(0, SIM_DURATION - v.departure)
                stuck += 1
            total_delay += d
        s.total_delay = total_delay
        s.arrived_delay = arrived_delay
        s.arrived = arrived
        s.stuck = stuck
        s.in_network = 0
        if arrived > 0:
            s.avg_delay_arrived = arrived_delay / arrived

    @property
    def score(self) -> int:
        return self.stats.total_delay

    def run(self) -> int:
        while not self.done:
            self.step()
        return self.score
