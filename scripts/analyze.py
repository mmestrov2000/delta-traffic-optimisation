#!/usr/bin/env python3
"""Analyze traffic patterns and current solution to find optimization opportunities."""

import sys, os, math
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.io_utils import load_all, parse_solution
from src.router import Router
from src.conflict import ConflictTables, movements_conflict

CLOSURE_START = 1800
CLOSURE_END = 10000

ds = load_all('data')
sol = parse_solution('solutions/best.txt')
router = Router(ds)
g = ds.graph

print(f"Nodes: {g.n_nodes}, Edges: {len(g.edges)}, Lights: {len(ds.lights.nodes)}, Trips: {len(ds.trips.trips)}")

# 1. Compute traffic flows through each signalized intersection
signal_set = set(ds.lights.nodes)
# flows[node][source] = count of vehicles passing through
flows = defaultdict(lambda: defaultdict(int))
# edge_flows[eid] = count
edge_flows = defaultdict(int)
# route through each signal: track (source, dest) movements
movements = defaultdict(lambda: defaultdict(int))  # node -> (src, dst) -> count

for trip in ds.trips.trips:
    in_window = CLOSURE_START <= trip.departure < CLOSURE_END
    if in_window:
        route = router._dijkstra(trip.origin, trip.dest, exclude_closed=True)
        if route is None:
            route = router.route(trip.origin, trip.dest, trip.departure)
    else:
        route = router.route(trip.origin, trip.dest, trip.departure)
    if not route:
        continue
    for i, eid in enumerate(route):
        e = g.edges[eid]
        edge_flows[eid] += 1
        if e.v in signal_set:
            flows[e.v][e.u] += 1
            # What's the next edge destination?
            if i + 1 < len(route):
                next_e = g.edges[route[i+1]]
                movements[e.v][(e.u, next_e.v)] += 1

# 2. Analyze each signal
print("\n=== Top 30 busiest signals ===")
signal_load = [(node, sum(flows[node].values())) for node in ds.lights.nodes]
signal_load.sort(key=lambda x: -x[1])

for node, total in signal_load[:30]:
    cfg = sol.signals[node]
    sources = sorted(flows[node].items(), key=lambda x: -x[1])
    n_in = len(sources)
    print(f"\nNode {node}: total={total} vehicles, {n_in} sources, offset={cfg.offset}, cycle={cfg.cycle}")

    # Check conflicts at this intersection
    in_eids = g.in_edges.get(node, [])
    out_eids = g.out_edges.get(node, [])
    src_nodes = sorted({g.edges[e].u for e in in_eids})
    dst_nodes = sorted({g.edges[e].v for e in out_eids})

    # Count conflicting movement pairs
    conflict_count = 0
    total_pairs = 0
    for i, s1 in enumerate(src_nodes):
        for d1 in dst_nodes:
            if s1 == d1: continue
            for s2 in src_nodes[i+1:]:
                for d2 in dst_nodes:
                    if s2 == d2: continue
                    total_pairs += 1
                    if movements_conflict(s1, d1, s2, d2, ds.coords):
                        conflict_count += 1

    # Current source order in solution
    phase_sources = cfg.phases[0].sources
    print(f"  Sources by flow: {[(s, flows[node][s]) for s in [x[0] for x in sources[:6]]]}")
    print(f"  Current order:   {phase_sources[:6]}{'...' if len(phase_sources) > 6 else ''}")
    print(f"  Conflicts: {conflict_count}/{total_pairs} movement pairs")

# 3. Find highest-traffic corridors (sequences of signals)
print("\n\n=== Top 20 highest-flow edges between signals ===")
signal_edges = []
for eid in range(len(g.edges)):
    e = g.edges[eid]
    if e.u in signal_set and e.v in signal_set and edge_flows[eid] > 0:
        signal_edges.append((eid, e.u, e.v, edge_flows[eid], g.fft(eid)))
signal_edges.sort(key=lambda x: -x[3])
for eid, u, v, flow, fft in signal_edges[:20]:
    off_u = sol.signals[u].offset
    off_v = sol.signals[v].offset
    print(f"  {u} -> {v}: flow={flow}, fft={fft}s, offset_diff={off_v - off_u}, ideal_offset={(off_u + fft) % 123}")

# 4. Count how many vehicles hit closed edges
print("\n\n=== Closed edge impact ===")
closed_set = set(ds.closed.pairs)
vehicles_hitting_closed = 0
for trip in ds.trips.trips:
    in_window = CLOSURE_START <= trip.departure < CLOSURE_END
    if not in_window:
        route = router.route(trip.origin, trip.dest, trip.departure)
        if route:
            for eid in route:
                e = g.edges[eid]
                if (e.u, e.v) in closed_set:
                    vehicles_hitting_closed += 1
                    break

print(f"Vehicles departing outside closure that use closed edges: {vehicles_hitting_closed}")
print(f"Vehicles departing during closure [1800,10000): {sum(1 for t in ds.trips.trips if 1800 <= t.departure < 10000)}")
print(f"Vehicles departing before closure [0,1800): {sum(1 for t in ds.trips.trips if t.departure < 1800)}")
print(f"Vehicles departing after closure [10000,10800]: {sum(1 for t in ds.trips.trips if t.departure >= 10000)}")

# 5. Analyze which movements have the most conflicts at busy intersections
print("\n\n=== Movement conflict analysis at top 10 signals ===")
for node, total in signal_load[:10]:
    node_movs = movements[node]
    if not node_movs:
        continue
    sorted_movs = sorted(node_movs.items(), key=lambda x: -x[1])
    print(f"\nNode {node} (total flow={total}):")

    # Check which top movements conflict with each other
    top_movs = sorted_movs[:8]
    for (s, d), count in top_movs:
        conflicts_with = []
        for (s2, d2), count2 in top_movs:
            if (s, d) == (s2, d2): continue
            if movements_conflict(s, d, s2, d2, ds.coords):
                conflicts_with.append(f"({s2}->{d2}:{count2})")
        print(f"  ({s}->{d}): {count} vehicles, conflicts with: {', '.join(conflicts_with) if conflicts_with else 'none'}")
