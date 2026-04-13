#!/usr/bin/env python3
"""
Deep analysis of delay sources to identify exactly where optimization
opportunities exist.
"""

import sys, os, math
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.io_utils import load_all, parse_solution
from src.router import Router
from src.simulator import Simulator
from src.conflict import movements_conflict

CLOSURE_START = 1800
CLOSURE_END = 10000

ds = load_all('data')
sol = parse_solution('solutions/best.txt')
g = ds.graph
router = Router(ds)
signal_set = set(ds.lights.nodes)

# Run simulation with instrumentation
print("Running simulation with detailed tracking...")
sim = Simulator(ds, sol)

# Track per-vehicle delays
vehicle_delays = []
# Track queue waiting time per intersection
queue_waits = defaultdict(list)  # node -> list of wait times
# Track edge congestion
edge_time_spent = defaultdict(int)  # eid -> total extra time from BPR

# Run sim
while not sim.done:
    sim.step()

# Analyze results
print(f"\nTotal delay: {sim.score}")

# Per-vehicle breakdown
arrived = 0
stuck = 0
arrived_delays = []
stuck_delays = []
for v in sim.vehicles:
    if v.state == 3:  # ARRIVED
        d = max(0, (v.arrival_time - v.departure) - v.fft_total)
        arrived_delays.append((v.vid, d, v.departure, v.fft_total, v.arrival_time - v.departure))
        arrived += 1
    else:
        d = max(0, 14400 - v.departure)
        stuck_delays.append((v.vid, d, v.departure))
        stuck += 1

print(f"\nArrived: {arrived}, Stuck: {stuck}")

if stuck > 0:
    total_stuck_delay = sum(d for _, d, _ in stuck_delays)
    print(f"Total stuck delay: {total_stuck_delay}")
    print(f"Stuck vehicles by departure time:")
    for vid, d, dep in sorted(stuck_delays, key=lambda x: -x[1])[:20]:
        trip = ds.trips.trips[vid]
        in_window = CLOSURE_START <= dep < CLOSURE_END
        print(f"  vid={vid}: dep={dep} origin={trip.origin} dest={trip.dest} delay={d} closure={'YES' if in_window else 'NO'}")

if arrived_delays:
    total_arrived_delay = sum(d for _, d, _, _, _ in arrived_delays)
    print(f"\nTotal arrived delay: {total_arrived_delay}")
    print(f"Average arrived delay: {total_arrived_delay/len(arrived_delays):.1f}")

    # Distribution of delays
    delays_only = [d for _, d, _, _, _ in arrived_delays]
    delays_only.sort()
    print(f"Delay percentiles: p50={delays_only[len(delays_only)//2]}, p90={delays_only[int(len(delays_only)*0.9)]}, p99={delays_only[int(len(delays_only)*0.99)]}, max={delays_only[-1]}")

    # Top 20 most delayed vehicles
    print(f"\nTop 20 most delayed (arrived) vehicles:")
    for vid, d, dep, fft, actual in sorted(arrived_delays, key=lambda x: -x[1])[:20]:
        trip = ds.trips.trips[vid]
        in_window = CLOSURE_START <= dep < CLOSURE_END
        ratio = actual / max(1, fft)
        route_eids = router._dijkstra(trip.origin, trip.dest, exclude_closed=in_window)
        route_len = len(route_eids) if route_eids else 0
        print(f"  vid={vid}: dep={dep} delay={d} fft={fft} actual={actual} ratio={ratio:.1f}x route_edges={route_len} closure={'YES' if in_window else 'NO'}")

    # Delays by departure time bucket
    print(f"\nDelay by departure time bucket:")
    buckets = defaultdict(list)
    for vid, d, dep, _, _ in arrived_delays:
        bucket = (dep // 1800) * 1800  # 30-min buckets
        buckets[bucket].append(d)
    for b in sorted(buckets.keys()):
        ds_list = buckets[b]
        label = ""
        if CLOSURE_START <= b < CLOSURE_END:
            label = " [CLOSURE]"
        print(f"  [{b:5d}-{b+1800:5d}){label}: n={len(ds_list):4d} avg_delay={sum(ds_list)/len(ds_list):7.1f} total={sum(ds_list):8d}")

# Analyze which edges cause the most congestion
print(f"\nTop 30 most congested edges (by flow):")
edge_flow_count = defaultdict(int)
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
    for eid in route:
        edge_flow_count[eid] += 1

# Sort by flow/capacity ratio
edge_congestion = []
for eid in range(len(g.edges)):
    e = g.edges[eid]
    flow = edge_flow_count.get(eid, 0)
    cap = g.capacity(eid)
    if flow > 0:
        edge_congestion.append((eid, e.u, e.v, flow, cap, flow/cap, e.length, e.lanes, g.fft(eid)))

edge_congestion.sort(key=lambda x: -x[5])  # by flow/capacity ratio
print(f"{'eid':>5} {'u':>5} {'v':>5} {'flow':>5} {'cap':>4} {'ratio':>6} {'len':>5} {'lanes':>5} {'fft':>4} {'signal':>7}")
for eid, u, v, flow, cap, ratio, length, lanes, fft in edge_congestion[:30]:
    sig = "YES" if v in signal_set else ""
    print(f"{eid:5d} {u:5d} {v:5d} {flow:5d} {cap:4d} {ratio:6.2f} {length:5d} {lanes:5d} {fft:4d} {sig:>7}")

# Check: how many vehicles use closed edges outside closure window?
closed_set = set(ds.closed.pairs)
print(f"\nClosed edges:")
for u, v in ds.closed.pairs:
    eid = g.edge_index.get((u, v), -1)
    flow = edge_flow_count.get(eid, 0) if eid >= 0 else 0
    print(f"  {u} -> {v}: eid={eid}, total_flow={flow}")

# Analyze signal waiting specifically
print(f"\n=== Signal phase analysis for top busy signals ===")
busy_signals = sorted(ds.lights.nodes, key=lambda n: sum(router._dijkstra is not None for _ in [1]), reverse=False)

# Compute flow through each signal
sig_flows = {}
for node in ds.lights.nodes:
    total = 0
    for eid in g.in_edges.get(node, []):
        total += edge_flow_count.get(eid, 0)
    sig_flows[node] = total

busy_signals = sorted(ds.lights.nodes, key=lambda n: sig_flows.get(n, 0), reverse=True)

for node in busy_signals[:15]:
    cfg = sol.signals[node]
    in_eids = g.in_edges.get(node, [])
    out_eids = g.out_edges.get(node, [])
    sources = sorted({g.edges[e].u for e in in_eids})
    dests = sorted({g.edges[e].v for e in out_eids})

    # Compute flows per source
    src_flows = {}
    for eid in in_eids:
        e = g.edges[eid]
        src_flows[e.u] = edge_flow_count.get(eid, 0)

    # Count conflicting pairs
    conflict_pairs = []
    for i, s1 in enumerate(sources):
        for s2 in sources[i+1:]:
            for d1 in dests:
                if s1 == d1: continue
                for d2 in dests:
                    if s2 == d2: continue
                    if movements_conflict(s1, d1, s2, d2, ds.coords):
                        conflict_pairs.append((s1, d1, s2, d2))

    print(f"\nNode {node}: total_flow={sig_flows[node]}, phases={cfg.n_phases}, "
          f"offset={cfg.offset}, cycle={cfg.cycle}")
    print(f"  Sources: {[(s, src_flows.get(s,0)) for s in sources]}")
    print(f"  Phase order: {cfg.phases[0].sources}")
    print(f"  Conflicting movement pairs: {len(conflict_pairs)}")

    # Check throughput capacity
    # In single-phase with green=120, cycle=123:
    # Each source can process up to incoming_lanes vehicles per green second
    # Total throughput = 120 * sum(incoming_lanes) per cycle
    # But conflicts reduce this
    total_in_lanes = sum(g.edges[eid].lanes for eid in in_eids)
    throughput_per_cycle = 120 * total_in_lanes  # theoretical max
    demand_per_cycle = sig_flows[node]  # total vehicles over 14400s
    # Vehicles arrive over ~10800s (rush period), that's ~88 cycles
    n_cycles = 10800 / cfg.cycle
    demand_per_cycle_actual = sig_flows[node] / n_cycles
    print(f"  Throughput/cycle: {throughput_per_cycle} (theory), demand/cycle: {demand_per_cycle_actual:.1f}")
    print(f"  Utilization: {demand_per_cycle_actual/throughput_per_cycle*100:.1f}%")
