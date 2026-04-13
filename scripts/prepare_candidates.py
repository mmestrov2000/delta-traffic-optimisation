#!/usr/bin/env python3
"""
Prepare multiple candidate solutions to disk, then submit them all
in one session to minimize login attempts.
"""

import os
import sys
import copy
import random
import math
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.io_utils import (
    Dataset, Phase, SignalConfig, Solution,
    load_all, parse_solution, write_solution,
)
from src.router import Router
from src.conflict import movements_conflict
from src.validator import validate

CLOSURE_START = 1800
CLOSURE_END = 10000

ds = load_all('data')
g = ds.graph
router = Router(ds)
signal_set = set(ds.lights.nodes)

# Compute traffic flows
print("Computing traffic flows...")
flows = defaultdict(lambda: defaultdict(int))
edge_flows = defaultdict(int)
movements = defaultdict(lambda: defaultdict(int))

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
            if i + 1 < len(route):
                next_e = g.edges[route[i+1]]
                movements[e.v][(e.u, next_e.v)] += 1

print("Done computing flows.")

def get_sources(node):
    return sorted({g.edges[e].u for e in g.in_edges.get(node, [])})

def get_dests(node):
    return sorted({g.edges[e].v for e in g.out_edges.get(node, [])})

def find_non_conflicting_groups(node):
    sources = get_sources(node)
    dests = get_dests(node)
    if len(sources) <= 1:
        return [sources]
    src_conflicts = defaultdict(set)
    for i, s1 in enumerate(sources):
        for s2 in sources[i+1:]:
            has_conflict = False
            for d1 in dests:
                if s1 == d1: continue
                for d2 in dests:
                    if s2 == d2: continue
                    if movements_conflict(s1, d1, s2, d2, ds.coords):
                        has_conflict = True
                        break
                if has_conflict: break
            if has_conflict:
                src_conflicts[s1].add(s2)
                src_conflicts[s2].add(s1)
    sorted_sources = sorted(sources, key=lambda s: flows[node].get(s, 0), reverse=True)
    groups = []
    for src in sorted_sources:
        placed = False
        for gi, group in enumerate(groups):
            if not any(s in src_conflicts.get(src, set()) for s in group):
                group.append(src)
                placed = True
                break
        if not placed:
            groups.append([src])
    return groups

# Load current best
best_sol = parse_solution('solutions/best.txt')
os.makedirs('candidates', exist_ok=True)

candidates = []

# ── Candidate 1: Source ordering by flow (ensure highest flow first) ──
print("Generating candidate 1: source reorder by flow...")
sol = copy.deepcopy(best_sol)
for node in ds.lights.nodes:
    cfg = sol.signals[node]
    for pi, ph in enumerate(cfg.phases):
        ordered = sorted(ph.sources, key=lambda s: flows[node].get(s, 0), reverse=True)
        cfg.phases[pi] = Phase(green=ph.green, sources=ordered)
try:
    validate(sol, ds)
    write_solution('candidates/c01_reorder_flow.txt', sol)
    candidates.append(('c01_reorder_flow', sol))
except Exception as e:
    print(f"  Invalid: {e}")

# ── Candidate 2: Source ordering by flow, but REVERSE for conflict priority ──
# Lower-flow sources first means high-flow sources get processed later
# but at intersections with few conflicts this shouldn't matter much
# Actually, let's try ordering by the HIGHEST individual movement flow
print("Generating candidate 2: source order by max movement flow...")
sol = copy.deepcopy(best_sol)
for node in ds.lights.nodes:
    cfg = sol.signals[node]
    for pi, ph in enumerate(cfg.phases):
        # Order by the max flow of any single movement from this source
        def max_mov_flow(s):
            return max((movements[node].get((s, d), 0) for d in get_dests(node) if d != s), default=0)
        ordered = sorted(ph.sources, key=max_mov_flow, reverse=True)
        cfg.phases[pi] = Phase(green=ph.green, sources=ordered)
try:
    validate(sol, ds)
    write_solution('candidates/c02_reorder_max_mov.txt', sol)
    candidates.append(('c02_reorder_max_mov', sol))
except Exception as e:
    print(f"  Invalid: {e}")

# ── Candidate 3: Green wave with offsets perfectly aligned ──
# Start from best, recalculate offsets for perfect green waves
print("Generating candidate 3: perfect green wave offsets...")
sol = copy.deepcopy(best_sol)
# Build downstream chains from high-flow intersections
signal_load = [(n, sum(flows[n].values())) for n in ds.lights.nodes]
signal_load.sort(key=lambda x: -x[1])
visited = set()
for start_node, _ in signal_load:
    if start_node in visited:
        continue
    chain = [start_node]
    visited.add(start_node)
    cur = start_node
    while True:
        best_next, best_flow, best_fft = None, 0, 0
        for eid in g.out_edges.get(cur, []):
            e = g.edges[eid]
            if e.v in signal_set and e.v not in visited:
                f = edge_flows.get(eid, 0)
                if f > best_flow:
                    best_flow = f
                    best_next = e.v
                    best_fft = g.fft(eid)
        if best_next is None or best_flow < 5:
            break
        chain.append(best_next)
        visited.add(best_next)
        cur = best_next
    if len(chain) >= 2:
        base_off = sol.signals[chain[0]].offset
        cum_fft = 0
        for i in range(1, len(chain)):
            eid = g.edge_index.get((chain[i-1], chain[i]))
            if eid is not None:
                cum_fft += g.fft(eid)
            cfg = sol.signals[chain[i]]
            new_off = (base_off + cum_fft) % cfg.cycle
            sol.signals[chain[i]] = SignalConfig(
                node=chain[i], offset=new_off, phases=cfg.phases)
try:
    validate(sol, ds)
    write_solution('candidates/c03_green_wave.txt', sol)
    candidates.append(('c03_green_wave', sol))
except Exception as e:
    print(f"  Invalid: {e}")

# ── Candidate 4: Two-phase split for high-conflict, high-traffic nodes ──
print("Generating candidate 4: selective 2-phase split...")
sol = copy.deepcopy(best_sol)
split_count = 0
for node in ds.lights.nodes:
    groups = find_non_conflicting_groups(node)
    if len(groups) < 2:
        continue
    total_flow = sum(flows[node].get(s, 0) for s in get_sources(node))
    group_flows = [sum(flows[node].get(s, 0) for s in grp) for grp in groups]
    # Only split if minority group has significant flow (>5% of total)
    if total_flow > 100 and min(group_flows) > total_flow * 0.05:
        phases = []
        for gi, grp in enumerate(groups):
            gf = group_flows[gi]
            green = max(5, min(120, round(117 * gf / max(1, total_flow))))
            ordered = sorted(grp, key=lambda s: flows[node].get(s, 0), reverse=True)
            phases.append(Phase(green=green, sources=ordered))
        new_cycle = sum(p.green for p in phases) + 3 * len(phases)
        old_off = sol.signals[node].offset % new_cycle
        sol.signals[node] = SignalConfig(node=node, offset=old_off, phases=phases)
        split_count += 1
print(f"  Split {split_count} nodes into multiple phases")
try:
    validate(sol, ds)
    write_solution('candidates/c04_selective_split.txt', sol)
    candidates.append(('c04_selective_split', sol))
except Exception as e:
    print(f"  Invalid: {e}")

# ── Candidate 5: All offsets = 0 (baseline comparison) ──
print("Generating candidate 5: all offsets zero...")
sol = copy.deepcopy(best_sol)
for node in ds.lights.nodes:
    cfg = sol.signals[node]
    sol.signals[node] = SignalConfig(node=node, offset=0, phases=cfg.phases)
try:
    validate(sol, ds)
    write_solution('candidates/c05_zero_offsets.txt', sol)
    candidates.append(('c05_zero_offsets', sol))
except Exception as e:
    print(f"  Invalid: {e}")

# ── Candidate 6: Green=119 with current offsets ──
print("Generating candidate 6: green=119...")
sol = copy.deepcopy(best_sol)
for node in ds.lights.nodes:
    cfg = sol.signals[node]
    sources = cfg.phases[0].sources
    new_cycle = 122
    new_off = cfg.offset % new_cycle
    sol.signals[node] = SignalConfig(
        node=node, offset=new_off,
        phases=[Phase(green=119, sources=sources)])
try:
    validate(sol, ds)
    write_solution('candidates/c06_green119.txt', sol)
    candidates.append(('c06_green119', sol))
except Exception as e:
    print(f"  Invalid: {e}")

# ── Candidate 7: Green=117 with current offsets ──
print("Generating candidate 7: green=117...")
sol = copy.deepcopy(best_sol)
for node in ds.lights.nodes:
    cfg = sol.signals[node]
    sources = cfg.phases[0].sources
    new_cycle = 120
    new_off = cfg.offset % new_cycle
    sol.signals[node] = SignalConfig(
        node=node, offset=new_off,
        phases=[Phase(green=117, sources=sources)])
try:
    validate(sol, ds)
    write_solution('candidates/c07_green117.txt', sol)
    candidates.append(('c07_green117', sol))
except Exception as e:
    print(f"  Invalid: {e}")

# ── Candidate 8: Current best + random small offset perturbations (5 variants) ──
for trial in range(5):
    print(f"Generating candidate 8.{trial}: small offset perturbation...")
    sol = copy.deepcopy(best_sol)
    # Perturb top 20 busiest signals by ±1-5
    busy = sorted(ds.lights.nodes, key=lambda n: sum(flows[n].values()), reverse=True)
    n_perturb = random.choice([3, 5, 8, 12])
    nodes_to_perturb = random.sample(busy[:60], min(n_perturb, 60))
    for node in nodes_to_perturb:
        cfg = sol.signals[node]
        delta = random.choice([-5, -3, -2, -1, 1, 2, 3, 5])
        new_off = (cfg.offset + delta) % cfg.cycle
        sol.signals[node] = SignalConfig(node=node, offset=new_off, phases=cfg.phases)
    try:
        validate(sol, ds)
        write_solution(f'candidates/c08_perturb_{trial}.txt', sol)
        candidates.append((f'c08_perturb_{trial}', sol))
    except Exception as e:
        print(f"  Invalid: {e}")

# ── Candidate 9: Source ordering to minimize high-flow conflicts ──
# For each signal with conflicts, order sources so that the highest-flow
# source that has conflicts goes FIRST (gets priority)
print("Generating candidate 9: conflict-aware source ordering...")
sol = copy.deepcopy(best_sol)
for node in ds.lights.nodes:
    cfg = sol.signals[node]
    sources = cfg.phases[0].sources
    dests_list = get_dests(node)

    # Calculate conflict weight for each source
    # A source's conflict weight = sum of flows of its conflicting movements
    src_conflict_weight = {}
    for s in sources:
        weight = 0
        for d in dests_list:
            if s == d: continue
            mov_flow = movements[node].get((s, d), 0)
            if mov_flow == 0: continue
            # Check if this movement conflicts with any other
            for s2 in sources:
                if s2 == s: continue
                for d2 in dests_list:
                    if s2 == d2: continue
                    if movements_conflict(s, d, s2, d2, ds.coords):
                        weight += mov_flow * movements[node].get((s2, d2), 0)
        src_conflict_weight[s] = weight

    # Sort: highest conflict weight first (gets priority), then by flow
    ordered = sorted(sources, key=lambda s: (src_conflict_weight.get(s, 0), flows[node].get(s, 0)), reverse=True)
    cfg.phases[0] = Phase(green=cfg.phases[0].green, sources=ordered)
try:
    validate(sol, ds)
    write_solution('candidates/c09_conflict_order.txt', sol)
    candidates.append(('c09_conflict_order', sol))
except Exception as e:
    print(f"  Invalid: {e}")

# ── Candidate 10: Two-phase ONLY for node 719 (highest conflict traffic) ──
# Node 719: 518->1237 (451) conflicts with 720->1446 (27) and 1446->720 (18)
# Splitting: phase1=[518,1237], phase2=[720,1446]
print("Generating candidate 10: split only node 719...")
sol = copy.deepcopy(best_sol)
node = 719
groups = find_non_conflicting_groups(node)
if len(groups) >= 2:
    total_flow = sum(flows[node].values())
    phases = []
    for grp in groups:
        gf = sum(flows[node].get(s, 0) for s in grp)
        green = max(5, min(120, round(117 * gf / max(1, total_flow))))
        ordered = sorted(grp, key=lambda s: flows[node].get(s, 0), reverse=True)
        phases.append(Phase(green=green, sources=ordered))
    new_cycle = sum(p.green for p in phases) + 3 * len(phases)
    old_off = sol.signals[node].offset % new_cycle
    sol.signals[node] = SignalConfig(node=node, offset=old_off, phases=phases)
try:
    validate(sol, ds)
    write_solution('candidates/c10_split_719.txt', sol)
    candidates.append(('c10_split_719', sol))
except Exception as e:
    print(f"  Invalid: {e}")

print(f"\n=== Generated {len(candidates)} candidates ===")
for name, _ in candidates:
    print(f"  {name}")
