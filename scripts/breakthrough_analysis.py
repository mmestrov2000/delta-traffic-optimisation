#!/usr/bin/env python3
"""
Deep breakthrough analysis: find where the real delay savings are.

Key questions:
1. Which signals have the most conflict-blocked vehicles?
2. What's the throughput bottleneck at each signal?
3. Would multi-phase help specific high-conflict intersections?
4. What's the optimal green time (not necessarily 120)?
5. How much delay comes from source ordering vs offsets vs phase structure?
"""

import sys, os, math
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.io_utils import load_all, parse_solution, Phase, SignalConfig, Solution
from src.router import Router
from src.conflict import movements_conflict, ConflictTables
from src.simulator import Simulator

CLOSURE_START = 1800
CLOSURE_END = 10000

ds = load_all('data')
sol = parse_solution('solutions/best.txt')
g = ds.graph
router = Router(ds)
signal_set = set(ds.lights.nodes)

# ═══════════════════════════════════════════════════════════════
# 1. Compute per-edge flows and per-signal movement flows
# ═══════════════════════════════════════════════════════════════
print("Computing traffic flows...")
edge_flows = defaultdict(int)
signal_flows = defaultdict(lambda: defaultdict(int))  # node -> source -> count
movements = defaultdict(lambda: defaultdict(int))      # node -> (src,dst) -> count
vehicle_routes = {}  # vid -> route

for i, trip in enumerate(ds.trips.trips):
    in_w = CLOSURE_START <= trip.departure < CLOSURE_END
    if in_w:
        route = router._dijkstra(trip.origin, trip.dest, exclude_closed=True)
        if route is None:
            route = router.route(trip.origin, trip.dest, trip.departure)
    else:
        route = router.route(trip.origin, trip.dest, trip.departure)
    if not route:
        continue
    vehicle_routes[i] = route
    for j, eid in enumerate(route):
        e = g.edges[eid]
        edge_flows[eid] += 1
        if e.v in signal_set:
            signal_flows[e.v][e.u] += 1
            if j + 1 < len(route):
                next_e = g.edges[route[j+1]]
                movements[e.v][(e.u, next_e.v)] += 1
print("Done.")

# ═══════════════════════════════════════════════════════════════
# 2. Run simulation with conflict tracking
# ═══════════════════════════════════════════════════════════════
print("\nRunning simulation with conflict tracking...")
sim = Simulator(ds, sol)

# Monkey-patch to track conflict blocks
conflict_blocks = defaultdict(int)  # node -> count of conflict-blocked attempts
signal_throughput = defaultdict(int)  # node -> vehicles passed
signal_queue_time = defaultdict(list)  # node -> list of queue wait times
queue_enter_time = {}  # vid -> time entered queue

original_process_sig = sim._process_signalized_node

def patched_process_sig(node):
    sched = sim.schedules[node]
    tt = (sim.t - sched.offset) % sched.cycle
    if tt < 0:
        tt += sched.cycle
    phase_idx = int(sched.phase_at[tt])
    if phase_idx < 0:
        return
    sources = sched.phase_sources[phase_idx]
    node_queues = sim.queues.get(node)
    if not node_queues:
        return
    cmap = sim.conflicts.conflict.get(node, {})
    approved = []
    for src in sources:
        q = node_queues.get(src)
        if not q:
            continue
        in_eid = g.edge_index.get((src, node))
        if in_eid is None:
            continue
        in_lanes = int(sim.lanes[in_eid])
        considered = 0
        i = 0
        while considered < in_lanes and i < len(q):
            vid = q[i]
            v = sim.vehicles[vid]
            next_eid = v.route[v.edge_idx + 1]
            dst = g.edges[next_eid].v
            mov = (src, dst)
            conflict_set = cmap.get(mov, set())
            if any(p in conflict_set for p in approved):
                conflict_blocks[node] += 1
                considered += 1; i += 1; continue
            if sim._is_closed_now(next_eid):
                considered += 1; i += 1; continue
            if sim.occupancy[next_eid] >= sim.capacity[next_eid]:
                considered += 1; i += 1; continue
            used = sim._out_used.get(next_eid, 0)
            if used >= int(sim.lanes[next_eid]):
                considered += 1; i += 1; continue
            # Admit
            sim._out_used[next_eid] = used + 1
            approved.append(mov)
            q.pop(i)
            signal_throughput[node] += 1
            # Track queue time
            if vid in queue_enter_time:
                wait = sim.t - queue_enter_time[vid]
                signal_queue_time[node].append(wait)
                del queue_enter_time[vid]
            v.queued_at_node = -1
            v.queued_from_source = -1
            sim._admit_vehicle_to_edge(v, next_eid)
            considered += 1

sim._process_signalized_node = patched_process_sig

# Also track when vehicles enter queues
original_enqueue = sim._enqueue
def patched_enqueue(v, node, source):
    queue_enter_time[v.vid] = sim.t
    original_enqueue(v, node, source)
sim._enqueue = patched_enqueue

while not sim.done:
    sim.step()

print(f"Local sim score: {sim.score}")

# ═══════════════════════════════════════════════════════════════
# 3. Analyze results
# ═══════════════════════════════════════════════════════════════

# Stuck vehicles
stuck_vids = [v for v in sim.vehicles if v.state != 3]  # not ARRIVED
arrived_vids = [v for v in sim.vehicles if v.state == 3]
print(f"\nArrived: {len(arrived_vids)}, Stuck: {len(stuck_vids)}")

# Where are stuck vehicles stuck?
stuck_locations = defaultdict(int)
for v in stuck_vids:
    if v.queued_at_node >= 0:
        stuck_locations[v.queued_at_node] += 1
    elif v.state == 1:  # ON_EDGE
        eid = v.route[v.edge_idx]
        stuck_locations[f"edge_{eid}"] += 1

print(f"\nTop 20 locations where vehicles are stuck:")
for loc, cnt in sorted(stuck_locations.items(), key=lambda x: -x[1])[:20]:
    if isinstance(loc, int):
        is_sig = "SIGNAL" if loc in signal_set else "unsig"
        print(f"  Node {loc} ({is_sig}): {cnt} vehicles stuck")
    else:
        print(f"  {loc}: {cnt} vehicles stuck")

# Conflict blocks analysis
print(f"\nTop 30 signals by CONFLICT BLOCKS (vehicles denied due to conflicts):")
print(f"{'node':>6} {'blocks':>7} {'thruput':>7} {'block%':>7} {'flow':>6} {'sources':>8} {'groups':>7}")
for node, blocks in sorted(conflict_blocks.items(), key=lambda x: -x[1])[:30]:
    thru = signal_throughput.get(node, 0)
    total = blocks + thru
    pct = blocks / max(1, total) * 100
    flow = sum(signal_flows[node].values())
    sources = sorted(signal_flows[node].keys())

    # Compute conflict groups
    dests = sorted({g.edges[e].v for e in g.out_edges.get(node, [])})
    src_conflicts = defaultdict(set)
    for i, s1 in enumerate(sources):
        for s2 in sources[i+1:]:
            for d1 in dests:
                if s1 == d1: continue
                for d2 in dests:
                    if s2 == d2: continue
                    if movements_conflict(s1, d1, s2, d2, ds.coords):
                        src_conflicts[s1].add(s2)
                        src_conflicts[s2].add(s1)
                        break
                else: continue
                break
    groups = []
    for src in sorted(sources, key=lambda s: signal_flows[node].get(s, 0), reverse=True):
        placed = False
        for grp in groups:
            if not any(s in src_conflicts.get(src, set()) for s in grp):
                grp.append(src); placed = True; break
        if not placed:
            groups.append([src])

    n_groups = len(groups)
    print(f"  {node:5d} {blocks:7d} {thru:7d} {pct:6.1f}% {flow:6d} {len(sources):8d} {n_groups:7d}")

# Queue wait times analysis
print(f"\nTop 20 signals by AVERAGE QUEUE WAIT TIME:")
avg_waits = {}
for node, waits in signal_queue_time.items():
    if len(waits) >= 10:
        avg_waits[node] = sum(waits) / len(waits)
for node, avg in sorted(avg_waits.items(), key=lambda x: -x[1])[:20]:
    waits = signal_queue_time[node]
    total_wait = sum(waits)
    blocks = conflict_blocks.get(node, 0)
    flow = sum(signal_flows[node].values())
    p90 = sorted(waits)[int(len(waits)*0.9)]
    print(f"  Node {node}: avg={avg:.1f}s p90={p90}s total_wait={total_wait} n={len(waits)} blocks={blocks} flow={flow}")

# ═══════════════════════════════════════════════════════════════
# 4. Phase split analysis: simulate what 2-phase would do
# ═══════════════════════════════════════════════════════════════
print(f"\n\n{'='*60}")
print("PHASE SPLIT OPPORTUNITY ANALYSIS")
print(f"{'='*60}")

# For signals with high conflict blocks and multiple conflict groups,
# estimate the benefit of splitting
candidates = []
for node, blocks in sorted(conflict_blocks.items(), key=lambda x: -x[1])[:50]:
    sources = sorted(signal_flows[node].keys())
    dests = sorted({g.edges[e].v for e in g.out_edges.get(node, [])})

    # Find conflict groups
    src_conflicts = defaultdict(set)
    for i, s1 in enumerate(sources):
        for s2 in sources[i+1:]:
            for d1 in dests:
                if s1 == d1: continue
                for d2 in dests:
                    if s2 == d2: continue
                    if movements_conflict(s1, d1, s2, d2, ds.coords):
                        src_conflicts[s1].add(s2)
                        src_conflicts[s2].add(s1)
                        break
                else: continue
                break

    groups = []
    for src in sorted(sources, key=lambda s: signal_flows[node].get(s, 0), reverse=True):
        placed = False
        for grp in groups:
            if not any(s in src_conflicts.get(src, set()) for s in grp):
                grp.append(src); placed = True; break
        if not placed:
            groups.append([src])

    if len(groups) < 2:
        continue

    group_flows = [sum(signal_flows[node].get(s, 0) for s in grp) for grp in groups]
    total_flow = sum(group_flows)

    # With single phase green=120, cycle=123:
    # Conflicting sources waste capacity when they block each other
    # With 2 phases: each group gets dedicated time but less green
    # Net benefit = reduced conflict blocking - reduced throughput

    # Estimate: with 2 phases of proportional green:
    # Phase 1: green1 = round(117 * gf1 / total), Phase 2: similar
    # New cycle = green1 + green2 + 6 (two yellow gaps)
    # Throughput: each phase can use ALL lanes without conflict

    thru = signal_throughput.get(node, 0)
    total_attempts = blocks + thru
    block_rate = blocks / max(1, total_attempts)

    avg_wait = avg_waits.get(node, 0)
    total_wait = sum(signal_queue_time.get(node, [0]))

    # Detailed movement analysis
    mov_details = []
    for (s, d), cnt in sorted(movements[node].items(), key=lambda x: -x[1]):
        if cnt > 0:
            conflicting_with = []
            for (s2, d2), cnt2 in movements[node].items():
                if cnt2 > 0 and s != s2 and d != d2:
                    if movements_conflict(s, d, s2, d2, ds.coords):
                        conflicting_with.append(((s2, d2), cnt2))
            mov_details.append(((s, d), cnt, conflicting_with))

    candidates.append({
        'node': node,
        'blocks': blocks,
        'thru': thru,
        'block_rate': block_rate,
        'groups': groups,
        'group_flows': group_flows,
        'total_flow': total_flow,
        'avg_wait': avg_wait,
        'total_wait': total_wait,
        'mov_details': mov_details,
    })

print(f"\nFound {len(candidates)} signals with conflict groups >= 2 and significant blocks")
for c in candidates[:20]:
    node = c['node']
    print(f"\n  Node {node}: blocks={c['blocks']} thru={c['thru']} block_rate={c['block_rate']:.1%}")
    print(f"    Groups: {c['groups']}")
    print(f"    Group flows: {c['group_flows']}")
    print(f"    Avg wait: {c['avg_wait']:.1f}s, Total wait: {c['total_wait']}")
    print(f"    Key movements:")
    for (s, d), cnt, conflicts in c['mov_details'][:5]:
        conf_str = ", ".join(f"{s2}->{d2}({c2})" for (s2, d2), c2 in conflicts[:3])
        print(f"      {s}->{d}: {cnt} vehicles, conflicts: [{conf_str}]")

# ═══════════════════════════════════════════════════════════════
# 5. BPR congestion analysis: where is congestion highest?
# ═══════════════════════════════════════════════════════════════
print(f"\n\n{'='*60}")
print("EDGE CONGESTION ANALYSIS (flow vs capacity)")
print(f"{'='*60}")

edge_cong = []
for eid in range(len(g.edges)):
    flow = edge_flows.get(eid, 0)
    cap = g.capacity(eid)
    if flow > 0:
        ratio = flow / cap
        e = g.edges[eid]
        edge_cong.append((eid, e.u, e.v, flow, cap, ratio, e.length, e.lanes, g.fft(eid),
                         e.v in signal_set))

edge_cong.sort(key=lambda x: -x[5])
print(f"\nTop 30 most congested edges:")
print(f"{'eid':>5} {'u':>6} {'v':>6} {'flow':>5} {'cap':>4} {'ratio':>7} {'len':>5} {'ln':>3} {'fft':>4} {'sig':>4}")
for eid, u, v, flow, cap, ratio, length, lanes, fft, sig in edge_cong[:30]:
    print(f"{eid:5d} {u:6d} {v:6d} {flow:5d} {cap:4d} {ratio:7.1f} {length:5d} {lanes:3d} {fft:4d} {'Y' if sig else ''}")

# ═══════════════════════════════════════════════════════════════
# 6. Green time analysis: what if we used shorter green?
# ═══════════════════════════════════════════════════════════════
print(f"\n\n{'='*60}")
print("GREEN TIME SENSITIVITY ANALYSIS")
print(f"{'='*60}")
print("Current: all signals green=120 cycle=123")
print("With green=120: 97.6% of cycle is green (120/123)")
print("With green=60: 95.2% of cycle is green (60/63)")
print("With green=30: 90.9% of cycle is green (30/33)")
print("With green=5: 62.5% of cycle is green (5/8)")
print()
print("Key insight: reducing green barely affects throughput for single-phase,")
print("but it DOES affect offset alignment (shorter cycle = more frequent green windows)")
print()

# For 2-phase splits, the math changes:
# 2 phases with green_a + green_b, cycle = green_a + green_b + 6
# If green_a=60, green_b=57: cycle=123, same as before but each group gets ~50% time
# If green_a=90, green_b=27: cycle=123, proportional to flow

# ═══════════════════════════════════════════════════════════════
# 7. Arrival time analysis: when do delays accumulate?
# ═══════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("DELAY ACCUMULATION BY TIME")
print(f"{'='*60}")

delays_by_dep = defaultdict(list)
for v in sim.vehicles:
    if v.state == 3:  # ARRIVED
        d = max(0, (v.arrival_time - v.departure) - v.fft_total)
        bucket = (v.departure // 900) * 900  # 15-min buckets
        delays_by_dep[bucket].append(d)
    else:
        d = max(0, 14400 - v.departure)
        bucket = (v.departure // 900) * 900
        delays_by_dep[bucket].append(d)

print(f"{'bucket':>8} {'n':>5} {'avg_delay':>10} {'total':>10} {'stuck':>5}")
total_delay_accum = 0
for b in sorted(delays_by_dep.keys()):
    ds_list = delays_by_dep[b]
    total = sum(ds_list)
    total_delay_accum += total
    n_stuck = sum(1 for d in ds_list if d > 1000)
    label = " [CLOSURE]" if CLOSURE_START <= b < CLOSURE_END else ""
    print(f"  {b:6d} {len(ds_list):5d} {total/len(ds_list):10.1f} {total:10d} {n_stuck:5d}{label}")

print(f"\nTotal local delay: {total_delay_accum}")
