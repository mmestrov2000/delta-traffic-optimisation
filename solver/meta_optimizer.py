#!/usr/bin/env python3
"""
Advanced metaheuristic optimizer for Delta 2026 Task D.

Techniques implemented:
  1. Analytical Offset Optimization  – exact min-wait offsets from arrival distributions
  2. Simulated Annealing (SA)        – adaptive temperature, escapes local minima
  3. Large Neighbourhood Search (LNS)– destroy-repair with multiple repair modes
  4. Green Wave Propagation          – corridor-based offset coordination
  5. Population Crossover            – breed from elite solution pool
  6. Phase Structure Search          – split / merge / reorder phases
  7. Iterated Local Search (ILS)     – perturbation + local descent loops
  8. Variable Neighbourhood Search   – systematic neighbourhood switching
  9. Adaptive Bandit                 – allocates budget to best-performing strategies

Usage:
  cd /home/mmestrov/Desktop/Delta
  python -m solver.meta_optimizer
  python -m solver.meta_optimizer --start solutions/best.txt --out solutions/best.txt
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.conflict import ConflictTables
from src.io_utils import (
    Dataset, Phase, SignalConfig, Solution,
    load_all, parse_solution, write_solution,
)
from src.router import Router
from src.simulator import Simulator
from src.validator import validate

CLOSURE_START = 1800
CLOSURE_END = 10000
SIM_DURATION = 14400


# ─────────────────────────────────────────────────────────────────────────────
# Precomputation
# ─────────────────────────────────────────────────────────────────────────────

def compute_all_routes(ds: Dataset) -> List[Optional[List[int]]]:
    """Compute routes for all vehicles using same logic as simulator."""
    router = Router(ds)
    routes: List[Optional[List[int]]] = []
    for trip in ds.trips.trips:
        in_window = CLOSURE_START <= trip.departure < CLOSURE_END
        if in_window:
            route = router._dijkstra(trip.origin, trip.dest, exclude_closed=True)
            if route is None:
                route = router.route(trip.origin, trip.dest, trip.departure)
        else:
            route = router.route(trip.origin, trip.dest, trip.departure)
        routes.append(route)
    return routes


def compute_signal_flows(
    ds: Dataset, routes: List[Optional[List[int]]]
) -> Dict[int, Dict[int, int]]:
    """vehicles[signal_node][source_node] = count."""
    signal_set = set(ds.lights.nodes)
    flows: Dict[int, Dict[int, int]] = {n: {} for n in ds.lights.nodes}
    for route in routes:
        if not route:
            continue
        for eid in route:
            e = ds.graph.edges[eid]
            if e.v in signal_set:
                flows[e.v][e.u] = flows[e.v].get(e.u, 0) + 1
    return flows


def compute_ff_arrivals(
    ds: Dataset,
    routes: List[Optional[List[int]]],
) -> Dict[int, List[int]]:
    """
    Free-flow estimated arrival times at each signal.
    Returns sorted lists: arrivals[signal_node] = [t1, t2, ...].
    """
    signal_set = set(ds.lights.nodes)
    arrivals: Dict[int, List[int]] = {n: [] for n in ds.lights.nodes}
    for i, trip in enumerate(ds.trips.trips):
        route = routes[i]
        if not route:
            continue
        t = trip.departure
        for eid in route:
            e = ds.graph.edges[eid]
            t += ds.graph.fft(eid)
            if e.v in signal_set:
                arrivals[e.v].append(t)
    for n in arrivals:
        arrivals[n].sort()
    return arrivals


def optimal_offset_for_arrivals(
    arrival_times: List[int], cycle: int, green: int
) -> int:
    """
    Find offset in [0, cycle) that minimises total wait.

    For each vehicle arriving at time a, with signal offset o:
      phase_pos = (a - o) % cycle
      wait = 0           if phase_pos < green   (in green window)
      wait = cycle - phase_pos  otherwise         (yellow / red)

    We want o* = argmin_o sum_i wait_i(o).

    Algorithm: try every candidate offset that aligns the green start with
    some arrival (O(n * cycle/n) = O(cycle) dominant per signal).
    """
    if not arrival_times:
        return 0

    positions = [t % cycle for t in arrival_times]

    # Brute-force over all cycle offsets (cycle ~ 123 → very fast)
    best_wait = float("inf")
    best_off = 0
    for o in range(cycle):
        total = 0
        for p in positions:
            pp = (p - o) % cycle
            if pp >= green:
                total += cycle - pp
        if total < best_wait:
            best_wait = total
            best_off = o
    return best_off


# ─────────────────────────────────────────────────────────────────────────────
# Instrumented simulator — records actual signal arrival times
# ─────────────────────────────────────────────────────────────────────────────

class InstrumentedSimulator(Simulator):
    """Simulator that records when vehicles arrive at signalised nodes."""

    def __init__(self, ds: Dataset, solution: Solution) -> None:
        super().__init__(ds, solution)
        self.signal_arrivals: Dict[int, List[int]] = {
            n: [] for n in ds.lights.nodes
        }

    def _enqueue(self, v, node: int, source: int) -> None:  # type: ignore[override]
        super()._enqueue(v, node, source)
        if node in self.signal_arrivals:
            self.signal_arrivals[node].append(self.t)


# ─────────────────────────────────────────────────────────────────────────────
# Phase design helpers (same as optimizer.py but local)
# ─────────────────────────────────────────────────────────────────────────────

def _get_sources(ds: Dataset, node: int) -> List[int]:
    return sorted({ds.graph.edges[e].u for e in ds.graph.in_edges.get(node, [])})


def _build_conflict_adj(
    ds: Dataset, ct: ConflictTables, node: int, sources: List[int]
) -> Dict[int, Set[int]]:
    g = ds.graph
    dests = sorted({g.edges[e].v for e in g.out_edges.get(node, [])})
    cmap = ct.conflict.get(node, {})
    adj: Dict[int, Set[int]] = {s: set() for s in sources}
    for i, s1 in enumerate(sources):
        for s2 in sources[i + 1:]:
            found = False
            for d1 in dests:
                if found:
                    break
                if s1 == d1:
                    continue
                for d2 in dests:
                    if s2 == d2 or d1 == d2:
                        continue
                    if (s2, d2) in cmap.get((s1, d1), set()):
                        found = True
                        break
            if found:
                adj[s1].add(s2)
                adj[s2].add(s1)
    return adj


def _greedy_color(sources: List[int], adj: Dict[int, Set[int]]) -> List[List[int]]:
    ordered = sorted(sources, key=lambda s: len(adj.get(s, set())), reverse=True)
    groups: List[List[int]] = []
    for src in ordered:
        placed = False
        for grp in groups:
            if not any(m in adj.get(src, set()) for m in grp):
                grp.append(src)
                placed = True
                break
        if not placed:
            groups.append([src])
    return groups


def _alloc_greens(
    groups: List[List[int]],
    flows: Dict[int, int],
    target_cycle: int,
    min_g: int = 5,
    max_g: int = 120,
) -> List[int]:
    P = len(groups)
    available = max(P * min_g, target_cycle - P * 3)
    demands = [max(1, sum(flows.get(s, 0) for s in grp)) for grp in groups]
    total_d = sum(demands)
    greens = [
        max(min_g, min(max_g, round(available * d / total_d))) for d in demands
    ]
    diff = available - sum(greens)
    if diff != 0:
        idx = greens.index(max(greens))
        greens[idx] = max(min_g, min(max_g, greens[idx] + diff))
    return greens


# ─────────────────────────────────────────────────────────────────────────────
# Main Optimizer
# ─────────────────────────────────────────────────────────────────────────────

class MetaOptimizer:
    """Anytime metaheuristic optimizer — always keeps a valid best solution."""

    # ── Setup ─────────────────────────────────────────────────────────────────

    def __init__(
        self,
        ds: Dataset,
        initial: Solution,
        out_path: str,
        verbose: bool = True,
    ) -> None:
        self.ds = ds
        self.g = ds.graph
        self.ct = ConflictTables(ds)
        self.out_path = out_path
        self.verbose = verbose
        self.n_eval = 0
        self.t_start = time.time()

        # ── Precomputation ─────────────────────────────────────────────────
        print("Computing vehicle routes ...")
        t0 = time.time()
        self.routes = compute_all_routes(ds)
        print(f"  done ({time.time()-t0:.1f}s)")

        print("Computing signal flows ...")
        t0 = time.time()
        self.flows = compute_signal_flows(ds, self.routes)
        self.total_flow = {n: sum(v.values()) for n, v in self.flows.items()}
        # Signals ranked by decreasing load
        self.signal_rank: List[int] = sorted(
            ds.lights.nodes, key=lambda n: self.total_flow.get(n, 0), reverse=True
        )
        print(f"  done ({time.time()-t0:.1f}s)  "
              f"total crossings={sum(self.total_flow.values())}")

        print("Computing free-flow arrival distributions ...")
        t0 = time.time()
        self.ff_arrivals = compute_ff_arrivals(ds, self.routes)
        print(f"  done ({time.time()-t0:.1f}s)")

        # Actual arrival distributions (updated after each instrumented run)
        self.actual_arrivals: Dict[int, List[int]] = {}

        # ── Conflict structures ────────────────────────────────────────────
        self.conflict_adj: Dict[int, Dict[int, Set[int]]] = {}
        self.split_candidates: List[int] = []
        for node in ds.lights.nodes:
            sources = _get_sources(ds, node)
            if len(sources) > 1:
                adj = _build_conflict_adj(ds, self.ct, node, sources)
                if any(adj[s] for s in sources):
                    self.conflict_adj[node] = adj
                    if self.total_flow.get(node, 0) >= 20:
                        self.split_candidates.append(node)
        self.split_candidates.sort(
            key=lambda n: self.total_flow.get(n, 0), reverse=True
        )
        print(f"  signals with conflicts and load≥20: {len(self.split_candidates)}")

        # ── Signal neighbour graph (for corridor detection) ─────────────────
        signal_set = set(ds.lights.nodes)
        # up_edge[upstream][downstream] = (flow, free-flow-travel-time)
        self.up_edge: Dict[int, Dict[int, Tuple[int, int]]] = defaultdict(dict)
        for node in ds.lights.nodes:
            for eid in self.g.in_edges.get(node, []):
                e = self.g.edges[eid]
                if e.u in signal_set:
                    flow = self.flows.get(node, {}).get(e.u, 0)
                    existing = self.up_edge[e.u].get(node)
                    if existing is None or existing[0] < flow:
                        self.up_edge[e.u][node] = (flow, self.g.fft(eid))

        # ── Strategy tracking (bandit) ─────────────────────────────────────
        self.stats: Dict[str, Dict] = defaultdict(
            lambda: {"runs": 0, "improvements": 0, "total_gain": 0, "last_improvement": 0}
        )

        # ── Population (elite solutions) ───────────────────────────────────
        self.population: List[Tuple[int, Solution]] = []
        MAX_POP = 10

        # ── Best solution ──────────────────────────────────────────────────
        self.best_score = int(1e18)
        self.best_solution = copy.deepcopy(initial)

        print("Evaluating initial solution ...")
        score = self._eval_raw(initial, "initial")
        self._accept_new_best(initial, score)

    # ── Core eval helpers ──────────────────────────────────────────────────

    def _eval_raw(self, sol: Solution, label: str = "") -> int:
        """Run simulator and return score. Always updates n_eval."""
        t0 = time.time()
        sim = Simulator(self.ds, sol)
        score = sim.run()
        dt = time.time() - t0
        self.n_eval += 1
        elapsed = time.time() - self.t_start
        marker = "  *** NEW BEST ***" if score < self.best_score else ""
        if self.verbose:
            print(
                f"[#{self.n_eval:4d} {elapsed:6.0f}s] {label:<55s} "
                f"score={score:>10,d}{marker}  ({dt:.1f}s)"
            )
        return score

    def _eval_instrumented(self, sol: Solution, label: str = "") -> Tuple[int, Dict[int, List[int]]]:
        """Run instrumented simulator and return (score, actual_arrivals)."""
        t0 = time.time()
        sim = InstrumentedSimulator(self.ds, sol)
        score = sim.run()
        dt = time.time() - t0
        self.n_eval += 1
        elapsed = time.time() - self.t_start
        marker = "  *** NEW BEST ***" if score < self.best_score else ""
        if self.verbose:
            print(
                f"[#{self.n_eval:4d} {elapsed:6.0f}s] {label:<55s} "
                f"score={score:>10,d}{marker}  ({dt:.1f}s) [instrumented]"
            )
        return score, sim.signal_arrivals

    def _try(self, sol: Solution, label: str, strategy: str = "misc") -> Tuple[bool, int]:
        """Validate → eval → update best if improvement. Returns (improved, gain)."""
        try:
            validate(sol, self.ds)
        except Exception as exc:
            if self.verbose:
                print(f"  [INVALID] {label}: {exc}")
            return False, 0

        old_best = self.best_score
        score = self._eval_raw(sol, label)
        gain = old_best - score

        self.stats[strategy]["runs"] += 1
        if gain > 0:
            self.stats[strategy]["improvements"] += 1
            self.stats[strategy]["total_gain"] += gain
            self.stats[strategy]["last_improvement"] = self.n_eval

        if score < self.best_score:
            self._accept_new_best(sol, score)
            return True, gain
        return False, gain

    def _accept_new_best(self, sol: Solution, score: int) -> None:
        self.best_score = score
        self.best_solution = copy.deepcopy(sol)
        self._save()
        self._update_population(sol, score)

    def _save(self) -> None:
        write_solution(self.out_path, self.best_solution)
        if self.verbose:
            print(f"  -> saved {self.out_path}  (best={self.best_score:,})")

    def _update_population(self, sol: Solution, score: int) -> None:
        MAX_POP = 10
        self.population.append((score, copy.deepcopy(sol)))
        self.population.sort(key=lambda x: x[0])
        if len(self.population) > MAX_POP:
            self.population = self.population[:MAX_POP]

    # ── Analytical offset helpers ──────────────────────────────────────────

    def _arrivals_for(self, node: int) -> List[int]:
        """Return actual arrivals if available, otherwise free-flow estimate."""
        if node in self.actual_arrivals and self.actual_arrivals[node]:
            return self.actual_arrivals[node]
        return self.ff_arrivals.get(node, [])

    def _optimal_offset(self, node: int, cycle: int, green: int) -> int:
        arrivals = self._arrivals_for(node)
        return optimal_offset_for_arrivals(arrivals, cycle, green)

    # ── Strategy 1: Analytical Offset Optimisation ─────────────────────────

    def analytical_offset_all(self, nodes: Optional[List[int]] = None,
                               label: str = "analytical-all") -> Tuple[bool, Solution]:
        """
        Set every signal's offset to analytically minimise expected wait
        given current arrival distribution (free-flow or actual from last sim).
        """
        if nodes is None:
            nodes = list(self.ds.lights.nodes)
        sol = copy.deepcopy(self.best_solution)
        changed = 0
        for node in nodes:
            cfg = sol.signals.get(node)
            if cfg is None:
                continue
            cycle = cfg.cycle
            green_total = sum(p.green for p in cfg.phases)
            opt = self._optimal_offset(node, cycle, min(green_total, 120))
            if opt != cfg.offset:
                sol.signals[node] = SignalConfig(node=node, offset=opt, phases=cfg.phases)
                changed += 1
        if self.verbose:
            print(f"  [analytical] changed {changed}/{len(nodes)} offsets")
        improved, gain = self._try(sol, label, strategy="analytical")
        return improved, sol

    def analytical_offset_subset(self, k: int = 50) -> bool:
        """Analytically optimise a random subset of k high-load signals."""
        weights = [self.total_flow.get(n, 1) + 1 for n in self.ds.lights.nodes]
        total_w = sum(weights)
        probs = [w / total_w for w in weights]
        nodes = list({random.choices(self.ds.lights.nodes, weights=probs)[0]
                      for _ in range(k)})
        improved, _ = self.analytical_offset_all(
            nodes=nodes, label=f"analytical-subset({k})"
        )
        return improved

    # ── Strategy 2: Per-signal exhaustive offset sweep ─────────────────────

    def per_signal_sweep(self, node: int, steps: int = 12) -> bool:
        """Try `steps` equally-spaced offsets for one signal; keep best."""
        cfg = self.best_solution.signals.get(node)
        if cfg is None:
            return False
        cycle = cfg.cycle
        improved = False
        for o in range(0, cycle, max(1, cycle // steps)):
            sol = copy.deepcopy(self.best_solution)
            sol.signals[node] = SignalConfig(node=node, offset=o, phases=cfg.phases)
            ok, _ = self._try(sol, f"sweep node={node} off={o}", strategy="sweep")
            if ok:
                improved = True
        return improved

    def sweep_top_signals(self, top_k: int = 30, steps: int = 12) -> None:
        """Exhaustive offset sweep for the busiest signals."""
        print(f"\n=== Per-signal offset sweep (top {top_k}) ===")
        for node in self.signal_rank[:top_k]:
            self.per_signal_sweep(node, steps=steps)

    # ── Strategy 3: Green Wave Propagation ────────────────────────────────

    def green_wave_propagation(self, seeds: Optional[List[int]] = None,
                                n_seeds: int = 20) -> bool:
        """
        Propagate offsets from high-load seed signals downstream,
        aligning green phases with vehicle travel time.
        """
        if seeds is None:
            seeds = self.signal_rank[:n_seeds]

        sol = copy.deepcopy(self.best_solution)
        changed: Set[int] = set()

        for seed in seeds:
            if seed not in sol.signals:
                continue
            visited: Set[int] = {seed}
            queue = [seed]
            while queue:
                node = queue.pop(0)
                cfg_up = sol.signals.get(node)
                if cfg_up is None:
                    continue
                for downstream, (flow, travel) in self.up_edge.get(node, {}).items():
                    if downstream in visited or flow == 0:
                        continue
                    visited.add(downstream)
                    cfg_dn = sol.signals.get(downstream)
                    if cfg_dn is None:
                        continue
                    ideal = (cfg_up.offset + travel) % cfg_dn.cycle
                    sol.signals[downstream] = SignalConfig(
                        node=downstream, offset=ideal, phases=cfg_dn.phases
                    )
                    changed.add(downstream)
                    queue.append(downstream)

        if self.verbose:
            print(f"  [green-wave] propagated to {len(changed)} signals")
        improved, _ = self._try(sol, f"green-wave(seeds={n_seeds})", strategy="green_wave")
        return improved

    # ── Strategy 4: Simulated Annealing ───────────────────────────────────

    def simulated_annealing(
        self,
        max_iter: int = 200,
        T_start: Optional[float] = None,
        T_end: float = 0.5,
        alpha: float = 0.985,
        max_reheat: int = 3,
    ) -> None:
        """
        SA on signal offsets with adaptive temperature and multi-signal moves.
        """
        if T_start is None:
            T_start = max(200.0, self.best_score * 0.015)
        print(f"\n=== Simulated Annealing (T={T_start:.0f}→{T_end} α={alpha}) ===")

        current_sol = copy.deepcopy(self.best_solution)
        current_score = self.best_score
        T = T_start
        n_accept = n_reject = n_reheat = 0

        for iteration in range(1, max_iter + 1):
            # ── Choose move size based on temperature ───────────────────
            hot = T > T_start * 0.5
            warm = T > T_start * 0.1
            if hot:
                k = random.choice([10, 20, 40, 60])
            elif warm:
                k = random.choice([3, 5, 10, 20])
            else:
                k = random.choice([1, 1, 2, 3, 5])

            # ── Generate neighbour ──────────────────────────────────────
            neighbour = copy.deepcopy(current_sol)

            # Bias selection towards high-flow signals
            weights = [self.total_flow.get(n, 1) + 1 for n in self.ds.lights.nodes]
            selected = random.choices(self.ds.lights.nodes, weights=weights, k=k)

            move_type = random.random()
            for node in selected:
                cfg = neighbour.signals.get(node)
                if cfg is None:
                    continue
                cycle = cfg.cycle
                green = cfg.phases[0].green if cfg.phases else 120

                if move_type < 0.35:
                    # Random offset
                    new_off = random.randint(0, cycle - 1)
                elif move_type < 0.60:
                    # Small perturbation around current
                    max_delta = max(1, cycle // 6)
                    delta = random.randint(-max_delta, max_delta)
                    new_off = (cfg.offset + delta) % cycle
                elif move_type < 0.80:
                    # Analytical optimal (from arrival distribution)
                    new_off = self._optimal_offset(node, cycle, green)
                else:
                    # Green-wave alignment with busiest upstream
                    new_off = cfg.offset
                    best_flow = 0
                    for eid in self.g.in_edges.get(node, []):
                        e = self.g.edges[eid]
                        if e.u in self.best_solution.signals:
                            fl = self.flows.get(node, {}).get(e.u, 0)
                            if fl > best_flow:
                                best_flow = fl
                                up_off = neighbour.signals[e.u].offset
                                new_off = (up_off + self.g.fft(eid)) % cycle

                neighbour.signals[node] = SignalConfig(
                    node=node, offset=new_off, phases=cfg.phases
                )

            # ── Evaluate ────────────────────────────────────────────────
            try:
                validate(neighbour, self.ds)
            except Exception:
                continue

            score = self._eval_raw(
                neighbour, f"SA iter={iteration}/{max_iter} T={T:.1f} k={k}"
            )
            self.stats["sa"]["runs"] += 1

            delta = score - current_score
            if delta < 0:
                current_sol, current_score = neighbour, score
                n_accept += 1
                if score < self.best_score:
                    self._accept_new_best(neighbour, score)
                    self.stats["sa"]["improvements"] += 1
                    self.stats["sa"]["total_gain"] += -delta
                    self.stats["sa"]["last_improvement"] = self.n_eval
            elif delta == 0:
                current_sol, current_score = neighbour, score
            else:
                prob = math.exp(-delta / max(T, 1e-9))
                if random.random() < prob:
                    current_sol, current_score = neighbour, score
                    n_accept += 1
                else:
                    n_reject += 1

            T *= alpha

            # ── Periodic status & adaptive reheat ──────────────────────
            if iteration % 25 == 0:
                total = n_accept + n_reject
                rate = n_accept / total if total > 0 else 0.0
                if self.verbose:
                    print(
                        f"  SA [{iteration}/{max_iter}] T={T:.2f}  "
                        f"accept={rate:.1%}  current={current_score:,}  best={self.best_score:,}"
                    )
                if rate < 0.04 and n_reheat < max_reheat:
                    T = T_start * (0.5 ** n_reheat)
                    n_reheat += 1
                    current_sol = copy.deepcopy(self.best_solution)
                    current_score = self.best_score
                    n_accept = n_reject = 0
                    print(f"  SA: reheated to T={T:.1f}")

            if T < T_end:
                break

        print(f"  SA done. best={self.best_score:,}")

    # ── Strategy 5: Large Neighbourhood Search ─────────────────────────────

    def lns(self, n_destroy: int = 30, n_iter: int = 6) -> None:
        """
        Destroy (reset) k signals, repair with one of several heuristics,
        then evaluate the full solution.
        """
        print(f"\n=== LNS (destroy={n_destroy}, iters={n_iter}) ===")
        repair_modes = ["analytical", "random", "zero", "wave", "population"]
        signal_list = list(self.ds.lights.nodes)

        for it in range(n_iter):
            sol = copy.deepcopy(self.best_solution)

            # Destroy: bias towards high-load signals
            weights = [self.total_flow.get(n, 1) + 1 for n in signal_list]
            destroyed = set(random.choices(signal_list, weights=weights, k=n_destroy))

            mode = random.choice(repair_modes)
            for node in destroyed:
                cfg = sol.signals.get(node)
                if cfg is None:
                    continue
                cycle = cfg.cycle
                green = cfg.phases[0].green if cfg.phases else 120

                if mode == "analytical":
                    new_off = self._optimal_offset(node, cycle, green)
                elif mode == "random":
                    new_off = random.randint(0, cycle - 1)
                elif mode == "zero":
                    new_off = 0
                elif mode == "wave":
                    new_off = cfg.offset
                    best_fl = 0
                    for eid in self.g.in_edges.get(node, []):
                        e = self.g.edges[eid]
                        if e.u in sol.signals:
                            fl = self.flows.get(node, {}).get(e.u, 0)
                            if fl > best_fl:
                                best_fl = fl
                                new_off = (sol.signals[e.u].offset + self.g.fft(eid)) % cycle
                else:  # population
                    if self.population:
                        _, donor = random.choice(self.population)
                        donor_cfg = donor.signals.get(node)
                        new_off = donor_cfg.offset if donor_cfg else random.randint(0, cycle - 1)
                    else:
                        new_off = random.randint(0, cycle - 1)

                sol.signals[node] = SignalConfig(node=node, offset=new_off, phases=cfg.phases)

            self._try(sol, f"LNS iter={it+1} destroy={n_destroy} mode={mode}", strategy="lns")

    # ── Strategy 6: Population Crossover ──────────────────────────────────

    def population_crossover(self, n_offspring: int = 5) -> None:
        """Breed offspring from elite population via uniform crossover."""
        if len(self.population) < 2:
            return
        print(f"\n=== Population Crossover (pool={len(self.population)}) ===")

        for i in range(n_offspring):
            p1_score, p1 = self.population[0]  # always include best
            p2_idx = random.randint(1, len(self.population) - 1)
            p2_score, p2 = self.population[p2_idx]

            offspring = copy.deepcopy(p1)
            # Better parent contributes more (biased coin)
            if p1_score <= p2_score:
                p1_bias = 0.65
            else:
                p1_bias = 0.35

            for node in self.ds.lights.nodes:
                if random.random() > p1_bias and node in p2.signals:
                    cfg_p2 = p2.signals[node]
                    cfg_off = offspring.signals.get(node)
                    if cfg_off and cfg_p2.cycle == cfg_off.cycle:
                        offspring.signals[node] = SignalConfig(
                            node=node, offset=cfg_p2.offset, phases=cfg_off.phases
                        )

            self._try(offspring, f"crossover offspring={i+1}", strategy="crossover")

    # ── Strategy 7: Phase Structure Search ────────────────────────────────

    def phase_structure_search(self, top_k: int = 15) -> None:
        """
        Try 2-phase conflict-aware splits for the busiest signals with conflicts.
        Also try merging back to 1 phase for any already-split signals.
        """
        print(f"\n=== Phase Structure Search (top {top_k}) ===")

        # ── Try 2-phase splits ────────────────────────────────────────
        for node in self.split_candidates[:top_k]:
            sources = _get_sources(self.ds, node)
            node_flows = self.flows.get(node, {})
            adj = self.conflict_adj.get(node, {})
            groups = _greedy_color(sources, adj)
            if len(groups) < 2:
                continue

            for target_cycle in [60, 90, 123, 150]:
                greens = _alloc_greens(groups, node_flows, target_cycle, min_g=5)
                if not all(5 <= g <= 120 for g in greens):
                    continue
                phases = [Phase(green=g, sources=sorted(grp))
                          for g, grp in zip(greens, groups)]
                cycle = sum(greens) + 3 * len(groups)
                opt_off = self._optimal_offset(node, cycle, greens[0])

                sol = copy.deepcopy(self.best_solution)
                sol.signals[node] = SignalConfig(node=node, offset=opt_off, phases=phases)
                self._try(
                    sol,
                    f"phase-split node={node} P={len(groups)} cycle={cycle}",
                    strategy="phase_split",
                )

        # ── Try merging any multi-phase signals back to 1 phase ────────
        for node in self.ds.lights.nodes:
            cfg = self.best_solution.signals.get(node)
            if cfg is None or len(cfg.phases) <= 1:
                continue
            all_src: List[int] = []
            for ph in cfg.phases:
                all_src.extend(ph.sources)
            sol = copy.deepcopy(self.best_solution)
            cycle = 123
            opt_off = self._optimal_offset(node, cycle, 120)
            sol.signals[node] = SignalConfig(
                node=node, offset=opt_off,
                phases=[Phase(green=120, sources=sorted(all_src))]
            )
            self._try(sol, f"phase-merge node={node}", strategy="phase_merge")

    # ── Strategy 8: Iterated Local Search ─────────────────────────────────

    def iterated_local_search(self, n_iter: int = 8, k_perturb: int = 10) -> None:
        """
        ILS: strong perturbation of k signals → analytical local descent → evaluate.
        """
        print(f"\n=== ILS (n_iter={n_iter}, k={k_perturb}) ===")
        for i in range(n_iter):
            sol = copy.deepcopy(self.best_solution)

            # Perturbation
            weights = [self.total_flow.get(n, 1) + 1 for n in self.ds.lights.nodes]
            perturbed = set(random.choices(
                self.ds.lights.nodes, weights=weights, k=k_perturb
            ))
            for node in perturbed:
                cfg = sol.signals.get(node)
                if cfg is None:
                    continue
                cycle = cfg.cycle
                mode = random.choice(["random", "analytical", "big_delta"])
                if mode == "random":
                    new_off = random.randint(0, cycle - 1)
                elif mode == "analytical":
                    new_off = self._optimal_offset(node, cycle,
                                                    cfg.phases[0].green if cfg.phases else 120)
                else:
                    delta = random.randint(cycle // 4, cycle // 2)
                    if random.random() < 0.5:
                        delta = -delta
                    new_off = (cfg.offset + delta) % cycle
                sol.signals[node] = SignalConfig(node=node, offset=new_off, phases=cfg.phases)

            # Local descent: analytically fix top signals
            for node in self.signal_rank[:30]:
                cfg = sol.signals.get(node)
                if cfg is None:
                    continue
                cycle = cfg.cycle
                green = cfg.phases[0].green if cfg.phases else 120
                opt = self._optimal_offset(node, cycle, green)
                sol.signals[node] = SignalConfig(node=node, offset=opt, phases=cfg.phases)

            self._try(sol, f"ILS iter={i+1} k={k_perturb}", strategy="ils")

    # ── Strategy 9: Variable Neighbourhood Search ──────────────────────────

    def vns(self, max_fails: int = 6) -> None:
        """
        VNS: cycle through neighbourhoods of increasing size until local optimum,
        then restart from best.
        """
        print(f"\n=== VNS ===")
        neighbourhoods = [1, 3, 5, 10, 20, 50]
        k_idx = 0
        fails = 0

        while fails < max_fails and k_idx < len(neighbourhoods):
            k = neighbourhoods[k_idx]
            sol = copy.deepcopy(self.best_solution)

            weights = [self.total_flow.get(n, 1) + 1 for n in self.ds.lights.nodes]
            selected = random.choices(self.ds.lights.nodes, weights=weights, k=k)
            for node in selected:
                cfg = sol.signals.get(node)
                if cfg is None:
                    continue
                cycle = cfg.cycle
                new_off = self._optimal_offset(
                    node, cycle, cfg.phases[0].green if cfg.phases else 120
                )
                sol.signals[node] = SignalConfig(node=node, offset=new_off, phases=cfg.phases)

            improved, _ = self._try(sol, f"VNS k={k}", strategy="vns")
            if improved:
                k_idx = 0  # restart from smallest neighbourhood
                fails = 0
            else:
                k_idx += 1
                fails += 1
                if k_idx >= len(neighbourhoods):
                    k_idx = 0

    # ── Strategy 10: Corridor Sweep ───────────────────────────────────────

    def corridor_sweep(self, n_corridors: int = 20) -> None:
        """
        Find main traffic corridors (sequences of signals) and sweep their
        joint offset with different base offsets and propagation speeds.
        """
        print(f"\n=== Corridor Sweep ===")

        # Build corridors via greedy longest-path on signal flow graph
        corridors: List[List[int]] = []
        used: Set[Tuple[int, int]] = set()

        # Collect all signal→signal edges sorted by flow
        all_edges = []
        for u, downs in self.up_edge.items():
            for v, (fl, tt) in downs.items():
                all_edges.append((fl, u, v, tt))
        all_edges.sort(reverse=True)

        for fl, u, v, _ in all_edges:
            if len(corridors) >= n_corridors * 3:
                break
            if (u, v) in used:
                continue
            # Extend corridor from u backwards and v forwards
            corridor = [u, v]
            used.add((u, v))

            # Extend forward
            cur = v
            for _ in range(8):
                best_next = None
                best_fl2 = 0
                for vv, (fl2, _) in self.up_edge.get(cur, {}).items():
                    if (cur, vv) not in used and fl2 > best_fl2:
                        best_next, best_fl2 = vv, fl2
                if best_next is None or best_fl2 < fl * 0.2:
                    break
                corridor.append(best_next)
                used.add((cur, best_next))
                cur = best_next

            if len(corridor) >= 3:
                corridors.append(corridor)

        if not corridors:
            print("  No corridors found.")
            return

        print(f"  Found {len(corridors)} corridors")

        for corridor in corridors[:n_corridors]:
            first = corridor[0]
            cfg_first = self.best_solution.signals.get(first)
            if cfg_first is None:
                continue
            cycle_first = cfg_first.cycle

            for base_off in range(0, cycle_first, max(1, cycle_first // 8)):
                sol = copy.deepcopy(self.best_solution)
                sol.signals[first] = SignalConfig(
                    node=first, offset=base_off, phases=cfg_first.phases
                )
                prev_off = base_off
                prev_node = first

                valid = True
                for node in corridor[1:]:
                    cfg = sol.signals.get(node)
                    if cfg is None:
                        valid = False
                        break
                    # Travel time from prev_node to node
                    eid = self.g.edge_index.get((prev_node, node))
                    travel = self.g.fft(eid) if eid is not None else 10
                    ideal = (prev_off + travel) % cfg.cycle
                    sol.signals[node] = SignalConfig(
                        node=node, offset=ideal, phases=cfg.phases
                    )
                    prev_off = ideal
                    prev_node = node

                if valid:
                    self._try(
                        sol,
                        f"corridor len={len(corridor)} base={base_off}",
                        strategy="corridor",
                    )

    # ── Adaptive Bandit ────────────────────────────────────────────────────

    def _ucb1_score(self, strategy: str, total_runs: int) -> float:
        s = self.stats[strategy]
        if s["runs"] == 0:
            return float("inf")
        exploit = s["improvements"] / s["runs"]
        explore = math.sqrt(2 * math.log(max(total_runs, 1)) / s["runs"])
        return exploit + 0.5 * explore

    def _choose_strategy(self, candidates: List[str]) -> str:
        total_runs = sum(self.stats[s]["runs"] for s in candidates)
        scores = {s: self._ucb1_score(s, total_runs) for s in candidates}
        return max(candidates, key=lambda s: scores[s])

    def _print_stats(self) -> None:
        print(f"\n  Strategy stats (best={self.best_score:,}  evals={self.n_eval}  "
              f"elapsed={time.time()-self.t_start:.0f}s):")
        for s in sorted(self.stats):
            d = self.stats[s]
            if d["runs"] == 0:
                continue
            rate = d["improvements"] / d["runs"]
            print(f"    {s:<15s} runs={d['runs']:4d}  improve={d['improvements']:3d}  "
                  f"rate={rate:.1%}  gain={d['total_gain']:,}")

    # ── Main loop ─────────────────────────────────────────────────────────

    def run(self) -> None:
        """
        Anytime optimisation loop.
        Phase 1: Systematic initialisation with multiple strategies.
        Phase 2: Adaptive continuous search guided by bandit.
        """
        print(f"\n{'='*60}")
        print(f"Initial best: {self.best_score:,}")
        print("Press Ctrl+C to stop.")
        print(f"{'='*60}\n")

        # ──────────────────────────────────────────────────────────────────
        # Phase 1 – Systematic initialisation
        # ──────────────────────────────────────────────────────────────────

        # 1a. Analytical offsets from free-flow distributions
        print("=== Phase 1a: Analytical offset initialization ===")
        improved, sol_analytical = self.analytical_offset_all(label="analytical-all-fflow")

        # 1b. Run instrumented sim to get actual arrivals, then re-optimize
        print("\n=== Phase 1b: Instrumented run → actual arrival distributions ===")
        score_instr, actual_arr = self._eval_instrumented(
            self.best_solution, "instrumented-baseline"
        )
        if score_instr < self.best_score:
            self._accept_new_best(self.best_solution, score_instr)
        # Merge actual arrivals (use actual if we have enough data)
        for node, arr in actual_arr.items():
            if len(arr) >= 3:
                self.actual_arrivals[node] = sorted(arr)

        # Re-run analytical with actual arrivals
        self.analytical_offset_all(label="analytical-all-actual")

        # 1c. Green wave propagation with multiple seed counts
        print("\n=== Phase 1c: Green wave propagation ===")
        for n_seeds in [10, 20, 40, 80, 341]:
            self.green_wave_propagation(n_seeds=n_seeds)

        # 1d. Per-signal exhaustive sweep for top-30 busiest
        print("\n=== Phase 1d: Per-signal exhaustive sweep (top 30) ===")
        self.sweep_top_signals(top_k=30, steps=15)

        # 1e. SA warm-up round
        print("\n=== Phase 1e: SA warm-up ===")
        self.simulated_annealing(
            max_iter=60, T_start=self.best_score * 0.02, alpha=0.97
        )

        # 1f. Phase structure experiments
        print("\n=== Phase 1f: Phase structure ===")
        self.phase_structure_search(top_k=20)

        # 1g. Corridor sweep
        print("\n=== Phase 1g: Corridor sweep ===")
        self.corridor_sweep(n_corridors=25)

        # 1h. ILS + VNS for initial diversification
        self.iterated_local_search(n_iter=10, k_perturb=15)
        self.vns(max_fails=8)

        # ──────────────────────────────────────────────────────────────────
        # Phase 2 – Continuous adaptive loop
        # ──────────────────────────────────────────────────────────────────
        print(f"\n{'='*60}")
        print("=== Phase 2: Adaptive continuous optimisation ===")
        print(f"{'='*60}\n")

        round_n = 0
        no_improve_rounds = 0
        strategies = [
            "sa", "lns", "corridor", "crossover", "analytical",
            "ils", "vns", "sweep", "green_wave", "phase_split"
        ]

        while True:
            round_n += 1
            old_best = self.best_score

            chosen = self._choose_strategy(strategies)

            if chosen == "sa":
                T = max(5.0, self.best_score * 0.008 * (0.97 ** (round_n // 5)))
                iters = random.choice([30, 50, 80])
                self.simulated_annealing(max_iter=iters, T_start=T, alpha=0.97)

            elif chosen == "lns":
                k = random.choice([15, 30, 60, 100])
                self.lns(n_destroy=k, n_iter=4)

            elif chosen == "corridor":
                self.corridor_sweep(n_corridors=random.randint(10, 30))

            elif chosen == "crossover":
                self.population_crossover(n_offspring=random.randint(3, 6))

            elif chosen == "analytical":
                # Perturb some offsets first, then re-apply analytical
                k = random.choice([20, 50, 100, 200])
                self.analytical_offset_subset(k=k)

            elif chosen == "ils":
                k = random.choice([5, 10, 20, 40])
                self.iterated_local_search(n_iter=6, k_perturb=k)

            elif chosen == "vns":
                self.vns(max_fails=6)

            elif chosen == "sweep":
                # Sweep a random top-K subset
                top_k = random.choice([5, 10, 20])
                self.sweep_top_signals(top_k=top_k, steps=12)

            elif chosen == "green_wave":
                n = random.choice([10, 20, 40, 100])
                self.green_wave_propagation(n_seeds=n)

            else:  # phase_split
                self.phase_structure_search(top_k=random.choice([5, 10, 15]))

            if self.best_score < old_best:
                no_improve_rounds = 0
                # After improvement: update actual arrivals and re-run analytical
                if random.random() < 0.4:
                    sc2, arr2 = self._eval_instrumented(
                        self.best_solution, "instrumented-post-improve"
                    )
                    if sc2 < self.best_score:
                        self._accept_new_best(self.best_solution, sc2)
                    for node, arr in arr2.items():
                        if len(arr) >= 3:
                            self.actual_arrivals[node] = sorted(arr)
            else:
                no_improve_rounds += 1

            # ── Diversification when stuck ───────────────────────────────
            if no_improve_rounds >= 20:
                print(f"\n  [{no_improve_rounds} no-improve rounds] — strong diversification")

                # Option A: random large reset + analytical repair
                sol = copy.deepcopy(self.best_solution)
                n_reset = random.randint(50, 200)
                weights = [self.total_flow.get(n, 1) + 1 for n in self.ds.lights.nodes]
                for node in random.choices(self.ds.lights.nodes, weights=weights, k=n_reset):
                    cfg = sol.signals.get(node)
                    if cfg:
                        sol.signals[node] = SignalConfig(
                            node=node,
                            offset=random.randint(0, cfg.cycle - 1),
                            phases=cfg.phases,
                        )
                self._try(sol, f"diversify-random-reset({n_reset})", strategy="diversify")
                self.analytical_offset_all(label="analytical-post-diversify")
                self.green_wave_propagation(n_seeds=50)

                # Option B: take random population member and improve from there
                if len(self.population) > 1:
                    _, pop_sol = random.choice(self.population[1:])
                    _, pop_sol = self.analytical_offset_all(
                        nodes=None, label="analytical-from-pop"
                    )

                no_improve_rounds = 0

            # ── Periodic reporting ───────────────────────────────────────
            if round_n % 10 == 0:
                self._print_stats()

            # ── Periodic instrumented run to refresh arrival data ────────
            if round_n % 25 == 0:
                print("\n  Refreshing actual arrival distributions ...")
                sc, arr = self._eval_instrumented(
                    self.best_solution, "instrumented-refresh"
                )
                if sc < self.best_score:
                    self._accept_new_best(self.best_solution, sc)
                for node, a in arr.items():
                    if len(a) >= 3:
                        self.actual_arrivals[node] = sorted(a)
                # Re-run analytical with fresh data
                self.analytical_offset_all(label="analytical-from-actual-refresh")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="Advanced metaheuristic traffic optimizer")
    ap.add_argument("--data", default="data")
    ap.add_argument("--start", default="solutions/best.txt")
    ap.add_argument("--out", default="solutions/best.txt")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    print(f"Loading data from {args.data!r} ...")
    ds = load_all(args.data)
    print(f"  nodes={ds.graph.n_nodes}  edges={len(ds.graph.edges)}"
          f"  lights={len(ds.lights.nodes)}  trips={len(ds.trips.trips)}")

    print(f"Loading initial solution from {args.start!r} ...")
    initial = parse_solution(args.start)
    validate(initial, ds)
    print("  solution OK")

    opt = MetaOptimizer(ds, initial, args.out, verbose=not args.quiet)
    try:
        opt.run()
    except KeyboardInterrupt:
        print(f"\nStopped by user.")
        print(f"Best score: {opt.best_score:,}")
        print(f"Total evaluations: {opt.n_eval}")
        print(f"Elapsed: {time.time()-opt.t_start:.0f}s")
        opt._print_stats()


if __name__ == "__main__":
    main()
