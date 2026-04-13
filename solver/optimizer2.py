#!/usr/bin/env python3
"""
Complementary traffic signal optimizer for Delta 2026 Task D.

Explores a different search space from optimizer.py, with parallel evaluation
so batched strategies (exhaustive search, corridors, phase splits, etc.) run
at ~N_WORKERS × speedup instead of sequentially.

Key performance improvements over v1:
  - Single routing pass: arrivals + corridor data computed together (saves ~11s)
  - Parallel batch evaluation: pool.map() on all independent candidates
  - Trimmed candidate counts to keep each strategy tractable

Strategies (all complementary to optimizer.py):
  1. Route-aware offset init  — histogram matching on actual arrival distributions
  2. Exhaustive offset search — all 123 offsets for top signals (vs 8 in optimizer.py)
  3. Fine-grained offset search — step=4 for next tier (vs step=15)
  4. Corridor coordination    — green wave along actual vehicle routes
  5. Simulated annealing      — accepts worse moves to escape local optima
  6. Phase-split exploration  — 2-phase designs for high-conflict nodes
  7. Population crossover     — combine offsets from multiple good solutions
  8. Histogram local search   — local polish around the histogram optimum
  9. Joint pair search        — jointly optimize adjacent signal pairs

Usage:
  python -m solver.optimizer2
  python -m solver.optimizer2 --start solutions/best.txt --out solutions/best.txt
  python -m solver.optimizer2 --workers 4   # override worker count
"""

from __future__ import annotations

import argparse
import copy
import math
import multiprocessing as mp
import os
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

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
DEFAULT_GREEN = 120
DEFAULT_CYCLE = 123  # green + 3s yellow


# ─────────────────────────────────────────────────────────────────────────────
# Worker infrastructure (module-level so multiprocessing can pickle them)
# ─────────────────────────────────────────────────────────────────────────────

_worker_ds: Optional[Dataset] = None


def _worker_init(ds: Dataset) -> None:
    """Runs once per worker process; caches the dataset."""
    global _worker_ds
    _worker_ds = ds


def _run_sim_worker(sol: Solution) -> int:
    """Worker function: run one full simulation and return the delay score."""
    return Simulator(_worker_ds, sol).run()


# ─────────────────────────────────────────────────────────────────────────────
# Combined single-pass route data computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_route_data(
    ds: Dataset,
    min_pair_vehicles: int = 15,
) -> Tuple[Dict[int, List[int]], Dict[Tuple[int, int], Tuple[int, int]]]:
    """
    Single pass over all vehicle routes; returns:
      arrivals[node] = [estimated_arrival_time, ...]   (for histogram offsets)
      pair_data[(a, b)] = (total_travel_time, count)   (for corridor building)

    Previously these required two separate routing passes (~11s each).
    """
    signal_set = set(ds.lights.nodes)
    router = Router(ds)
    arrivals: Dict[int, List[int]] = defaultdict(list)
    pair_data: Dict[Tuple[int, int], List[int]] = {}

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

        prev_sig: Optional[int] = None
        prev_cum = 0
        cum_fft = 0
        for eid in route:
            e = ds.graph.edges[eid]
            cum_fft += ds.graph.fft(eid)
            if e.v in signal_set:
                arrivals[e.v].append(trip.departure + cum_fft)
                if prev_sig is not None:
                    tt = cum_fft - prev_cum
                    key = (prev_sig, e.v)
                    if key not in pair_data:
                        pair_data[key] = [0, 0]
                    pair_data[key][0] += tt
                    pair_data[key][1] += 1
                prev_sig = e.v
                prev_cum = cum_fft

    return dict(arrivals), {k: (v[0], v[1]) for k, v in pair_data.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Histogram helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_arrival_histograms(
    arrivals: Dict[int, List[int]],
    cycle: int = DEFAULT_CYCLE,
) -> Dict[int, np.ndarray]:
    hists: Dict[int, np.ndarray] = {}
    for node, times in arrivals.items():
        h = np.zeros(cycle, dtype=np.float64)
        for t in times:
            h[t % cycle] += 1.0
        hists[node] = h
    return hists


def best_offset_from_histogram(
    hist: np.ndarray,
    green: int = DEFAULT_GREEN,
    cycle: int = DEFAULT_CYCLE,
) -> int:
    """Offset that maximises vehicles landing in the green window [offset, offset+green)."""
    if hist.sum() == 0:
        return 0
    h2 = np.concatenate([hist, hist])
    cs = np.cumsum(h2)
    window_sum = cs[green:] - cs[:-green]
    return int(np.argmax(window_sum[:cycle]))


# ─────────────────────────────────────────────────────────────────────────────
# Corridor building
# ─────────────────────────────────────────────────────────────────────────────

def build_corridors(
    pair_data: Dict[Tuple[int, int], Tuple[int, int]],
    min_vehicles: int = 15,
    max_corridors: int = 60,
) -> List[Tuple[List[int], List[int], int]]:
    """
    Chain consecutive signal pairs into corridors.
    Returns [(signal_nodes, avg_travel_times, avg_vehicle_count), ...].
    """
    popular = {k: v for k, v in pair_data.items() if v[1] >= min_vehicles}
    out_adj: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    for (a, b), (total_tt, cnt) in popular.items():
        out_adj[a].append((b, total_tt // cnt, cnt))

    in_popular = {b for (a, b) in popular}
    starts = [a for (a, _) in popular if a not in in_popular]
    starts += [a for (a, _) in popular if a not in starts]

    visited: Set[Tuple[int, int]] = set()
    corridors: List[Tuple[List[int], List[int], int]] = []

    for start in starts:
        if start not in out_adj:
            continue
        nodes = [start]
        tts: List[int] = []
        total_cnt = 0
        cur = start
        while cur in out_adj:
            succs = [(b, tt, c) for b, tt, c in out_adj[cur]
                     if (cur, b) not in visited and b not in nodes]
            if not succs:
                break
            b, tt, c = max(succs, key=lambda x: x[2])
            nodes.append(b)
            tts.append(tt)
            total_cnt += c
            visited.add((cur, b))
            cur = b
        if len(nodes) >= 3:
            corridors.append((nodes, tts, total_cnt // max(1, len(tts))))

    corridors.sort(key=lambda x: x[2] * len(x[0]), reverse=True)
    return corridors[:max_corridors]


# ─────────────────────────────────────────────────────────────────────────────
# Conflict / phase helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_sources(ds: Dataset, node: int) -> List[int]:
    return sorted({ds.graph.edges[e].u for e in ds.graph.in_edges.get(node, [])})


def _conflict_graph(
    sources: List[int], node: int, ds: Dataset, ct: ConflictTables
) -> Dict[int, Set[int]]:
    g = ds.graph
    dests = sorted({g.edges[e].v for e in g.out_edges.get(node, [])})
    cmap = ct.conflict.get(node, {})
    adj: Dict[int, Set[int]] = {s: set() for s in sources}
    for i, s1 in enumerate(sources):
        for s2 in sources[i + 1:]:
            found = False
            for d1 in dests:
                if s1 == d1:
                    continue
                for d2 in dests:
                    if s2 == d2 or d1 == d2:
                        continue
                    if (s2, d2) in cmap.get((s1, d1), set()):
                        found = True
                        break
                if found:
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


# ─────────────────────────────────────────────────────────────────────────────
# Optimizer
# ─────────────────────────────────────────────────────────────────────────────

class ComplementaryOptimizer:

    def __init__(
        self,
        ds: Dataset,
        initial: Solution,
        out_path: str,
        n_workers: int = 0,
    ) -> None:
        self.ds = ds
        self.g = ds.graph
        self.ct = ConflictTables(ds)
        self.out_path = out_path
        self.n_eval = 0
        self.t_start = time.time()
        self.population: List[Tuple[int, Solution]] = []
        self.pop_max = 8

        # ── Single routing pass (was 2 × ~11s before) ────────────────────────
        print("Computing route data (arrivals + corridors) ...")
        t0 = time.time()
        arrivals, pair_data = compute_route_data(ds)
        print(f"  done ({time.time()-t0:.1f}s)  "
              f"{sum(len(v) for v in arrivals.values())} signal crossings")

        self.hists = build_arrival_histograms(arrivals)
        self.signal_load: Dict[int, int] = {
            node: len(arrivals.get(node, [])) for node in ds.lights.nodes
        }
        self.busy = sorted(ds.lights.nodes,
                           key=lambda n: self.signal_load.get(n, 0), reverse=True)
        self.corridors = build_corridors(pair_data)
        print(f"  {len(self.corridors)} corridors found")

        # ── Parallel pool ─────────────────────────────────────────────────────
        if n_workers <= 0:
            n_workers = max(1, mp.cpu_count() - 1)
        self.n_workers = n_workers
        if n_workers > 1:
            print(f"Starting pool with {n_workers} workers ...")
            self.pool: Optional[mp.Pool] = mp.Pool(
                n_workers, initializer=_worker_init, initargs=(ds,)
            )
        else:
            self.pool = None
        print(f"  parallel evaluation: {'YES (workers=' + str(n_workers) + ')' if self.pool else 'NO'}")

        # ── Baseline ──────────────────────────────────────────────────────────
        self.best_score: int = 10 ** 9
        self.best_solution = copy.deepcopy(initial)
        print("Evaluating initial solution ...")
        score = self._eval_single(initial, "initial")
        self.best_score = score
        self._add_to_population(score, initial)
        self._save()

    def __del__(self) -> None:
        if getattr(self, "pool", None):
            self.pool.terminate()

    # ── Core helpers ──────────────────────────────────────────────────────────

    def _eval_single(self, sol: Solution, label: str) -> int:
        """Evaluate one solution sequentially (used for single-shot strategies)."""
        t0 = time.time()
        score = Simulator(self.ds, sol).run()
        dt = time.time() - t0
        self.n_eval += 1
        elapsed = time.time() - self.t_start
        marker = "  *** NEW BEST ***" if score < self.best_score else ""
        print(f"[#{self.n_eval:4d} {elapsed:6.0f}s] {label:<55s} "
              f"score={score:>10,d}{marker}  ({dt:.0f}s)")
        return score

    def _try_single(self, sol: Solution, label: str) -> bool:
        """Evaluate + save if improved (single)."""
        try:
            validate(sol, self.ds)
        except Exception as e:
            print(f"  [INVALID] {label}: {e}")
            return False
        score = self._eval_single(sol, label)
        self._add_to_population(score, sol)
        if score < self.best_score:
            self.best_score = score
            self.best_solution = copy.deepcopy(sol)
            self._save()
            return True
        return False

    def _eval_batch(
        self,
        solutions: List[Solution],
        labels: List[str],
    ) -> Tuple[List[int], bool]:
        """
        Evaluate a batch of solutions.  Uses pool.map() when n_workers > 1,
        otherwise falls back to sequential.  Logs each result and saves the
        best found in the batch.

        Returns (scores, any_improved).
        """
        if not solutions:
            return [], False

        n = len(solutions)
        t_submit = time.time()

        if self.pool and n > 1:
            print(f"  [batch n={n} workers={self.n_workers}] submitting ...")
            scores = self.pool.map(_run_sim_worker, solutions)
        else:
            scores = [Simulator(self.ds, sol).run() for sol in solutions]

        elapsed = time.time() - self.t_start
        improved = False
        for label, sol, score in zip(labels, solutions, scores):
            self.n_eval += 1
            marker = "  *** NEW BEST ***" if score < self.best_score else ""
            print(f"[#{self.n_eval:4d} {elapsed:6.0f}s] {label:<55s} "
                  f"score={score:>10,d}{marker}")
            self._add_to_population(score, sol)
            if score < self.best_score:
                self.best_score = score
                self.best_solution = copy.deepcopy(sol)
                self._save()
                improved = True

        dt = time.time() - t_submit
        print(f"  [batch done in {dt:.0f}s, {dt/n:.1f}s/sim effective]")
        return scores, improved

    def _save(self) -> None:
        write_solution(self.out_path, self.best_solution)
        print(f"  -> saved  {self.out_path}  (best={self.best_score:,})")

    def _add_to_population(self, score: int, sol: Solution) -> None:
        self.population.append((score, copy.deepcopy(sol)))
        self.population.sort(key=lambda x: x[0])
        self.population = self.population[:self.pop_max]

    def _set_offset(self, sol: Solution, node: int, off: int) -> None:
        cfg = sol.signals[node]
        sol.signals[node] = SignalConfig(node=node, offset=off, phases=cfg.phases)

    def _base_sol(self) -> Solution:
        """Cheap deepcopy of best_solution as a base for candidate generation."""
        return copy.deepcopy(self.best_solution)

    # ── Strategy 1: Route-aware offset initialisation ─────────────────────────

    def route_aware_offsets(self) -> bool:
        print("\n=== Strategy 1: Route-aware offset initialisation ===")
        sol = self._base_sol()
        changed = 0
        for node in self.ds.lights.nodes:
            hist = self.hists.get(node)
            if hist is None or hist.sum() == 0:
                continue
            off = best_offset_from_histogram(hist)
            if off != sol.signals[node].offset:
                self._set_offset(sol, node, off)
                changed += 1
        print(f"  {changed} offsets changed")
        return self._try_single(sol, "route-aware offsets")

    # ── Strategy 2: Exhaustive offset search (all cycle values) ───────────────

    def exhaustive_offset_search(self, top_k: int = 5) -> None:
        """
        For each of the top_k busiest signals, evaluate ALL 123 possible offsets
        as a parallel batch. optimizer.py uses only 8 evenly-spaced candidates.
        """
        print(f"\n=== Strategy 2: Exhaustive offset search (top {top_k} signals) ===")
        cycle = DEFAULT_CYCLE
        for rank, node in enumerate(self.busy[:top_k]):
            cfg = self.best_solution.signals.get(node)
            if cfg is None:
                continue
            print(f"  rank={rank+1} node={node} load={self.signal_load[node]}")
            base = self._base_sol()
            candidates = []
            labels = []
            for off in range(cycle):
                sol = copy.deepcopy(base)
                self._set_offset(sol, node, off)
                candidates.append(sol)
                labels.append(f"exhaustive node={node} off={off}")
            self._eval_batch(candidates, labels)

    # ── Strategy 3: Fine-grained offset search ────────────────────────────────

    def fine_grained_offset_search(
        self, start_rank: int = 5, end_rank: int = 25, step: int = 4
    ) -> None:
        """
        For signals ranked start_rank..end_rank, try offsets with step=4
        (~31 candidates/signal) as a batch per signal.
        optimizer.py uses step=15 (8 candidates).
        """
        print(
            f"\n=== Strategy 3: Fine-grained offset search "
            f"(rank {start_rank+1}–{end_rank}, step={step}) ==="
        )
        cycle = DEFAULT_CYCLE
        for node in self.busy[start_rank:end_rank]:
            cfg = self.best_solution.signals.get(node)
            if cfg is None:
                continue
            base = self._base_sol()
            candidates, labels = [], []
            for off in range(0, cycle, step):
                sol = copy.deepcopy(base)
                self._set_offset(sol, node, off)
                candidates.append(sol)
                labels.append(f"fine node={node} off={off}")
            _, improved = self._eval_batch(candidates, labels)

            # Local neighbourhood polish if we improved
            if improved:
                best_off = self.best_solution.signals[node].offset
                base2 = self._base_sol()
                cands2, labs2 = [], []
                for delta in range(-3, 4):
                    if delta == 0:
                        continue
                    off2 = (best_off + delta) % cycle
                    sol = copy.deepcopy(base2)
                    self._set_offset(sol, node, off2)
                    cands2.append(sol)
                    labs2.append(f"fine-local node={node} off={off2}")
                self._eval_batch(cands2, labs2)

    # ── Strategy 4: Corridor-based offset propagation ─────────────────────────

    def corridor_optimization(self, n_start_offsets: int = 12) -> None:
        """
        For each major corridor, propagate a green wave from a range of starting
        offsets. All corridor×offset combinations evaluated in one big batch.
        """
        cycle = DEFAULT_CYCLE
        print(
            f"\n=== Strategy 4: Corridor coordination "
            f"({len(self.corridors)} corridors, {n_start_offsets} starts each) ==="
        )
        candidates, labels = [], []
        step = max(1, cycle // n_start_offsets)
        for ci, (nodes, travel_times, count) in enumerate(self.corridors):
            for start_off in range(0, cycle, step):
                sol = self._base_sol()
                cur_off = start_off
                for i, node in enumerate(nodes):
                    self._set_offset(sol, node, cur_off % cycle)
                    if i < len(travel_times):
                        cur_off = (cur_off + travel_times[i]) % cycle
                candidates.append(sol)
                labels.append(f"corridor[{ci}] len={len(nodes)} start={start_off}")
        self._eval_batch(candidates, labels)

    # ── Strategy 5: Simulated Annealing (sequential — each step needs prior) ─

    def simulated_annealing(
        self,
        max_iter: int = 300,
        T_start: float = 2000.0,
        T_end: float = 5.0,
        restart_prob: float = 0.05,
    ) -> None:
        """
        SA remains sequential since each step depends on the accepted state.
        Accepts worse solutions with probability exp(-delta/T).
        """
        print(
            f"\n=== Strategy 5: Simulated Annealing "
            f"({max_iter} iters, T={T_start:.0f}→{T_end:.0f}) ==="
        )
        cycle = DEFAULT_CYCLE
        alpha = (T_end / T_start) ** (1.0 / max_iter)
        current_sol = self._base_sol()
        current_score = self.best_score
        n_acc = n_imp = 0

        for it in range(max_iter):
            T = T_start * (alpha ** it)
            n = random.choice([1, 1, 2, 2, 3, 5, 10, 20])
            nodes_p = random.sample(list(self.ds.lights.nodes), min(n, 341))
            sol = copy.deepcopy(current_sol)
            for node in nodes_p:
                self._set_offset(sol, node, random.randint(0, cycle - 1))

            score = self._eval_single(sol, f"SA it={it:4d} T={T:6.1f} n={n}")
            self._add_to_population(score, sol)
            delta = score - current_score
            if delta < 0 or random.random() < math.exp(-delta / T):
                current_sol = sol
                current_score = score
                n_acc += 1
                if score < self.best_score:
                    self.best_score = score
                    self.best_solution = copy.deepcopy(sol)
                    self._save()
                    n_imp += 1

            if random.random() < restart_prob:
                current_sol = self._base_sol()
                current_score = self.best_score

            if (it + 1) % 50 == 0:
                elapsed = time.time() - self.t_start
                print(
                    f"  [SA it={it+1}/{max_iter} T={T:.1f} t={elapsed:.0f}s] "
                    f"cur={current_score:,} best={self.best_score:,} "
                    f"acc={n_acc}/{it+1} imp={n_imp}"
                )

    # ── Strategy 6: Phase-split exploration ───────────────────────────────────

    def explore_phase_splits(self, top_k: int = 15) -> None:
        """
        For nodes with conflicting approaches, batch-test 2-phase designs
        with varied green allocations.
        """
        print(f"\n=== Strategy 6: Phase-split exploration (top {top_k} signals) ===")
        candidates, labels = [], []

        for node in self.busy[:top_k]:
            sources = _get_sources(self.ds, node)
            if len(sources) < 2:
                continue
            adj = _conflict_graph(sources, node, self.ds, self.ct)
            if not any(adj[s] for s in sources):
                continue
            groups = _greedy_color(sources, adj)
            if len(groups) < 2:
                continue
            g1_grp = sorted(groups[0])
            g2_flat = sorted(s for grp in groups[1:] for s in grp)
            print(f"  node={node} g1={g1_grp} g2={g2_flat}")

            for g1 in [40, 60, 80, 100, 120]:
                for g2 in [40, 60, 80, 100, 120]:
                    cycle_new = g1 + g2 + 6
                    if cycle_new > 300:
                        continue
                    phases_split = [
                        Phase(green=g1, sources=g1_grp),
                        Phase(green=g2, sources=g2_flat),
                    ]
                    step = max(1, cycle_new // 6)
                    for off in range(0, cycle_new, step):
                        sol = self._base_sol()
                        sol.signals[node] = SignalConfig(
                            node=node, offset=off, phases=phases_split
                        )
                        candidates.append(sol)
                        labels.append(f"split node={node} g={g1}/{g2} off={off}")

        if candidates:
            self._eval_batch(candidates, labels)

    # ── Strategy 7: Population crossover ─────────────────────────────────────

    def population_crossover(self, n_offspring: int = 20) -> None:
        """Mix offset vectors from the best-so-far population."""
        if len(self.population) < 2:
            return
        print(
            f"\n=== Strategy 7: Population crossover "
            f"(pop={len(self.population)}, n={n_offspring}) ==="
        )
        candidates, labels = [], []
        for i in range(n_offspring):
            idxs = random.sample(range(len(self.population)), 2)
            _, p1 = self.population[idxs[0]]
            _, p2 = self.population[idxs[1]]
            sol = self._base_sol()
            for node in self.ds.lights.nodes:
                parent = p1 if random.random() < 0.5 else p2
                self._set_offset(sol, node, parent.signals[node].offset)
            candidates.append(sol)
            labels.append(f"crossover {i}")
        self._eval_batch(candidates, labels)

    # ── Strategy 8: Histogram local search ────────────────────────────────────

    def histogram_local_search(self, top_k: int = 40) -> None:
        """
        For signals whose current offset differs from the histogram optimum,
        batch-test a ±7 window around the histogram-optimal offset.
        (Was ±15 = 31 candidates; reduced to ±7 = 15 candidates for speed.)
        """
        print(f"\n=== Strategy 8: Histogram local search (top {top_k}) ===")
        cycle = DEFAULT_CYCLE
        candidates, labels = [], []

        for node in self.busy[:top_k]:
            hist = self.hists.get(node)
            if hist is None or hist.sum() == 0:
                continue
            hist_opt = best_offset_from_histogram(hist)
            cur_off = self.best_solution.signals[node].offset
            dist = min(abs(cur_off - hist_opt), cycle - abs(cur_off - hist_opt))
            if dist <= 3:
                continue  # already near histogram optimum

            cfg = self.best_solution.signals[node]
            for delta in range(-7, 8):
                off = (hist_opt + delta) % cycle
                sol = self._base_sol()
                sol.signals[node] = SignalConfig(node=node, offset=off,
                                                 phases=cfg.phases)
                candidates.append(sol)
                labels.append(f"hist-local node={node} off={off}")

        if candidates:
            self._eval_batch(candidates, labels)

    # ── Strategy 9: Joint pair search ────────────────────────────────────────

    def joint_pair_search(self, top_k: int = 5, step: int = 15) -> None:
        """
        Jointly search offset combinations for adjacent high-traffic signal pairs.
        Grid step=15 → 9×9=81 candidates per pair; all submitted as one batch.
        """
        print(f"\n=== Strategy 9: Joint pair search (top {top_k}, step={step}) ===")
        cycle = DEFAULT_CYCLE
        signal_set = set(self.ds.lights.nodes)

        pair_load: Dict[Tuple[int, int], int] = {}
        for node in self.ds.lights.nodes:
            for eid in self.g.in_edges.get(node, []):
                e = self.g.edges[eid]
                if e.u in signal_set:
                    pair_load[(e.u, node)] = (self.signal_load.get(node, 0) +
                                              self.signal_load.get(e.u, 0))
        top_pairs = sorted(pair_load.items(), key=lambda x: x[1], reverse=True)[:top_k]

        for (a, b), load in top_pairs:
            print(f"  pair ({a},{b}) combined_load={load}")
            candidates, labels = [], []
            for off_a in range(0, cycle, step):
                for off_b in range(0, cycle, step):
                    sol = self._base_sol()
                    self._set_offset(sol, a, off_a)
                    self._set_offset(sol, b, off_b)
                    candidates.append(sol)
                    labels.append(f"pair ({a},{b}) ({off_a},{off_b})")
            _, improved = self._eval_batch(candidates, labels)

            # Fine-tune around best pair (±3 window, batch)
            best_oa = self.best_solution.signals[a].offset
            best_ob = self.best_solution.signals[b].offset
            cands2, labs2 = [], []
            for da in range(-3, 4):
                for db in range(-3, 4):
                    if da == 0 and db == 0:
                        continue
                    sol = self._base_sol()
                    self._set_offset(sol, a, (best_oa + da) % cycle)
                    self._set_offset(sol, b, (best_ob + db) % cycle)
                    cands2.append(sol)
                    labs2.append(f"pair-refine ({a},{b}) ({(best_oa+da)%cycle},{(best_ob+db)%cycle})")
            self._eval_batch(cands2, labs2)

    # ── Strategy 10: Large random restart ────────────────────────────────────

    def large_random_restart(self, n_restarts: int = 4) -> None:
        """
        Randomise all offsets, apply histogram init, submit as a batch.
        Escapes deep local optima that SA cannot reach with small moves.
        """
        print(f"\n=== Strategy 10: Large random restart (n={n_restarts}) ===")
        cycle = DEFAULT_CYCLE
        candidates, labels = [], []
        for r in range(n_restarts):
            sol = self._base_sol()
            for node in self.ds.lights.nodes:
                self._set_offset(sol, node, random.randint(0, cycle - 1))
            # Apply histogram optimum
            for node in self.ds.lights.nodes:
                hist = self.hists.get(node)
                if hist is not None and hist.sum() > 0:
                    self._set_offset(sol, node, best_offset_from_histogram(hist))
            candidates.append(sol)
            labels.append(f"large-restart r={r}")
        self._eval_batch(candidates, labels)

    # ── Main loop ─────────────────────────────────────────────────────────────

    def optimize(self) -> None:
        print(f"\nInitial score: {self.best_score:,}")
        print("Press Ctrl+C to stop.\n")

        # ── Phase A: Fast initialisation strategies ───────────────────────────
        self.route_aware_offsets()
        self.histogram_local_search(top_k=40)   # batch: ~40 nodes × 15 = ~600 evals
        self.corridor_optimization(n_start_offsets=12)  # batch: 60 × 12 = ~720 evals

        # ── Phase B: Deep per-signal search ───────────────────────────────────
        self.exhaustive_offset_search(top_k=5)          # batch per signal: 5 × 123
        self.fine_grained_offset_search(5, 25, step=4)  # batch per signal: 20 × 31
        self.joint_pair_search(top_k=5, step=15)        # batch per pair: 5 × (81+48)

        # ── Phase C: Structural exploration ───────────────────────────────────
        self.explore_phase_splits(top_k=15)     # all phase combos in one batch
        self.population_crossover(n_offspring=20)

        # ── Phase D: Continuous SA + periodic batch refreshes ─────────────────
        print(f"\n=== Phase D: Continuous SA loop (best={self.best_score:,}) ===")
        sa_round = 0
        no_improve_rounds = 0

        while True:
            sa_round += 1
            base_T = max(300.0, self.best_score * 0.008)
            T_start = base_T * (1.5 ** min(no_improve_rounds, 4))
            T_end = max(3.0, base_T * 0.001)

            self.simulated_annealing(max_iter=200, T_start=T_start, T_end=T_end)

            prev = self.best_score

            # Batch exploitation after SA
            self.histogram_local_search(top_k=25)
            self.corridor_optimization(n_start_offsets=8)
            self.population_crossover(n_offspring=10)

            no_improve_rounds = 0 if self.best_score < prev else no_improve_rounds + 1

            if no_improve_rounds > 0 and no_improve_rounds % 3 == 0:
                self.large_random_restart(n_restarts=4)
                self.exhaustive_offset_search(top_k=5)
                self.fine_grained_offset_search(5, 20, step=4)
                self.joint_pair_search(top_k=3, step=15)

            elapsed = time.time() - self.t_start
            print(
                f"\n  [SA round {sa_round} t={elapsed:.0f}s] "
                f"best={self.best_score:,}  no_improve={no_improve_rounds}\n"
            )


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Complementary traffic signal optimizer (parallel)"
    )
    ap.add_argument("--data", default="data")
    ap.add_argument("--start", default="solutions/best.txt")
    ap.add_argument("--out", default="solutions/best.txt")
    ap.add_argument("--workers", type=int, default=0,
                    help="Number of parallel simulation workers (0 = cpu_count-1)")
    args = ap.parse_args()

    print(f"Loading data from {args.data!r} ...")
    ds = load_all(args.data)
    print(f"  nodes={ds.graph.n_nodes}  edges={len(ds.graph.edges)}"
          f"  lights={len(ds.lights.nodes)}  trips={len(ds.trips.trips)}")

    print(f"Loading initial solution from {args.start!r} ...")
    initial = parse_solution(args.start)
    validate(initial, ds)
    print("  solution OK")

    opt = ComplementaryOptimizer(ds, initial, args.out, n_workers=args.workers)
    try:
        opt.optimize()
    except KeyboardInterrupt:
        print(f"\nStopped. Best score: {opt.best_score:,}")
        print(f"Saved to: {args.out}")


if __name__ == "__main__":
    main()
