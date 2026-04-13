#!/usr/bin/env python3
"""
Smart traffic signal optimizer for Delta 2026 Task D.

Analysis-driven approach based on delay breakdown:
  - Closed-edge waiting: ~90,500s (69%) — NOT controllable via signals
  - BPR congestion:      ~38,000s (28%) — partially controllable via offsets
  - Signal waiting:       ~3,100s  (2%) — almost at yellow-gap floor

Since signal waiting is already near floor, the optimizer focuses on:
  1. Reducing BPR congestion through offset coordination (stagger arrivals)
  2. Diverse strategy exploration (green values, source order, batch offsets)
  3. Simulated annealing with multi-signal batch moves for rapid exploration
  4. Fine-grained per-signal offset search (all 123 values for top signals)

Every improvement is saved to solutions/history/ with the score in the filename.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.io_utils import (
    Dataset, Phase, SignalConfig, Solution,
    load_all, parse_solution, write_solution,
)
from src.router import Router
from src.simulator import Simulator
from src.validator import validate

CLOSURE_START = 1800
CLOSURE_END = 10000


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def compute_signal_flows(ds: Dataset) -> Dict[int, Dict[int, int]]:
    signal_set = set(ds.lights.nodes)
    router = Router(ds)
    flows: Dict[int, Dict[int, int]] = {n: {} for n in ds.lights.nodes}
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
            e = ds.graph.edges[eid]
            if e.v in signal_set:
                flows[e.v][e.u] = flows[e.v].get(e.u, 0) + 1
    return flows


def _get_sources(ds: Dataset, node: int) -> List[int]:
    return sorted({ds.graph.edges[e].u for e in ds.graph.in_edges.get(node, [])})


# ─────────────────────────────────────────────────────────────────────────────
# Solution builders — diverse strategies
# ─────────────────────────────────────────────────────────────────────────────

def build_uniform(ds: Dataset, green: int, offset: int = 0) -> Solution:
    signals = {}
    for node in ds.lights.nodes:
        sources = _get_sources(ds, node)
        if not sources:
            continue
        cycle = green + 3
        signals[node] = SignalConfig(
            node=node, offset=offset % cycle,
            phases=[Phase(green=green, sources=sources)])
    return Solution(signals=signals)


def build_demand_ordered(ds: Dataset, flows: Dict[int, Dict[int, int]],
                          green: int = 120) -> Solution:
    signals = {}
    for node in ds.lights.nodes:
        sources = _get_sources(ds, node)
        if not sources:
            continue
        nf = flows.get(node, {})
        ordered = sorted(sources, key=lambda s: nf.get(s, 0), reverse=True)
        signals[node] = SignalConfig(
            node=node, offset=0, phases=[Phase(green=green, sources=ordered)])
    return Solution(signals=signals)


def build_random_offsets(ds: Dataset, green: int = 120) -> Solution:
    signals = {}
    cycle = green + 3
    for node in ds.lights.nodes:
        sources = _get_sources(ds, node)
        if not sources:
            continue
        signals[node] = SignalConfig(
            node=node, offset=random.randint(0, cycle - 1),
            phases=[Phase(green=green, sources=sources)])
    return Solution(signals=signals)


def apply_green_wave(ds: Dataset, sol: Solution, flows: Dict[int, Dict[int, int]]) -> Solution:
    signal_set = set(ds.lights.nodes)
    out = copy.deepcopy(sol)
    for node in ds.lights.nodes:
        cfg = out.signals[node]
        cycle = cfg.cycle
        best_flow, best_off = -1, cfg.offset
        for eid in ds.graph.in_edges.get(node, []):
            e = ds.graph.edges[eid]
            if e.u not in signal_set:
                continue
            flow = flows.get(node, {}).get(e.u, 0)
            if flow > best_flow:
                best_flow = flow
                travel = ds.graph.fft(eid)
                up_off = out.signals[e.u].offset
                best_off = (up_off + travel) % cycle
        if best_flow > 0:
            out.signals[node] = SignalConfig(
                node=node, offset=best_off, phases=cfg.phases)
    return out


def apply_closure_alignment(ds: Dataset, sol: Solution) -> Solution:
    closed_nodes = {n for u, v in ds.closed.pairs for n in (u, v)}
    out = copy.deepcopy(sol)
    for node in ds.lights.nodes:
        if node not in closed_nodes:
            continue
        cfg = out.signals[node]
        ideal = CLOSURE_END % cfg.cycle
        out.signals[node] = SignalConfig(
            node=node, offset=ideal, phases=cfg.phases)
    return out


def reorder_sources_demand(ds: Dataset, sol: Solution,
                            flows: Dict[int, Dict[int, int]]) -> Solution:
    """Reorder sources within each phase by descending demand."""
    out = copy.deepcopy(sol)
    for node in ds.lights.nodes:
        cfg = out.signals[node]
        nf = flows.get(node, {})
        new_phases = []
        for ph in cfg.phases:
            ordered = sorted(ph.sources, key=lambda s: nf.get(s, 0), reverse=True)
            new_phases.append(Phase(green=ph.green, sources=ordered))
        out.signals[node] = SignalConfig(
            node=node, offset=cfg.offset, phases=new_phases)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Optimizer
# ─────────────────────────────────────────────────────────────────────────────

class TrafficOptimizer:
    def __init__(self, ds: Dataset, initial: Solution, out_path: str) -> None:
        self.ds = ds
        self.g = ds.graph
        self.out_path = out_path
        self.n_eval = 0
        self.t_start = time.time()
        self.history_dir = os.path.join(os.path.dirname(out_path), "history")
        os.makedirs(self.history_dir, exist_ok=True)

        print("Computing traffic flows...")
        t0 = time.time()
        self.flows = compute_signal_flows(ds)
        print(f"  done ({time.time()-t0:.1f}s)")

        self.signal_load = {n: sum(self.flows.get(n, {}).values())
                            for n in ds.lights.nodes}
        self.busy = sorted(ds.lights.nodes,
                           key=lambda n: self.signal_load[n], reverse=True)
        self.all_nodes = list(ds.lights.nodes)

        self.best_score = float("inf")
        self.best_solution = copy.deepcopy(initial)

        print("Evaluating initial solution...")
        score = self._eval(initial, "initial")
        self.best_score = score
        self._save()

    def _eval(self, sol: Solution, label: str = "") -> int:
        t0 = time.time()
        sim = Simulator(self.ds, sol)
        score = sim.run()
        dt = time.time() - t0
        self.n_eval += 1
        elapsed = time.time() - self.t_start
        marker = "  *** NEW BEST ***" if score < self.best_score else ""
        print(f"[#{self.n_eval:4d} {elapsed:6.0f}s] {label:<52s} "
              f"score={score:>10,d}{marker}  (sim={dt:.0f}s)")
        return score

    def _try(self, sol: Solution, label: str) -> Tuple[bool, int]:
        try:
            validate(sol, self.ds)
        except Exception as e:
            print(f"  [INVALID] {label}: {e}")
            return False, -1
        score = self._eval(sol, label)
        if score < self.best_score:
            self.best_score = score
            self.best_solution = copy.deepcopy(sol)
            self._save()
            return True, score
        return False, score

    def _save(self) -> None:
        write_solution(self.out_path, self.best_solution)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap = os.path.join(self.history_dir,
                            f"best_{self.best_score}_{ts}.txt")
        write_solution(snap, self.best_solution)
        print(f"  -> saved  {self.out_path}  +  {snap}")

    def _set_offset(self, sol: Solution, node: int, off: int) -> Solution:
        s = copy.deepcopy(sol)
        cfg = s.signals[node]
        s.signals[node] = SignalConfig(
            node=node, offset=off % cfg.cycle, phases=cfg.phases)
        return s

    # ── Phase 1: Diverse global strategies ────────────────────────────────

    def diverse_survey(self) -> None:
        """Try many fundamentally different solution strategies."""
        print("\n=== Phase 1: Diverse strategy survey ===")

        # 1a. Different green values
        for g in [120, 119, 118, 115, 110, 100]:
            sol = build_uniform(self.ds, g)
            self._try(sol, f"uniform green={g}")

        # 1b. Demand-ordered sources
        for g in [120, 119, 115]:
            sol = build_demand_ordered(self.ds, self.flows, green=g)
            self._try(sol, f"demand-ordered green={g}")

        # 1c. Random offset configurations (10 tries)
        for i in range(10):
            sol = build_random_offsets(self.ds, green=120)
            self._try(sol, f"random-offsets trial={i}")

        # 1d. Green-wave from uniform
        sol = build_uniform(self.ds, 120)
        sol = apply_green_wave(self.ds, sol, self.flows)
        self._try(sol, "green-wave from uniform")

        sol = apply_closure_alignment(self.ds, sol)
        self._try(sol, "green-wave + closure-align")

        # 1e. Reorder sources in colleague's solution by demand
        sol = reorder_sources_demand(self.ds, self.best_solution, self.flows)
        self._try(sol, "colleague + demand-ordered sources")

        # 1f. Green-wave from colleague's solution
        sol = apply_green_wave(self.ds, self.best_solution, self.flows)
        self._try(sol, "colleague + green-wave")

        sol = apply_closure_alignment(self.ds, sol)
        self._try(sol, "colleague + green-wave + closure")

    # ── Phase 2: Exhaustive per-signal offset search ──────────────────────

    def exhaustive_offset_signal(self, node: int) -> bool:
        """Try EVERY possible offset (0 to cycle-1) for one signal."""
        cfg = self.best_solution.signals.get(node)
        if cfg is None:
            return False
        cycle = cfg.cycle
        improved = False
        for off in range(cycle):
            sol = self._set_offset(self.best_solution, node, off)
            score = self._eval(sol, f"exh node={node} off={off}")
            if score < self.best_score:
                self.best_score = score
                self.best_solution = copy.deepcopy(sol)
                self._save()
                improved = True
        return improved

    def exhaustive_top(self, top_k: int = 20) -> None:
        """Exhaustive offset search (all 123 values) for top_k busiest signals."""
        print(f"\n=== Phase 2: Exhaustive offset search, top {top_k} ===")
        for node in self.busy[:top_k]:
            print(f"  node={node} load={self.signal_load[node]}")
            self.exhaustive_offset_signal(node)

    # ── Phase 3: Simulated Annealing with large moves ─────────────────────

    def simulated_annealing(
        self,
        n_steps: int = 1000,
        T_init: float = 200.0,
        T_final: float = 1.0,
        batch_min: int = 1,
        batch_max: int = 20,
        label_prefix: str = "SA",
    ) -> None:
        """
        SA with adaptive batch size. Batch starts large (explore) and
        shrinks as temperature drops (exploit).
        """
        cooling = (T_final / T_init) ** (1.0 / max(1, n_steps - 1))
        T = T_init
        current_sol = copy.deepcopy(self.best_solution)
        current_score = self.best_score
        n_accept = 0

        print(f"\n=== {label_prefix} (steps={n_steps}, T={T_init}→{T_final}) ===")

        for step in range(n_steps):
            # Adaptive batch: large early (explore), small late (exploit)
            progress = step / max(1, n_steps - 1)
            batch = max(batch_min,
                        round(batch_max * (1 - progress) + batch_min * progress))

            chosen = random.sample(self.all_nodes, min(batch, len(self.all_nodes)))
            candidate = copy.deepcopy(current_sol)

            for node in chosen:
                cfg = candidate.signals[node]
                # Sometimes try a small perturbation, sometimes fully random
                if random.random() < 0.3:
                    off = (cfg.offset + random.randint(-10, 10)) % cfg.cycle
                else:
                    off = random.randint(0, cfg.cycle - 1)
                candidate.signals[node] = SignalConfig(
                    node=node, offset=off, phases=cfg.phases)

            score = self._eval(candidate,
                               f"{label_prefix} s={step} T={T:.0f} b={batch}")
            delta = score - current_score

            if delta < 0 or (T > 1e-9 and random.random() < math.exp(-delta / T)):
                current_sol = candidate
                current_score = score
                n_accept += 1
                if score < self.best_score:
                    self.best_score = score
                    self.best_solution = copy.deepcopy(candidate)
                    self._save()

            T *= cooling

        print(f"  {label_prefix} done: accept={n_accept}/{n_steps}"
              f"  best={self.best_score:,}")

    # ── Phase 4: Corridor-based offset optimization ───────────────────────

    def optimize_corridors(self) -> None:
        """
        Identify high-traffic corridors and optimize offsets as groups.
        A corridor is a sequence of signalized nodes connected by high-flow edges.
        """
        print("\n=== Corridor optimization ===")
        signal_set = set(self.ds.lights.nodes)

        # Build corridor graph: signalized node → [(downstream_signal, flow, fft)]
        corridors: Dict[int, List[Tuple[int, int, int]]] = {}
        for node in self.ds.lights.nodes:
            for eid in self.g.out_edges.get(node, []):
                e = self.g.edges[eid]
                if e.v in signal_set:
                    flow = self.flows.get(e.v, {}).get(node, 0)
                    if flow > 10:
                        corridors.setdefault(node, []).append(
                            (e.v, flow, self.g.fft(eid)))

        # Find chains: follow highest-flow downstream
        visited = set()
        chains = []
        for start in self.busy[:50]:
            if start in visited:
                continue
            chain = [start]
            visited.add(start)
            cur = start
            while cur in corridors:
                nexts = sorted(corridors[cur], key=lambda x: -x[1])
                found = False
                for nxt, flow, fft in nexts:
                    if nxt not in visited:
                        chain.append(nxt)
                        visited.add(nxt)
                        cur = nxt
                        found = True
                        break
                if not found:
                    break
            if len(chain) >= 3:
                chains.append(chain)

        print(f"  Found {len(chains)} corridors (len >= 3)")

        # For each corridor, try cascading offsets
        for ci, chain in enumerate(chains[:10]):
            print(f"  Corridor {ci}: {len(chain)} signals, "
                  f"nodes={chain[:5]}{'...' if len(chain) > 5 else ''}")

            # Try 8 different starting offsets for the chain head
            for start_off in range(0, 123, 15):
                sol = copy.deepcopy(self.best_solution)
                off = start_off
                for i, node in enumerate(chain):
                    cfg = sol.signals[node]
                    sol.signals[node] = SignalConfig(
                        node=node, offset=off % cfg.cycle, phases=cfg.phases)
                    # Cascade: next signal offset = current + travel time
                    if i < len(chain) - 1:
                        nxt = chain[i + 1]
                        # Find edge between them
                        eid = self.g.edge_index.get((node, nxt))
                        if eid is not None:
                            off = (off + self.g.fft(eid)) % cfg.cycle
                        else:
                            off = (off + 10) % cfg.cycle

                self._try(sol, f"corridor-{ci} start_off={start_off}")

    # ── Phase 5: Continuous diverse search ─────────────────────────────────

    def continuous_search(self) -> None:
        print(f"\n=== Phase 5: Continuous search (best={self.best_score:,}) ===")
        iteration = 0
        no_improve = 0
        sa_T = 80.0

        while True:
            iteration += 1
            roll = random.random()

            if roll < 0.25:
                # Exhaustive offset on one random busy signal
                node = random.choice(self.busy[:60])
                if self.exhaustive_offset_signal(node):
                    no_improve = 0
                else:
                    no_improve += 1

            elif roll < 0.45:
                # SA single-signal with acceptance of worse
                node = random.choice(self.all_nodes)
                cfg = self.best_solution.signals[node]
                off = random.randint(0, cfg.cycle - 1)
                sol = self._set_offset(self.best_solution, node, off)
                try:
                    validate(sol, self.ds)
                    score = self._eval(sol,
                                       f"sa1 node={node} off={off} T={sa_T:.0f}")
                    if score < self.best_score:
                        self.best_score = score
                        self.best_solution = copy.deepcopy(sol)
                        self._save()
                        no_improve = 0
                    else:
                        no_improve += 1
                except Exception:
                    no_improve += 1

            elif roll < 0.60:
                # Small batch random offset perturbation
                n = random.choice([2, 3, 5, 8, 12, 20])
                nodes = random.sample(self.all_nodes, min(n, 341))
                sol = copy.deepcopy(self.best_solution)
                for nd in nodes:
                    cfg = sol.signals[nd]
                    off = random.randint(0, cfg.cycle - 1)
                    sol.signals[nd] = SignalConfig(
                        node=nd, offset=off, phases=cfg.phases)
                imp, _ = self._try(sol, f"batch-rand n={n}")
                if imp:
                    no_improve = 0
                else:
                    no_improve += 1

            elif roll < 0.72:
                # Neighbor offset perturbation (±1 to ±5 on one signal)
                node = random.choice(self.busy[:100])
                cfg = self.best_solution.signals[node]
                delta = random.choice([-5, -3, -2, -1, 1, 2, 3, 5])
                off = (cfg.offset + delta) % cfg.cycle
                sol = self._set_offset(self.best_solution, node, off)
                imp, _ = self._try(sol, f"nudge node={node} d={delta}")
                if imp:
                    no_improve = 0
                else:
                    no_improve += 1

            elif roll < 0.82:
                # Try different green for one signal
                node = random.choice(self.busy[:40])
                g = random.choice([119, 118, 115, 110, 100, 90])
                sources = _get_sources(self.ds, node)
                sol = copy.deepcopy(self.best_solution)
                cfg = sol.signals[node]
                # Keep same offset but change green
                new_cycle = g + 3
                off = cfg.offset % new_cycle
                sol.signals[node] = SignalConfig(
                    node=node, offset=off,
                    phases=[Phase(green=g, sources=sources)])
                imp, _ = self._try(sol, f"green node={node} g={g}")
                if imp:
                    no_improve = 0
                else:
                    no_improve += 1

            else:
                # Full random offset restart + green wave
                sol = build_random_offsets(self.ds, green=120)
                sol = apply_green_wave(self.ds, sol, self.flows)
                imp, _ = self._try(sol, f"restart-greenwave")
                if imp:
                    no_improve = 0
                else:
                    no_improve += 1

            # Cool SA
            sa_T = max(1.0, sa_T * 0.9995)

            # Periodic green-wave sweep
            if iteration % 30 == 0:
                sol = apply_green_wave(self.ds, self.best_solution, self.flows)
                self._try(sol, "periodic green-wave")
                sol = apply_closure_alignment(self.ds, self.best_solution)
                self._try(sol, "periodic closure-align")

            # Status
            if iteration % 25 == 0:
                elapsed = time.time() - self.t_start
                print(f"\n  [iter={iteration} t={elapsed:.0f}s evals={self.n_eval}] "
                      f"best={self.best_score:,}  no_improve={no_improve}\n")

            # Diversification burst after long drought
            if no_improve > 0 and no_improve % 200 == 0:
                print(f"\n  [{no_improve} drought] — SA burst ...")
                sa_T = 120.0
                self.simulated_annealing(
                    n_steps=300, T_init=150.0, T_final=2.0,
                    batch_min=1, batch_max=30,
                    label_prefix="SA-burst")
                no_improve = 0

    # ── Main ──────────────────────────────────────────────────────────────

    def optimize(self) -> None:
        print(f"\nInitial score: {self.best_score:,}")
        print("Ctrl+C to stop.\n")

        # Phase 1: Diverse strategies
        self.diverse_survey()

        # Phase 2: Exhaustive per-signal for top 20
        self.exhaustive_top(top_k=20)

        # Phase 3: SA warm with large adaptive batch
        self.simulated_annealing(
            n_steps=600, T_init=250.0, T_final=1.0,
            batch_min=1, batch_max=30,
            label_prefix="SA-warm")

        # Phase 4: Corridor optimization
        self.optimize_corridors()

        # Phase 5: Continuous diverse search
        self.continuous_search()


# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--start", default="solutions/baseline.txt")
    ap.add_argument("--out", default="solutions/best.txt")
    args = ap.parse_args()

    print(f"Loading data from {args.data!r} ...")
    ds = load_all(args.data)
    print(f"  nodes={ds.graph.n_nodes}  edges={len(ds.graph.edges)}"
          f"  lights={len(ds.lights.nodes)}  trips={len(ds.trips.trips)}")

    print(f"Loading initial solution from {args.start!r} ...")
    initial = parse_solution(args.start)
    validate(initial, ds)
    print("  solution OK")

    opt = TrafficOptimizer(ds, initial, args.out)
    try:
        opt.optimize()
    except KeyboardInterrupt:
        print(f"\nStopped. Best score: {opt.best_score:,}")
        print(f"Best solution saved to: {args.out}")


if __name__ == "__main__":
    main()
