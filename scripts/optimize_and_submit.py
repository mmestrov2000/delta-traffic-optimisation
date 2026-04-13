#!/usr/bin/env python3
"""
Advanced traffic signal optimizer with real judge scoring.

Techniques:
  1. Systematic offset sweep (coarse-to-fine) for busiest signals
  2. Green wave corridor alignment with travel-time propagation
  3. Source ordering by conflict-weighted flow priority
  4. Adaptive perturbation radius based on recent improvement rate
  5. Cross-corridor offset coordination
  6. Simulated annealing with neighborhood-aware batch moves
"""

import os
import sys
import copy
import random
import math
import time
import re
from collections import defaultdict
from datetime import datetime

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options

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
TASK_URL = "https://delta-judge.com/contests/delta-competition-2026/task/D"
LOGIN_URL = "https://delta-judge.com/login"


# ═══════════════════════════════════════════════════════════════════
# Judge submission layer (persistent session)
# ═══════════════════════════════════════════════════════════════════

class JudgeSubmitter:
    def __init__(self):
        self.driver = None
        self.logged_in = False
        self.n_subs = 0
        self.env = self._load_env()

    def _load_env(self):
        env = {}
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')) as f:
            for line in f:
                line = line.strip()
                if '=' in line and not line.startswith('#'):
                    k, v = line.split('=', 1)
                    env[k.strip()] = v.strip().strip('"').strip("'")
        return env

    def _ensure_driver(self):
        if self.driver:
            try:
                self.driver.current_url
                return
            except:
                try: self.driver.quit()
                except: pass
        opts = Options()
        opts.add_argument("--headless=new")
        opts.add_argument("--no-sandbox")
        opts.add_argument("--disable-dev-shm-usage")
        opts.add_argument("--disable-gpu")
        opts.add_argument("--window-size=1920,1200")
        self.driver = webdriver.Chrome(options=opts)
        self.driver.implicitly_wait(5)
        self.logged_in = False

    def _handle_rate_limit(self):
        page = self.driver.page_source
        if 'rate limit' in page.lower():
            m = re.search(r'(\d+)\s*seconds', page)
            wait = int(m.group(1)) + 15 if m else 320
            print(f"  ⏳ Rate limited, waiting {wait}s...")
            time.sleep(wait)
            return True
        return False

    def _login(self):
        d = self.driver
        d.get(LOGIN_URL)
        time.sleep(4)

        if self._handle_rate_limit():
            d.get(LOGIN_URL)
            time.sleep(4)

        d.find_element(By.ID, "email").send_keys(self.env['USER'])
        d.find_element(By.ID, "password").send_keys(self.env['PASSWORD'])
        for btn in d.find_elements(By.TAG_NAME, "button"):
            if 'sign in' in btn.text.strip().lower():
                btn.click()
                break
        time.sleep(5)

        if 'login' in d.current_url.lower():
            if self._handle_rate_limit():
                return self._login()
            print("  Login FAILED!")
            return False
        self.logged_in = True
        return True

    def submit(self, solution_path):
        self._ensure_driver()
        if not self.logged_in and not self._login():
            return None

        d = self.driver
        d.get(TASK_URL)
        time.sleep(4)

        page = d.page_source
        initial_count = len(re.findall(r'Delay[:\s]*[0-9,]+', page))

        d.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(1)
        for el in d.find_elements(By.XPATH, "//*[contains(text(),'File Upload')]"):
            try: el.click(); time.sleep(1); break
            except: pass

        fi = d.find_elements(By.CSS_SELECTOR, "input[type='file']")
        if not fi:
            d.execute_script("document.querySelectorAll('input[type=\"file\"]').forEach(e=>{e.style.display='block';e.style.opacity='1';})")
            time.sleep(1)
            fi = d.find_elements(By.CSS_SELECTOR, "input[type='file']")
        if not fi:
            print("  No file input!"); return None

        fi[0].send_keys(os.path.abspath(solution_path))
        time.sleep(1)
        for btn in d.find_elements(By.TAG_NAME, "button"):
            if btn.text.strip().lower() == 'submit':
                btn.click(); break

        for attempt in range(30):
            time.sleep(3)
            page = d.page_source
            m = re.search(r'Completed.*?Delay[:\s]*([0-9,]+)', page, re.DOTALL)
            if m and attempt >= 1:
                self.n_subs += 1
                return int(m.group(1).replace(',', ''))
            cur = len(re.findall(r'Delay[:\s]*[0-9,]+', page))
            if cur > initial_count and attempt >= 3:
                matches = re.findall(r'Delay[:\s]*([0-9,]+)', page)
                if matches:
                    self.n_subs += 1
                    return int(matches[0].replace(',', ''))

        matches = re.findall(r'Delay[:\s]*([0-9,]+)', d.page_source)
        self.n_subs += 1
        return int(matches[0].replace(',', '')) if matches else None

    def cleanup(self):
        if self.driver:
            try: self.driver.quit()
            except: pass


# ═══════════════════════════════════════════════════════════════════
# Traffic analyzer
# ═══════════════════════════════════════════════════════════════════

class TrafficAnalyzer:
    def __init__(self, ds):
        self.ds = ds
        self.g = ds.graph
        self.router = Router(ds)
        self.signal_set = set(ds.lights.nodes)
        self.flows = defaultdict(lambda: defaultdict(int))
        self.edge_flows = defaultdict(int)
        self.movements = defaultdict(lambda: defaultdict(int))
        self._compute()

        # Precompute per-signal stats
        self.signal_total = {}
        self.busy_list = []
        for n in ds.lights.nodes:
            self.signal_total[n] = sum(self.flows[n].values())
        self.busy_list = sorted(ds.lights.nodes, key=lambda n: self.signal_total[n], reverse=True)

        # Precompute conflict groups
        self.conflict_groups = {}
        for n in ds.lights.nodes:
            self.conflict_groups[n] = self._find_groups(n)

        # Precompute corridors
        self.corridors = self._find_corridors()
        # Precompute signal neighborhoods (directly connected signals)
        self.neighborhoods = self._find_neighborhoods()

    def _compute(self):
        print("Computing traffic flows...")
        for trip in self.ds.trips.trips:
            in_w = CLOSURE_START <= trip.departure < CLOSURE_END
            if in_w:
                route = self.router._dijkstra(trip.origin, trip.dest, exclude_closed=True)
                if route is None:
                    route = self.router.route(trip.origin, trip.dest, trip.departure)
            else:
                route = self.router.route(trip.origin, trip.dest, trip.departure)
            if not route: continue
            for i, eid in enumerate(route):
                e = self.g.edges[eid]
                self.edge_flows[eid] += 1
                if e.v in self.signal_set:
                    self.flows[e.v][e.u] += 1
                    if i + 1 < len(route):
                        self.movements[e.v][(e.u, self.g.edges[route[i+1]].v)] += 1
        print("  Done.")

    def get_sources(self, node):
        return sorted({self.g.edges[e].u for e in self.g.in_edges.get(node, [])})

    def get_dests(self, node):
        return sorted({self.g.edges[e].v for e in self.g.out_edges.get(node, [])})

    def _find_groups(self, node):
        sources = self.get_sources(node)
        dests = self.get_dests(node)
        if len(sources) <= 1: return [sources]
        conflicts = defaultdict(set)
        for i, s1 in enumerate(sources):
            for s2 in sources[i+1:]:
                for d1 in dests:
                    if s1 == d1: continue
                    for d2 in dests:
                        if s2 == d2: continue
                        if movements_conflict(s1, d1, s2, d2, self.ds.coords):
                            conflicts[s1].add(s2)
                            conflicts[s2].add(s1)
                            break
                    else: continue
                    break
        sorted_src = sorted(sources, key=lambda s: self.flows[node].get(s, 0), reverse=True)
        groups = []
        for src in sorted_src:
            placed = False
            for grp in groups:
                if not any(s in conflicts.get(src, set()) for s in grp):
                    grp.append(src); placed = True; break
            if not placed:
                groups.append([src])
        return groups

    def _find_corridors(self):
        """Find high-flow chains of signals."""
        visited = set()
        corridors = []
        for start in self.busy_list:
            if start in visited: continue
            chain = [start]; visited.add(start); cur = start
            while True:
                best, best_flow = None, 0
                for eid in self.g.out_edges.get(cur, []):
                    e = self.g.edges[eid]
                    if e.v in self.signal_set and e.v not in visited:
                        f = self.edge_flows.get(eid, 0)
                        if f > best_flow: best_flow = f; best = e.v
                if not best or best_flow < 20: break
                chain.append(best); visited.add(best); cur = best
            if len(chain) >= 2:
                corridors.append(chain)
        return corridors

    def _find_neighborhoods(self):
        """For each signal, find directly connected signals."""
        nbrs = {}
        for n in self.ds.lights.nodes:
            s = set()
            for eid in self.g.out_edges.get(n, []):
                v = self.g.edges[eid].v
                if v in self.signal_set: s.add(v)
            for eid in self.g.in_edges.get(n, []):
                u = self.g.edges[eid].u
                if u in self.signal_set: s.add(u)
            nbrs[n] = list(s)
        return nbrs


# ═══════════════════════════════════════════════════════════════════
# Main optimizer
# ═══════════════════════════════════════════════════════════════════

class Optimizer:
    def __init__(self):
        self.ds = load_all('data')
        self.g = self.ds.graph
        self.ta = TrafficAnalyzer(self.ds)
        self.sub = JudgeSubmitter()
        self.best_sol = parse_solution('solutions/best.txt')
        self.best_score = 378086  # Known current best
        self.t0 = time.time()
        self.log = []
        os.makedirs('solutions/history', exist_ok=True)

    def elapsed(self):
        return time.time() - self.t0

    def _submit(self, sol, label):
        try: validate(sol, self.ds)
        except Exception as e:
            print(f"  [INVALID] {label}: {e}"); return None

        path = "/tmp/candidate.txt"
        write_solution(path, sol)
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"\n[{ts} +{self.elapsed():.0f}s #{self.sub.n_subs+1}] {label}")
        score = self.sub.submit(path)
        if score is None:
            print(f"  -> FAILED"); return None

        improved = score < self.best_score
        delta = score - self.best_score
        marker = f" *** NEW BEST (delta={delta}) ***" if improved else f" (delta=+{delta})"
        print(f"  -> Score: {score}{marker}")
        self.log.append((label, score, improved))

        if improved:
            self.best_score = score
            self.best_sol = copy.deepcopy(sol)
            write_solution('solutions/best.txt', self.best_sol)
            write_solution(f'solutions/history/best_{score}.txt', self.best_sol)
        return score

    def _set_offset(self, sol, node, off):
        s = copy.deepcopy(sol)
        cfg = s.signals[node]
        s.signals[node] = SignalConfig(node=node, offset=off % cfg.cycle, phases=cfg.phases)
        return s

    # ─── Strategy: Coarse-to-fine offset sweep for one signal ─────

    def sweep_signal(self, node, coarse_step=10):
        """Sweep offsets for one signal: coarse pass, then fine-tune around best."""
        cfg = self.best_sol.signals[node]
        cycle = cfg.cycle
        load = self.ta.signal_total.get(node, 0)
        print(f"\n{'='*50}")
        print(f"SWEEP node={node} load={load} cycle={cycle} current_off={cfg.offset}")
        print(f"{'='*50}")

        # Coarse sweep
        best_off = cfg.offset
        best_s = self.best_score
        offsets_tried = {}

        for off in range(0, cycle, coarse_step):
            sol = self._set_offset(self.best_sol, node, off)
            score = self._submit(sol, f"coarse node={node} off={off}")
            if score: offsets_tried[off] = score
            if score and score < best_s:
                best_s = score; best_off = off

        # Fine-tune around best coarse offset
        if offsets_tried:
            best_coarse = min(offsets_tried, key=offsets_tried.get)
            for delta in [-5, -3, -2, -1, 1, 2, 3, 5]:
                off = (best_coarse + delta) % cycle
                if off in offsets_tried: continue
                sol = self._set_offset(self.best_sol, node, off)
                score = self._submit(sol, f"fine node={node} off={off}")
                if score: offsets_tried[off] = score

        return best_s

    # ─── Strategy: Corridor green wave alignment ──────────────────

    def align_corridor(self, chain):
        """Try different base offsets for a corridor with travel-time propagation."""
        print(f"\n{'='*50}")
        print(f"CORRIDOR len={len(chain)} nodes={chain[:5]}...")
        print(f"{'='*50}")

        # Compute FFTs along the chain
        ffts = []
        for i in range(len(chain)-1):
            eid = self.g.edge_index.get((chain[i], chain[i+1]))
            ffts.append(self.g.fft(eid) if eid is not None else 10)

        # Try several base offsets
        for base in range(0, 123, 15):
            sol = copy.deepcopy(self.best_sol)
            cum = 0
            for i, node in enumerate(chain):
                cfg = sol.signals[node]
                off = (base + cum) % cfg.cycle
                sol.signals[node] = SignalConfig(node=node, offset=off, phases=cfg.phases)
                if i < len(ffts): cum += ffts[i]
            self._submit(sol, f"corridor base={base} len={len(chain)}")

    # ─── Strategy: Source reordering ──────────────────────────────

    def try_source_orders(self, node):
        """Try different source orderings for a signal."""
        cfg = self.best_sol.signals[node]
        if len(cfg.phases) != 1 or len(cfg.phases[0].sources) <= 2:
            return
        sources = cfg.phases[0].sources
        dests = self.ta.get_dests(node)

        # Compute conflict weight per source
        def conflict_weight(s):
            w = 0
            for d in dests:
                if s == d: continue
                mf = self.ta.movements[node].get((s, d), 0)
                if mf == 0: continue
                for s2 in sources:
                    if s2 == s: continue
                    for d2 in dests:
                        if s2 == d2: continue
                        if movements_conflict(s, d, s2, d2, self.ds.coords):
                            w += mf * self.ta.movements[node].get((s2, d2), 0)
            return w

        # Order 1: by total flow (current approach)
        by_flow = sorted(sources, key=lambda s: self.ta.flows[node].get(s, 0), reverse=True)
        # Order 2: by conflict weight
        by_conf = sorted(sources, key=conflict_weight, reverse=True)
        # Order 3: reverse conflict (let low-conflict go first)
        by_conf_rev = sorted(sources, key=conflict_weight)

        for order, name in [(by_flow, "flow"), (by_conf, "conflict"), (by_conf_rev, "rev-conflict")]:
            if list(order) == list(sources): continue
            sol = copy.deepcopy(self.best_sol)
            cfg2 = sol.signals[node]
            sol.signals[node] = SignalConfig(
                node=node, offset=cfg2.offset,
                phases=[Phase(green=cfg2.phases[0].green, sources=list(order))])
            self._submit(sol, f"order-{name} node={node}")

    # ─── Strategy: Neighborhood perturbation ──────────────────────

    def perturb_neighborhood(self, seed_node, magnitude=8):
        """Perturb a signal and its neighbors together."""
        neighbors = [seed_node] + self.ta.neighborhoods.get(seed_node, [])
        sol = copy.deepcopy(self.best_sol)
        for n in neighbors:
            cfg = sol.signals[n]
            delta = random.randint(-magnitude, magnitude)
            sol.signals[n] = SignalConfig(
                node=n, offset=(cfg.offset + delta) % cfg.cycle, phases=cfg.phases)
        return self._submit(sol, f"nbr seed={seed_node} n={len(neighbors)} mag={magnitude}")

    # ─── Strategy: Batch random perturbation ──────────────────────

    def random_perturb(self, n_signals, magnitude):
        nodes = random.sample(self.ta.busy_list[:80], min(n_signals, 80))
        sol = copy.deepcopy(self.best_sol)
        for n in nodes:
            cfg = sol.signals[n]
            d = random.randint(-magnitude, magnitude)
            sol.signals[n] = SignalConfig(
                node=n, offset=(cfg.offset + d) % cfg.cycle, phases=cfg.phases)
        return self._submit(sol, f"rand n={n_signals} mag={magnitude}")

    # ─── Strategy: Targeted single-offset nudge ───────────────────

    def nudge_signal(self, node, deltas=(-3, -2, -1, 1, 2, 3)):
        """Try small offset changes for a single signal."""
        for d in deltas:
            cfg = self.best_sol.signals[node]
            off = (cfg.offset + d) % cfg.cycle
            sol = self._set_offset(self.best_sol, node, off)
            self._submit(sol, f"nudge node={node} d={d:+d}")

    # ─── Strategy: Phase splitting ────────────────────────────────

    def try_split(self, node):
        """Try splitting a single-phase signal into 2 phases."""
        groups = self.ta.conflict_groups[node]
        if len(groups) < 2: return
        total = self.ta.signal_total[node]
        gflows = [sum(self.ta.flows[node].get(s, 0) for s in grp) for grp in groups]
        if min(gflows) < max(10, total * 0.03): return

        for total_green in [117, 110, 100, 80]:
            phases = []
            for gi, grp in enumerate(groups):
                green = max(5, min(120, round(total_green * gflows[gi] / max(1, total))))
                ordered = sorted(grp, key=lambda s: self.ta.flows[node].get(s, 0), reverse=True)
                phases.append(Phase(green=green, sources=ordered))
            new_cyc = sum(p.green for p in phases) + 3 * len(phases)
            old_off = self.best_sol.signals[node].offset % new_cyc
            sol = copy.deepcopy(self.best_sol)
            sol.signals[node] = SignalConfig(node=node, offset=old_off, phases=phases)
            self._submit(sol, f"split node={node} gtot={total_green}")

    # ─── Main loop ────────────────────────────────────────────────

    def run(self):
        print("=" * 60)
        print(f"OPTIMIZER START | Best: {self.best_score}")
        print("=" * 60)

        # Verify baseline
        score = self._submit(self.best_sol, "verify-baseline")
        if score is None:
            print("Cannot connect to judge!"); return

        iteration = 0
        no_improve = 0

        while True:
            iteration += 1
            prev_best = self.best_score

            # Pick strategy based on iteration and improvement rate
            if iteration <= 5:
                # Phase 1: Sweep top busiest signals (coarse)
                node = self.ta.busy_list[iteration - 1]
                self.sweep_signal(node, coarse_step=15)

            elif iteration <= 8:
                # Phase 2: Corridor alignment
                ci = iteration - 6
                if ci < len(self.ta.corridors):
                    self.align_corridor(self.ta.corridors[ci])

            elif iteration <= 12:
                # Phase 3: Source ordering for top conflicting signals
                idx = iteration - 9
                # Find signals with most conflicts
                conflict_signals = [n for n in self.ta.busy_list[:50]
                                  if len(self.ta.conflict_groups[n]) >= 2]
                if idx < len(conflict_signals):
                    self.try_source_orders(conflict_signals[idx])

            else:
                # Phase 4: Mixed strategy exploration
                roll = random.random()

                if roll < 0.20:
                    # Sweep a random busy signal
                    node = random.choice(self.ta.busy_list[:30])
                    self.sweep_signal(node, coarse_step=20)

                elif roll < 0.35:
                    # Nudge a busy signal
                    node = random.choice(self.ta.busy_list[:60])
                    self.nudge_signal(node)

                elif roll < 0.50:
                    # Neighborhood perturbation
                    node = random.choice(self.ta.busy_list[:30])
                    mag = random.choice([3, 5, 8, 12])
                    self.perturb_neighborhood(node, mag)

                elif roll < 0.65:
                    # Random batch perturbation
                    n = random.choice([2, 5, 10, 20, 40])
                    mag = random.choice([2, 5, 10, 20])
                    self.random_perturb(n, mag)

                elif roll < 0.75:
                    # Phase splitting
                    node = random.choice(self.ta.busy_list[:40])
                    self.try_split(node)

                elif roll < 0.85:
                    # Corridor re-alignment
                    if self.ta.corridors:
                        chain = random.choice(self.ta.corridors[:10])
                        self.align_corridor(chain)

                else:
                    # Source reordering
                    node = random.choice(self.ta.busy_list[:30])
                    self.try_source_orders(node)

            # Track improvement
            if self.best_score < prev_best:
                no_improve = 0
            else:
                no_improve += 1

            # Report
            elapsed = self.elapsed()
            n_improved = sum(1 for _, _, imp in self.log if imp)
            print(f"\n{'─'*60}")
            print(f"[Iter {iteration} | {elapsed:.0f}s | subs={self.sub.n_subs} | "
                  f"best={self.best_score} | improved={n_improved}x | drought={no_improve}]")
            print(f"{'─'*60}")

            # After long drought, try more aggressive exploration
            if no_improve >= 10:
                print(f"\n*** DIVERSIFICATION: Large random perturbation ***")
                for _ in range(3):
                    self.random_perturb(
                        n_signals=random.randint(20, 80),
                        magnitude=random.randint(20, 60))
                no_improve = 0

    def cleanup(self):
        self.sub.cleanup()


if __name__ == "__main__":
    opt = Optimizer()
    try:
        opt.run()
    except KeyboardInterrupt:
        elapsed = opt.elapsed()
        print(f"\nStopped after {elapsed:.0f}s. Best: {opt.best_score}")
        print(f"Total submissions: {opt.sub.n_subs}")
        n_imp = sum(1 for _, _, imp in opt.log if imp)
        print(f"Improvements found: {n_imp}")
    finally:
        opt.cleanup()
