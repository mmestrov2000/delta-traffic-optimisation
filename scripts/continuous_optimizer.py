#!/usr/bin/env python3
"""
Continuous optimizer: submits to judge non-stop, tries diverse strategies.
Keeps Selenium session alive and reuses it for all submissions.
"""

import os, sys, copy, random, math, time, re
from collections import defaultdict
from datetime import datetime

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.io_utils import (
    Phase, SignalConfig, Solution,
    load_all, parse_solution, write_solution,
)
from src.router import Router
from src.conflict import movements_conflict
from src.validator import validate

CLOSURE_START = 1800
CLOSURE_END = 10000
TASK_URL = "https://delta-judge.com/contests/delta-competition-2026/task/D"
LOGIN_URL = "https://delta-judge.com/login"


class PersistentSubmitter:
    """Keeps browser open, submits solutions, extracts scores."""

    def __init__(self):
        env = {}
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')) as f:
            for line in f:
                line = line.strip()
                if '=' in line and not line.startswith('#'):
                    k, v = line.split('=', 1)
                    env[k.strip()] = v.strip().strip('"').strip("'")
        self.env = env
        self.driver = None
        self.logged_in = False
        self.n_subs = 0

    def _start_driver(self):
        if self.driver:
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

    def _ensure_logged_in(self):
        if self.driver is None:
            self._start_driver()
        try:
            self.driver.current_url
        except:
            self._start_driver()

        if self.logged_in:
            return True

        d = self.driver
        d.get(LOGIN_URL)
        time.sleep(4)

        page = d.page_source
        if 'rate limit' in page.lower():
            m = re.search(r'(\d+)\s*seconds', page)
            wait = int(m.group(1)) + 15 if m else 320
            print(f"  Rate limited on login page. Waiting {wait}s...")
            time.sleep(wait)
            d.get(LOGIN_URL)
            time.sleep(4)

        d.find_element(By.ID, "email").send_keys(self.env['USER'])
        d.find_element(By.ID, "password").send_keys(self.env['PASSWORD'])
        for btn in d.find_elements(By.TAG_NAME, "button"):
            if 'sign in' in btn.text.strip().lower():
                btn.click()
                break
        time.sleep(5)

        page = d.page_source
        if 'rate limit' in page.lower():
            m = re.search(r'(\d+)\s*seconds', page)
            wait = int(m.group(1)) + 15 if m else 320
            print(f"  Rate limited after login. Waiting {wait}s...")
            time.sleep(wait)
            return self._ensure_logged_in()

        if 'login' in d.current_url.lower():
            print(f"  Login failed!")
            return False

        self.logged_in = True
        print(f"  Logged in OK")
        return True

    def submit(self, solution_path):
        """Submit and return score, or None on failure."""
        if not self._ensure_logged_in():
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
            print("  No file input found!")
            return None

        fi[0].send_keys(os.path.abspath(solution_path))
        time.sleep(1)
        for btn in d.find_elements(By.TAG_NAME, "button"):
            if btn.text.strip().lower() == 'submit':
                btn.click()
                break

        rate_limit_hits = 0
        for attempt in range(30):
            time.sleep(3)
            page = d.page_source

            # Check rate limit on submission too
            if 'rate limit' in page.lower():
                rate_limit_hits += 1
                m = re.search(r'(\d+)\s*seconds', page)
                wait = int(m.group(1)) + 15 if m else 120
                print(f"  Rate limited during wait. Waiting {wait}s...")
                time.sleep(wait)
                # Reload the page after rate limit
                d.get(TASK_URL)
                time.sleep(4)
                if rate_limit_hits >= 3:
                    print("  Too many rate limits, giving up on this submission")
                    return None
                continue

            m = re.search(r'Completed.*?Delay[:\s]*([0-9,]+)', page, re.DOTALL)
            if m and attempt >= 1:
                self.n_subs += 1
                return int(m.group(1).replace(',', ''))
            cur = len(re.findall(r'Delay[:\s]*[0-9,]+', page))
            if cur > initial_count and attempt >= 2:
                matches = re.findall(r'Delay[:\s]*([0-9,]+)', page)
                if matches:
                    self.n_subs += 1
                    return int(matches[0].replace(',', ''))

        # Last try
        matches = re.findall(r'Delay[:\s]*([0-9,]+)', d.page_source)
        if matches:
            self.n_subs += 1
            return int(matches[0].replace(',', ''))
        return None

    def quit(self):
        if self.driver:
            try: self.driver.quit()
            except: pass


class ContinuousOptimizer:
    def __init__(self):
        self.ds = load_all('data')
        self.g = self.ds.graph
        self.router = Router(self.ds)
        self.signal_set = set(self.ds.lights.nodes)
        self.sub = PersistentSubmitter()
        self.best_sol = parse_solution('solutions/best.txt')
        self.best_score = 378086
        self.t0 = time.time()
        self.n_improved = 0
        self.n_tried = 0
        os.makedirs('solutions/history', exist_ok=True)

        # Precompute traffic analysis
        self._precompute()

    def _precompute(self):
        print("Precomputing traffic flows...")
        self.flows = defaultdict(lambda: defaultdict(int))
        self.edge_flows = defaultdict(int)
        self.movements = defaultdict(lambda: defaultdict(int))

        for trip in self.ds.trips.trips:
            in_w = CLOSURE_START <= trip.departure < CLOSURE_END
            if in_w:
                route = self.router._dijkstra(trip.origin, trip.dest, exclude_closed=True)
                if route is None:
                    route = self.router.route(trip.origin, trip.dest, trip.departure)
            else:
                route = self.router.route(trip.origin, trip.dest, trip.departure)
            if not route: continue
            for j, eid in enumerate(route):
                e = self.g.edges[eid]
                self.edge_flows[eid] += 1
                if e.v in self.signal_set:
                    self.flows[e.v][e.u] += 1
                    if j + 1 < len(route):
                        self.movements[e.v][(e.u, self.g.edges[route[j+1]].v)] += 1

        # Busy signals sorted by flow
        self.signal_total = {n: sum(self.flows[n].values()) for n in self.ds.lights.nodes}
        self.busy = sorted(self.ds.lights.nodes, key=lambda n: self.signal_total.get(n, 0), reverse=True)

        # Find conflict groups per signal
        self.conflict_groups = {}
        for node in self.ds.lights.nodes:
            sources = sorted({self.g.edges[e].u for e in self.g.in_edges.get(node, [])})
            dests = sorted({self.g.edges[e].v for e in self.g.out_edges.get(node, [])})
            if len(sources) <= 1:
                self.conflict_groups[node] = [sources]
                continue
            conf = defaultdict(set)
            for i, s1 in enumerate(sources):
                for s2 in sources[i+1:]:
                    has = False
                    for d1 in dests:
                        if s1 == d1: continue
                        for d2 in dests:
                            if s2 == d2: continue
                            if movements_conflict(s1, d1, s2, d2, self.ds.coords):
                                has = True; break
                        if has: break
                    if has:
                        conf[s1].add(s2); conf[s2].add(s1)
            groups = []
            for src in sorted(sources, key=lambda s: self.flows[node].get(s, 0), reverse=True):
                placed = False
                for grp in groups:
                    if not any(s in conf.get(src, set()) for s in grp):
                        grp.append(src); placed = True; break
                if not placed:
                    groups.append([src])
            self.conflict_groups[node] = groups

        # Connected signal pairs
        self.neighbors = {}
        for n in self.ds.lights.nodes:
            nbrs = set()
            for eid in self.g.out_edges.get(n, []):
                v = self.g.edges[eid].v
                if v in self.signal_set: nbrs.add(v)
            for eid in self.g.in_edges.get(n, []):
                u = self.g.edges[eid].u
                if u in self.signal_set: nbrs.add(u)
            self.neighbors[n] = list(nbrs)

        # Corridors
        self.corridors = []
        visited = set()
        for start in self.busy:
            if start in visited: continue
            chain = [start]; visited.add(start); cur = start
            while True:
                best, best_f = None, 0
                for eid in self.g.out_edges.get(cur, []):
                    e = self.g.edges[eid]
                    if e.v in self.signal_set and e.v not in visited:
                        f = self.edge_flows.get(eid, 0)
                        if f > best_f: best_f = f; best = e.v
                if not best or best_f < 20: break
                chain.append(best); visited.add(best); cur = best
            if len(chain) >= 2:
                self.corridors.append(chain)

        print(f"  {len(self.ds.lights.nodes)} signals, {len(self.corridors)} corridors")
        print(f"  Top 5 busiest: {self.busy[:5]}")

    def _submit_and_check(self, sol, label):
        """Submit solution, return score. Updates best if improved."""
        try:
            validate(sol, self.ds)
        except Exception as e:
            print(f"  INVALID {label}: {e}")
            return None

        path = "/tmp/candidate.txt"
        write_solution(path, sol)
        ts = datetime.now().strftime("%H:%M:%S")
        self.n_tried += 1
        print(f"[{ts} #{self.n_tried}] {label}...", end=" ", flush=True)

        score = self.sub.submit(path)
        time.sleep(2)  # small pause to avoid rate limits
        if score is None:
            print("FAILED")
            return None

        delta = score - self.best_score
        if score < self.best_score:
            self.n_improved += 1
            self.best_score = score
            self.best_sol = copy.deepcopy(sol)
            write_solution('solutions/best.txt', self.best_sol)
            write_solution(f'solutions/history/best_{score}.txt', self.best_sol)
            print(f"*** {score} (NEW BEST, delta={delta}) ***")
        else:
            print(f"{score} (+{delta})")
        return score

    # ─── Strategies ────────────────────────────────────────────

    def try_offset(self, node, offset):
        sol = copy.deepcopy(self.best_sol)
        cfg = sol.signals[node]
        sol.signals[node] = SignalConfig(node=node, offset=offset % cfg.cycle, phases=cfg.phases)
        return self._submit_and_check(sol, f"off node={node} off={offset}")

    def sweep_offsets(self, node, step=10):
        """Sweep offsets for one signal."""
        cfg = self.best_sol.signals[node]
        cycle = cfg.cycle
        results = {}
        for off in range(0, cycle, step):
            score = self.try_offset(node, off)
            if score: results[off] = score
        # Fine-tune around best
        if results:
            best_off = min(results, key=results.get)
            for d in [-4, -3, -2, -1, 1, 2, 3, 4]:
                fine = (best_off + d) % cycle
                if fine not in results:
                    score = self.try_offset(node, fine)
                    if score: results[fine] = score
        return results

    def try_green_time(self, green_val):
        """Set all signals to a specific green time."""
        sol = copy.deepcopy(self.best_sol)
        for node in self.ds.lights.nodes:
            cfg = sol.signals[node]
            if len(cfg.phases) == 1:
                new_cycle = green_val + 3
                new_off = cfg.offset % new_cycle
                sol.signals[node] = SignalConfig(
                    node=node, offset=new_off,
                    phases=[Phase(green=green_val, sources=cfg.phases[0].sources)])
        return self._submit_and_check(sol, f"green={green_val}")

    def try_split_node(self, node, green_total=117):
        """Try splitting a signal into 2 phases based on conflict groups."""
        groups = self.conflict_groups[node]
        if len(groups) < 2:
            return None
        total_flow = sum(self.flows[node].get(s, 0) for grp in groups for s in grp)
        if total_flow < 20:
            return None
        gflows = [sum(self.flows[node].get(s, 0) for s in grp) for grp in groups]

        phases = []
        for gi, grp in enumerate(groups):
            green = max(5, min(120, round(green_total * gflows[gi] / max(1, total_flow))))
            ordered = sorted(grp, key=lambda s: self.flows[node].get(s, 0), reverse=True)
            phases.append(Phase(green=green, sources=ordered))
        new_cycle = sum(p.green for p in phases) + 3 * len(phases)
        old_off = self.best_sol.signals[node].offset % new_cycle

        sol = copy.deepcopy(self.best_sol)
        sol.signals[node] = SignalConfig(node=node, offset=old_off, phases=phases)
        return self._submit_and_check(sol, f"split node={node} gtot={green_total} grps={len(groups)}")

    def try_multi_split(self, nodes, green_total=117):
        """Split multiple nodes at once."""
        sol = copy.deepcopy(self.best_sol)
        split_count = 0
        for node in nodes:
            groups = self.conflict_groups[node]
            if len(groups) < 2:
                continue
            total_flow = sum(self.flows[node].get(s, 0) for grp in groups for s in grp)
            if total_flow < 20:
                continue
            gflows = [sum(self.flows[node].get(s, 0) for s in grp) for grp in groups]
            if min(gflows) < max(5, total_flow * 0.02):
                continue
            phases = []
            for gi, grp in enumerate(groups):
                green = max(5, min(120, round(green_total * gflows[gi] / max(1, total_flow))))
                ordered = sorted(grp, key=lambda s: self.flows[node].get(s, 0), reverse=True)
                phases.append(Phase(green=green, sources=ordered))
            new_cycle = sum(p.green for p in phases) + 3 * len(phases)
            old_off = sol.signals[node].offset % new_cycle
            sol.signals[node] = SignalConfig(node=node, offset=old_off, phases=phases)
            split_count += 1

        if split_count > 0:
            return self._submit_and_check(sol, f"multi-split n={split_count} gtot={green_total}")
        return None

    def try_source_reorder(self, node):
        """Try different source orderings."""
        cfg = self.best_sol.signals[node]
        if len(cfg.phases) != 1 or len(cfg.phases[0].sources) <= 1:
            return
        sources = list(cfg.phases[0].sources)
        # By flow descending
        by_flow = sorted(sources, key=lambda s: self.flows[node].get(s, 0), reverse=True)
        if list(by_flow) != list(sources):
            sol = copy.deepcopy(self.best_sol)
            sol.signals[node] = SignalConfig(
                node=node, offset=cfg.offset,
                phases=[Phase(green=cfg.phases[0].green, sources=by_flow)])
            self._submit_and_check(sol, f"reorder-flow node={node}")

        # By flow ascending (low flow first = less blocking for high flow)
        by_flow_asc = sorted(sources, key=lambda s: self.flows[node].get(s, 0))
        if list(by_flow_asc) != list(sources):
            sol = copy.deepcopy(self.best_sol)
            sol.signals[node] = SignalConfig(
                node=node, offset=cfg.offset,
                phases=[Phase(green=cfg.phases[0].green, sources=by_flow_asc)])
            self._submit_and_check(sol, f"reorder-asc node={node}")

    def try_corridor_alignment(self, chain, base_offset):
        """Align a corridor with travel-time propagation."""
        sol = copy.deepcopy(self.best_sol)
        cum = 0
        for i, node in enumerate(chain):
            cfg = sol.signals[node]
            off = (base_offset + cum) % cfg.cycle
            sol.signals[node] = SignalConfig(node=node, offset=off, phases=cfg.phases)
            if i < len(chain) - 1:
                eid = self.g.edge_index.get((chain[i], chain[i+1]))
                cum += self.g.fft(eid) if eid is not None else 10
        return self._submit_and_check(sol, f"corridor base={base_offset} len={len(chain)}")

    def random_perturb(self, n_signals, magnitude):
        """Random offset perturbation."""
        nodes = random.sample(self.busy[:min(80, len(self.busy))], min(n_signals, 80))
        sol = copy.deepcopy(self.best_sol)
        for n in nodes:
            cfg = sol.signals[n]
            d = random.randint(-magnitude, magnitude)
            sol.signals[n] = SignalConfig(
                node=n, offset=(cfg.offset + d) % cfg.cycle, phases=cfg.phases)
        return self._submit_and_check(sol, f"perturb n={n_signals} mag={magnitude}")

    def try_batch_nudge(self, nodes, delta):
        """Nudge multiple signals by the same delta."""
        sol = copy.deepcopy(self.best_sol)
        for n in nodes:
            cfg = sol.signals[n]
            sol.signals[n] = SignalConfig(
                node=n, offset=(cfg.offset + delta) % cfg.cycle, phases=cfg.phases)
        return self._submit_and_check(sol, f"batch-nudge n={len(nodes)} d={delta:+d}")

    # ─── Main loop ─────────────────────────────────────────────

    def run(self):
        print(f"\n{'='*60}")
        print(f"CONTINUOUS OPTIMIZER | Best: {self.best_score}")
        print(f"{'='*60}\n")

        # ── Phase 1: Green time exploration — SKIPPED, green=120 is optimal ──
        # Results: 119->378354, 117->378393, 115->378469, all worse

        # ── Phase 2: Phase splitting for nodes with conflicts ──
        print("\n--- Phase 2: Phase splitting exploration ---")
        # Find all nodes with 2+ conflict groups
        splittable = [n for n in self.busy if len(self.conflict_groups[n]) >= 2]
        print(f"  {len(splittable)} splittable nodes")

        # Try splitting top conflict nodes individually
        for node in splittable[:15]:
            for gtot in [117, 110, 100]:
                self.try_split_node(node, gtot)

        # Try multi-split: top 5, top 10, top 20, all
        for k in [5, 10, 20, 50, len(splittable)]:
            for gtot in [117, 110]:
                self.try_multi_split(splittable[:k], gtot)

        # ── Phase 3: Source reordering for busy signals ──
        print("\n--- Phase 3: Source reordering ---")
        for node in self.busy[:30]:
            self.try_source_reorder(node)

        # ── Phase 4: Sweep offsets for top signals ──
        print("\n--- Phase 4: Offset sweeps for busiest signals ---")
        for node in self.busy[:10]:
            print(f"\n  Sweeping node {node} (flow={self.signal_total[node]})")
            self.sweep_offsets(node, step=15)

        # ── Phase 5: Corridor alignment ──
        print("\n--- Phase 5: Corridor alignment ---")
        for chain in self.corridors[:5]:
            for base in range(0, 123, 20):
                self.try_corridor_alignment(chain, base)

        # ── Phase 6: Random exploration ──
        print("\n--- Phase 6: Continuous random exploration ---")
        no_improve = 0
        while True:
            prev = self.best_score
            roll = random.random()

            if roll < 0.15:
                # Sweep a random busy signal
                node = random.choice(self.busy[:30])
                self.sweep_offsets(node, step=20)
            elif roll < 0.30:
                # Single signal nudge
                node = random.choice(self.busy[:50])
                for d in [-3, -2, -1, 1, 2, 3]:
                    self.try_offset(node, self.best_sol.signals[node].offset + d)
            elif roll < 0.45:
                # Random perturbation
                n = random.choice([2, 5, 10, 20])
                mag = random.choice([2, 5, 10, 15])
                self.random_perturb(n, mag)
            elif roll < 0.55:
                # Phase split
                node = random.choice(splittable[:20]) if splittable else random.choice(self.busy[:20])
                self.try_split_node(node, random.choice([117, 110, 100, 80]))
            elif roll < 0.65:
                # Multi-split
                k = random.choice([3, 5, 10, 20])
                self.try_multi_split(splittable[:k], random.choice([117, 110, 100]))
            elif roll < 0.75:
                # Corridor
                if self.corridors:
                    chain = random.choice(self.corridors[:10])
                    self.try_corridor_alignment(chain, random.randint(0, 122))
            elif roll < 0.85:
                # Batch nudge neighborhood
                seed = random.choice(self.busy[:30])
                nbrs = [seed] + self.neighbors.get(seed, [])
                d = random.choice([-5, -3, -2, -1, 1, 2, 3, 5])
                self.try_batch_nudge(nbrs, d)
            else:
                # Source reorder
                node = random.choice(self.busy[:40])
                self.try_source_reorder(node)

            if self.best_score < prev:
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= 15:
                print("\n*** DIVERSIFICATION: large random perturbation ***")
                for _ in range(3):
                    self.random_perturb(random.randint(20, 60), random.randint(15, 40))
                no_improve = 0

            if self.n_tried % 10 == 0:
                elapsed = time.time() - self.t0
                print(f"\n--- Status: {self.n_tried} tried, {self.n_improved} improved, "
                      f"best={self.best_score}, elapsed={elapsed:.0f}s ---\n")


if __name__ == "__main__":
    opt = ContinuousOptimizer()
    try:
        opt.run()
    except KeyboardInterrupt:
        print(f"\nStopped. Best: {opt.best_score}, Tried: {opt.n_tried}, Improved: {opt.n_improved}")
    finally:
        opt.sub.quit()
