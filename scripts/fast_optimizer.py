#!/usr/bin/env python3
"""
Fast focused optimizer. Targets offsets around bottleneck edges and closed edges.
Submits continuously. No wasted submissions.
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


def load_env():
    env = {}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')) as f:
        for line in f:
            line = line.strip()
            if '=' in line and not line.startswith('#'):
                k, v = line.split('=', 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


class Submitter:
    def __init__(self):
        self.env = load_env()
        self.driver = None
        self.logged_in = False
        self.n = 0

    def _start(self):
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

    def _login(self):
        if self.driver is None:
            self._start()
        try:
            self.driver.current_url
        except:
            self._start()

        d = self.driver
        d.get(LOGIN_URL)
        time.sleep(4)
        page = d.page_source
        if 'rate limit' in page.lower():
            m = re.search(r'(\d+)\s*seconds', page)
            wait = int(m.group(1)) + 15 if m else 320
            print(f"  RATE LIMITED login. Wait {wait}s...")
            time.sleep(wait)
            d.get(LOGIN_URL)
            time.sleep(4)

        d.find_element(By.ID, "email").send_keys(self.env['USER'])
        d.find_element(By.ID, "password").send_keys(self.env['PASSWORD'])
        for btn in d.find_elements(By.TAG_NAME, "button"):
            if 'sign in' in btn.text.strip().lower():
                btn.click(); break
        time.sleep(5)

        if 'rate limit' in d.page_source.lower():
            m = re.search(r'(\d+)\s*seconds', d.page_source)
            wait = int(m.group(1)) + 15 if m else 320
            print(f"  RATE LIMITED after login. Wait {wait}s...")
            time.sleep(wait)
            return self._login()

        if 'login' in d.current_url.lower():
            print("  LOGIN FAILED")
            return False
        self.logged_in = True
        print("  Login OK")
        return True

    def submit(self, path):
        if not self.logged_in and not self._login():
            return None
        d = self.driver
        d.get(TASK_URL)
        time.sleep(3)
        page = d.page_source
        init = len(re.findall(r'Delay[:\s]*[0-9,]+', page))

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
            return None

        fi[0].send_keys(os.path.abspath(path))
        time.sleep(1)
        for btn in d.find_elements(By.TAG_NAME, "button"):
            if btn.text.strip().lower() == 'submit':
                btn.click(); break

        rl_count = 0
        for attempt in range(25):
            time.sleep(3)
            page = d.page_source
            if 'rate limit' in page.lower():
                rl_count += 1
                if rl_count >= 3:
                    return None
                m = re.search(r'(\d+)\s*seconds', page)
                wait = int(m.group(1)) + 15 if m else 120
                print(f"  rate limit, wait {wait}s...")
                time.sleep(wait)
                d.get(TASK_URL)
                time.sleep(3)
                continue
            m = re.search(r'Completed.*?Delay[:\s]*([0-9,]+)', page, re.DOTALL)
            if m and attempt >= 1:
                self.n += 1
                return int(m.group(1).replace(',', ''))
            cur = len(re.findall(r'Delay[:\s]*[0-9,]+', page))
            if cur > init and attempt >= 2:
                matches = re.findall(r'Delay[:\s]*([0-9,]+)', page)
                if matches:
                    self.n += 1
                    return int(matches[0].replace(',', ''))
        return None

    def quit(self):
        if self.driver:
            try: self.driver.quit()
            except: pass


def main():
    ds = load_all('data')
    g = ds.graph
    router = Router(ds)
    signal_set = set(ds.lights.nodes)
    sub = Submitter()
    best_sol = parse_solution('solutions/best.txt')
    best_score = 378084
    os.makedirs('solutions/history', exist_ok=True)

    # Precompute flows
    print("Computing flows...")
    edge_flows = defaultdict(int)
    flows = defaultdict(lambda: defaultdict(int))
    for trip in ds.trips.trips:
        in_w = CLOSURE_START <= trip.departure < CLOSURE_END
        if in_w:
            route = router._dijkstra(trip.origin, trip.dest, exclude_closed=True)
            if route is None: route = router.route(trip.origin, trip.dest, trip.departure)
        else:
            route = router.route(trip.origin, trip.dest, trip.departure)
        if not route: continue
        for eid in route:
            e = g.edges[eid]
            edge_flows[eid] += 1
            if e.v in signal_set:
                flows[e.v][e.u] += 1

    # Find signals near closed edges
    closed_nodes = set()
    for u, v in ds.closed.pairs:
        closed_nodes.add(u)
        closed_nodes.add(v)
        # Add neighbors
        for eid in g.out_edges.get(u, []):
            closed_nodes.add(g.edges[eid].v)
        for eid in g.in_edges.get(v, []):
            closed_nodes.add(g.edges[eid].u)
        for eid in g.out_edges.get(v, []):
            closed_nodes.add(g.edges[eid].v)
        for eid in g.in_edges.get(u, []):
            closed_nodes.add(g.edges[eid].u)

    closure_signals = sorted(closed_nodes & signal_set)
    print(f"Signals near closed edges: {len(closure_signals)}")

    # Find bottleneck signals (on high flow/cap ratio edges)
    bottleneck_signals = set()
    for eid in range(len(g.edges)):
        e = g.edges[eid]
        cap = g.capacity(eid)
        flow = edge_flows.get(eid, 0)
        if cap > 0 and flow / cap > 50:
            if e.v in signal_set: bottleneck_signals.add(e.v)
            if e.u in signal_set: bottleneck_signals.add(e.u)
            # Also neighbors
            for eid2 in g.out_edges.get(e.v, []):
                nv = g.edges[eid2].v
                if nv in signal_set: bottleneck_signals.add(nv)
            for eid2 in g.in_edges.get(e.u, []):
                nu = g.edges[eid2].u
                if nu in signal_set: bottleneck_signals.add(nu)

    bottleneck_signals = sorted(bottleneck_signals)
    print(f"Signals near bottleneck edges: {len(bottleneck_signals)}")

    busy = sorted(ds.lights.nodes, key=lambda n: sum(flows[n].values()), reverse=True)

    # Focus signals = union of closure, bottleneck, top busy — sorted by flow desc
    focus_set = set(closure_signals + bottleneck_signals + busy[:30])
    focus = sorted(focus_set, key=lambda n: sum(flows[n].values()), reverse=True)
    print(f"Focus signals: {len(focus)}")

    def try_sol(sol, label):
        try: validate(sol, ds)
        except Exception as e:
            print(f"  INVALID {label}: {e}")
            return None
        nonlocal best_sol, best_score
        path = "/tmp/cand.txt"
        write_solution(path, sol)
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"[{ts} #{sub.n+1}] {label}...", end=" ", flush=True)
        score = sub.submit(path)
        if score is None:
            print("FAIL")
            return None
        delta = score - best_score
        if score < best_score:
            best_score = score
            best_sol = copy.deepcopy(sol)
            write_solution('solutions/best.txt', best_sol)
            write_solution(f'solutions/history/best_{score}.txt', best_sol)
            print(f"*** {score} (NEW BEST, -{-delta}) ***")
        else:
            print(f"{score} (+{delta})")
        return score

    print(f"\nStarting optimization. Best: {best_score}")
    print(f"{'='*60}\n")

    # ── Round 1: Sweep offsets for focus signals, step=30 ──
    print("--- Round 1: Quick offset sweep for focus signals ---")
    for node in focus[:20]:
        cfg = best_sol.signals[node]
        current_off = cfg.offset
        flow = sum(flows[node].values())
        print(f"\n  Node {node} (flow={flow}, current_off={current_off}):")
        results = {}
        for off in range(0, cfg.cycle, 30):
            s = copy.deepcopy(best_sol)
            s.signals[node] = SignalConfig(node=node, offset=off, phases=cfg.phases)
            score = try_sol(s, f"node={node} off={off}")
            if score: results[off] = score
        # Fine-tune around best coarse offset
        if results:
            best_off = min(results, key=results.get)
            for d in [-10, -5, -2, 2, 5, 10]:
                fine = (best_off + d) % cfg.cycle
                if fine not in results:
                    s = copy.deepcopy(best_sol)
                    s.signals[node] = SignalConfig(node=node, offset=fine, phases=cfg.phases)
                    score = try_sol(s, f"node={node} off={fine} (fine)")
                    if score: results[fine] = score

    # ── Round 2: Multi-signal perturbations around bottlenecks ─���
    print("\n--- Round 2: Bottleneck neighborhood perturbations ---")
    for trial in range(20):
        s = copy.deepcopy(best_sol)
        # Pick 2-8 focus signals and perturb
        n_sig = random.choice([2, 3, 5, 8])
        nodes = random.sample(focus[:30], min(n_sig, len(focus[:30])))
        mag = random.choice([3, 5, 8, 12, 20])
        for n in nodes:
            cfg = s.signals[n]
            d = random.randint(-mag, mag)
            s.signals[n] = SignalConfig(node=n, offset=(cfg.offset + d) % cfg.cycle, phases=cfg.phases)
        try_sol(s, f"perturb n={n_sig} mag={mag}")

    # ── Round 3: Coordinated offset shifts ──
    print("\n--- Round 3: Shift all offsets by constant ---")
    for shift in [1, 2, 3, 5, 10, -1, -2, -3, -5, -10]:
        s = copy.deepcopy(best_sol)
        for n in ds.lights.nodes:
            cfg = s.signals[n]
            s.signals[n] = SignalConfig(node=n, offset=(cfg.offset + shift) % cfg.cycle, phases=cfg.phases)
        try_sol(s, f"global shift={shift:+d}")

    # ── Round 4: Continuous random search ──
    print("\n--- Round 4: Continuous exploration ---")
    no_improve = 0
    while True:
        prev = best_score
        roll = random.random()

        if roll < 0.3:
            # Offset nudge for random focus signal
            node = random.choice(focus[:20])
            d = random.choice([-5, -3, -2, -1, 1, 2, 3, 5])
            s = copy.deepcopy(best_sol)
            cfg = s.signals[node]
            s.signals[node] = SignalConfig(node=node, offset=(cfg.offset + d) % cfg.cycle, phases=cfg.phases)
            try_sol(s, f"nudge n={node} d={d:+d}")
        elif roll < 0.6:
            # Multi-signal perturb
            n_sig = random.choice([2, 4, 8, 15, 30])
            mag = random.choice([2, 5, 10, 20])
            nodes = random.sample(focus[:40], min(n_sig, len(focus[:40])))
            s = copy.deepcopy(best_sol)
            for n in nodes:
                cfg = s.signals[n]
                d = random.randint(-mag, mag)
                s.signals[n] = SignalConfig(node=n, offset=(cfg.offset + d) % cfg.cycle, phases=cfg.phases)
            try_sol(s, f"multi-perturb n={n_sig} mag={mag}")
        elif roll < 0.8:
            # Sweep one signal
            node = random.choice(focus[:20])
            cfg = best_sol.signals[node]
            for off in range(0, cfg.cycle, 30):
                s = copy.deepcopy(best_sol)
                s.signals[node] = SignalConfig(node=node, offset=off, phases=cfg.phases)
                try_sol(s, f"sweep n={node} off={off}")
        else:
            # Large random shake
            n_sig = random.randint(10, 50)
            mag = random.randint(5, 30)
            nodes = random.sample(list(signal_set), min(n_sig, len(signal_set)))
            s = copy.deepcopy(best_sol)
            for n in nodes:
                cfg = s.signals[n]
                d = random.randint(-mag, mag)
                s.signals[n] = SignalConfig(node=n, offset=(cfg.offset + d) % cfg.cycle, phases=cfg.phases)
            try_sol(s, f"shake n={n_sig} mag={mag}")

        if best_score < prev:
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= 20:
            print("\n*** LARGE DIVERSIFICATION ***")
            for _ in range(5):
                n_sig = random.randint(30, 100)
                mag = random.randint(20, 60)
                nodes = random.sample(list(signal_set), min(n_sig, len(signal_set)))
                s = copy.deepcopy(best_sol)
                for n in nodes:
                    cfg = s.signals[n]
                    d = random.randint(-mag, mag)
                    s.signals[n] = SignalConfig(node=n, offset=(cfg.offset + d) % cfg.cycle, phases=cfg.phases)
                try_sol(s, f"diversify n={n_sig} mag={mag}")
            no_improve = 0


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
