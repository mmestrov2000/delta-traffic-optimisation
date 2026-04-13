"""
CLI entrypoint for the simulator.

Examples:
  python -m src.run_sim --solution solutions/baseline.txt
  python -m src.run_sim --solution solutions/baseline.txt --viz
  python -m src.run_sim --solution solutions/baseline.txt --viz --speed 32
"""

from __future__ import annotations

import argparse
import os
import time

from .io_utils import load_all, parse_solution
from .simulator import Simulator
from .validator import validate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="data directory")
    ap.add_argument("--solution", required=True, help="solution .txt file")
    ap.add_argument("--viz", action="store_true", help="open pygame visualizer")
    ap.add_argument(
        "--speed", type=float, default=8.0,
        help="initial sim ticks/frame (float; <1 = slow motion, e.g. 0.25)",
    )
    ap.add_argument("--stats-out", default=None, help="write stats JSON here")
    args = ap.parse_args()

    print(f"loading data from {args.data} ...")
    ds = load_all(args.data)
    print(
        f"  nodes={ds.graph.n_nodes} edges={len(ds.graph.edges)} "
        f"lights={len(ds.lights.nodes)} trips={len(ds.trips.trips)}"
    )

    print(f"loading solution {args.solution} ...")
    sol = parse_solution(args.solution)
    validate(sol, ds)
    print("  solution OK")

    sim = Simulator(ds, sol)

    if args.viz:
        from .visualizer import Visualizer
        viz = Visualizer(sim)
        viz.speed = args.speed
        viz.run()
    else:
        t0 = time.time()
        last = t0
        while not sim.done:
            sim.step()
            if sim.t % 600 == 0:
                now = time.time()
                if now - last >= 1.0:
                    print(
                        f"  t={sim.t:5d}  dispatched={sim.stats.dispatched} "
                        f"arrived={sim.stats.arrived}"
                    )
                    last = now
        dt = time.time() - t0
        print(f"sim done in {dt:.1f}s")
        sim.stats.finalize()
        print(f"SCORE (total delay): {sim.score}")
        print(f"  arrived: {sim.stats.arrived}/{len(ds.trips.trips)}")
        print(f"  stuck:   {sim.stats.stuck}")
        print(f"  avg delay (arrived): {sim.stats.avg_delay_arrived:.1f}s")
        if args.stats_out:
            sim.stats.dump(args.stats_out)
            print(f"  stats written to {args.stats_out}")


if __name__ == "__main__":
    main()
