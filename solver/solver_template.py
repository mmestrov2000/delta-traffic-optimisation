"""
Solver template — fill in the marked block with your optimization.

Inputs:
  - data files under data/
  - optional warm-start solution and flow data
Output:
  - one validated solution file at solutions/<name>.txt
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.conflict import ConflictTables  # noqa: E402
from src.io_utils import (  # noqa: E402
    Phase,
    SignalConfig,
    Solution,
    load_all,
    parse_solution,
    write_solution,
)
from src.validator import validate  # noqa: E402


def build_solution(ds, warm_start=None, flows=None) -> Solution:
    """
    Build the signal plan.

    Replace the body of this function with your optimizer. The skeleton
    below produces a valid (but trivial) plan: one phase per signal that
    bundles every incoming source with green=10s.

    Useful inputs you have available:
      ds.graph              - topology + adjacency
      ds.coords             - node coordinates
      ds.lights.nodes       - signalized node IDs (sorted)
      ds.trips.trips        - 5215 vehicle trips
      ds.closed.pairs       - closed (u,v) edges, window [1800,10000)
      conflicts             - per-node movement conflict matrix
      warm_start            - optional Solution from a previous run
      flows                 - optional dict loaded from flows.json
    """
    conflicts = ConflictTables(ds)  # noqa: F841 -- ready for use

    signals = {}
    for node in ds.lights.nodes:
        in_eids = ds.graph.in_edges.get(node, [])
        sources = sorted({ds.graph.edges[e].u for e in in_eids})
        if not sources:
            continue

        # ===================  TODO: build phases  =====================
        # Default fallback: single all-green phase. Replace this with a
        # smarter assignment that splits conflicting sources into
        # separate phases and tunes per-phase green to demand.
        phases = [Phase(green=120, sources=sources)]
        offset = 0
        # ===============================================================

        signals[node] = SignalConfig(node=node, offset=offset, phases=phases)
    return Solution(signals=signals)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="solutions/template.txt")
    ap.add_argument("--warm-start", default=None)
    ap.add_argument("--flows", default=None)
    args = ap.parse_args()

    ds = load_all(args.data)
    warm = parse_solution(args.warm_start) if args.warm_start else None
    flows = None
    if args.flows:
        with open(args.flows, "r", encoding="utf-8") as f:
            flows = json.load(f)

    sol = build_solution(ds, warm_start=warm, flows=flows)
    validate(sol, ds)
    write_solution(args.out, sol)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
