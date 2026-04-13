"""
Naive baseline: one phase per signal containing every incoming source,
green = 10s, offset = 0. Matches the example in problem_statement.pdf.

This exists to prove the infrastructure round-trip works:
  solver -> solution file -> validator -> simulator -> score.
"""

from __future__ import annotations

import os
import sys

# allow `python solver/baseline_uniform.py` from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.io_utils import (  # noqa: E402
    Phase,
    SignalConfig,
    Solution,
    load_all,
    write_solution,
)
from src.validator import validate  # noqa: E402


def build_baseline(ds) -> Solution:
    signals = {}
    for node in ds.lights.nodes:
        in_eids = ds.graph.in_edges.get(node, [])
        sources = sorted({ds.graph.edges[e].u for e in in_eids})
        if not sources:
            # signalized node with no incoming edges -- skip is invalid;
            # leave a dummy single phase with no sources (will fail validate),
            # but in the real data this never happens.
            continue
        phase = Phase(green=10, sources=sources)
        signals[node] = SignalConfig(node=node, offset=0, phases=[phase])
    return Solution(signals=signals)


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    project = os.path.dirname(here)
    data_dir = os.path.join(project, "data")
    out_path = os.path.join(project, "solutions", "baseline.txt")

    ds = load_all(data_dir)
    sol = build_baseline(ds)
    validate(sol, ds)
    write_solution(out_path, sol)
    print(f"wrote {out_path}  ({len(sol.signals)} signals)")


if __name__ == "__main__":
    main()
