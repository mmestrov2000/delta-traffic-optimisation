"""
Validate a Solution against the constraints in problem_statement.pdf:

- 341 lights, ascending node ID
- Every incoming direction to a signalized node appears in exactly one phase
- No source repeated, no extras
- 5 <= green <= 120
- 0 <= offset < cycle
"""

from __future__ import annotations

from typing import List

from .io_utils import Dataset, Solution


class ValidationError(Exception):
    pass


def validate(solution: Solution, ds: Dataset) -> None:
    light_nodes = ds.lights.nodes
    sol_nodes = sorted(solution.signals.keys())

    if len(sol_nodes) != len(light_nodes):
        raise ValidationError(
            f"Expected {len(light_nodes)} signals, got {len(sol_nodes)}"
        )
    if sol_nodes != light_nodes:
        missing = set(light_nodes) - set(sol_nodes)
        extra = set(sol_nodes) - set(light_nodes)
        raise ValidationError(
            f"Signal node mismatch. missing={sorted(missing)[:5]}... "
            f"extra={sorted(extra)[:5]}..."
        )

    for node in sol_nodes:
        sig = solution.signals[node]
        # Required incoming sources for this node
        in_eids = ds.graph.in_edges.get(node, [])
        required_sources: List[int] = sorted({ds.graph.edges[e].u for e in in_eids})

        seen: List[int] = []
        for pi, ph in enumerate(sig.phases):
            if not (5 <= ph.green <= 120):
                raise ValidationError(
                    f"node {node} phase {pi}: green={ph.green} out of [5,120]"
                )
            for s in ph.sources:
                if s in seen:
                    raise ValidationError(
                        f"node {node}: source {s} appears in multiple phases"
                    )
                if s not in required_sources:
                    raise ValidationError(
                        f"node {node}: source {s} is not an incoming neighbor"
                    )
                seen.append(s)

        missing_sources = set(required_sources) - set(seen)
        if missing_sources:
            raise ValidationError(
                f"node {node}: incoming sources missing from phases: {sorted(missing_sources)}"
            )

        cycle = sig.cycle
        if not (0 <= sig.offset < cycle):
            raise ValidationError(
                f"node {node}: offset {sig.offset} not in [0,{cycle})"
            )
