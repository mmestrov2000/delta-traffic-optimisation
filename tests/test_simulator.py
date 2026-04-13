"""
Micro-network sim sanity tests. Build tiny in-memory datasets and check
that vehicle counts and delays are sane.
"""

from src.io_utils import (
    ClosedEdges,
    Coords,
    Dataset,
    Edge,
    Graph,
    Lights,
    Phase,
    SignalConfig,
    Solution,
    Trip,
    Trips,
)
from src.simulator import Simulator


def _build_line():
    """1 -> 2 -> 3, both edges 100m, 1 lane, 36 km/h => fft=10s each."""
    edges = [
        Edge(eid=0, u=1, v=2, length=100, lanes=1, speed=36),
        Edge(eid=1, u=2, v=3, length=100, lanes=1, speed=36),
    ]
    g = Graph(
        n_nodes=3,
        edges=edges,
        out_edges={1: [0], 2: [1]},
        in_edges={2: [0], 3: [1]},
        edge_index={(1, 2): 0, (2, 3): 1},
    )
    coords = Coords(xy={1: (0, 0), 2: (100, 0), 3: (200, 0)})
    return Dataset(
        graph=g,
        coords=coords,
        lights=Lights(nodes=[]),
        trips=Trips(trips=[]),
        closed=ClosedEdges(pairs=[]),
    )


def test_single_vehicle_no_signals():
    ds = _build_line()
    ds.trips = Trips(trips=[Trip(departure=0, origin=1, dest=3)])
    sim = Simulator(ds, Solution(signals={}))
    sim.run()
    # Free-flow total = 10 + 10 = 20s. Delay should be 0.
    assert sim.stats.arrived == 1
    assert sim.stats.stuck == 0
    assert sim.score == 0


def test_signalized_one_phase_passes_vehicle():
    ds = _build_line()
    ds.lights = Lights(nodes=[2])
    ds.trips = Trips(trips=[Trip(departure=0, origin=1, dest=3)])
    sol = Solution(
        signals={
            2: SignalConfig(node=2, offset=0, phases=[Phase(green=10, sources=[1])])
        }
    )
    sim = Simulator(ds, sol)
    sim.run()
    assert sim.stats.arrived == 1
    # Vehicle arrives at the signal at t=10, which lands inside the 3-sec
    # yellow gap (cycle = 10 green + 3 yellow). It waits 3 seconds for the
    # next green window, so total delay should be exactly 3.
    assert sim.score == 3
