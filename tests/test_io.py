import os
import tempfile

from src.io_utils import (
    Phase,
    SignalConfig,
    Solution,
    load_all,
    parse_solution,
    write_solution,
)

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def test_load_all():
    ds = load_all(DATA)
    assert ds.graph.n_nodes == 1717
    assert len(ds.graph.edges) == 3535
    assert len(ds.lights.nodes) == 341
    assert len(ds.trips.trips) == 5215
    assert len(ds.closed.pairs) > 0
    assert len(ds.coords.xy) == 1717


def test_solution_roundtrip():
    sig = SignalConfig(node=86, offset=0, phases=[Phase(green=10, sources=[100, 451, 700])])
    sol = Solution(signals={86: sig})
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sol.txt")
        write_solution(path, sol)
        back = parse_solution(path)
        assert 86 in back.signals
        b = back.signals[86]
        assert b.offset == 0
        assert len(b.phases) == 1
        assert b.phases[0].green == 10
        assert b.phases[0].sources == [100, 451, 700]
