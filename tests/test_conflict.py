from src.conflict import _segments_properly_cross, movements_conflict
from src.io_utils import Coords


def test_segments_cross_basic():
    # X shape
    assert _segments_properly_cross((0, 0), (10, 10), (0, 10), (10, 0))
    # Parallel
    assert not _segments_properly_cross((0, 0), (10, 0), (0, 1), (10, 1))
    # T-junction touching at endpoint -- not "proper"
    assert not _segments_properly_cross((0, 0), (10, 0), (5, 0), (5, 10))


def test_shared_approach_no_conflict():
    coords = Coords(xy={1: (0, 0), 2: (10, 10), 3: (0, 10), 4: (10, 0)})
    # share src=1
    assert not movements_conflict(1, 2, 1, 3, coords)
    # share dst=2
    assert not movements_conflict(1, 2, 3, 2, coords)


def test_crossing_movements_conflict():
    coords = Coords(xy={1: (0, 0), 2: (10, 10), 3: (0, 10), 4: (10, 0)})
    assert movements_conflict(1, 2, 3, 4, coords)
