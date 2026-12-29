import pytest

from dronesar.exceptions import OutOfMapError
from dronesar.strategy import SearchStrategy, SpiralStrategy, StripStrategy

def take(strategy: SearchStrategy, n: int) -> list[tuple[float, float]]:
    return [strategy.next_waypoint(0, 0, None) for _ in range(n)]

def test_search_strategy_is_abstract():
    with pytest.raises(TypeError):
        SearchStrategy()

def test_strips_go_back_and_forth():
    strategy = StripStrategy(400, 300, 100)
    assert take(strategy, 6) == [(50, 50), (350, 50), (350, 150), (50, 150), (50, 250), (350, 250)]

def test_route_starts_again_after_last_point():
    points = take(StripStrategy(400, 300, 100), 12)
    assert points[6:] == points[:6]

def test_strips_are_evenly_spaced():
    points = take(StripStrategy(400, 110, 100), 4)
    assert [y for x, y in points] == pytest.approx([27.5, 27.5, 82.5, 82.5])

def test_spiral_grows_from_center():
    strategy = SpiralStrategy(500, 500, 1000, 1000, 100)
    assert take(strategy, 6) == [(500, 500), (600, 500), (600, 600), (400, 600), (400, 400), (700, 400)]

def test_spiral_reaches_edges_and_stays_on_map():
    points = take(SpiralStrategy(200, 500, 1000, 800, 100), 41)
    xs = [x for x, y in points]
    ys = [y for x, y in points]
    assert (min(xs), max(xs)) == (50, 950)
    assert (min(ys), max(ys)) == (50, 750)

def test_spiral_keeps_shape_after_reaching_edge():
    points = take(SpiralStrategy(200, 500, 1000, 1000, 100), 10)
    assert points[8:] == [(50, 300), (500, 300)]

@pytest.mark.parametrize("center_x_m, center_y_m", [(-1, 500), (1000, 500), (500, -1), (500, 1000)])
def test_spiral_center_outside_map(center_x_m, center_y_m):
    with pytest.raises(OutOfMapError):
        SpiralStrategy(center_x_m, center_y_m, 1000, 1000, 100)

@pytest.mark.parametrize("map_width_m, map_height_m, spacing_m", [
    (0, 300, 100),
    (400, 0, 100),
    (400, 300, 0),
    (400, 300, -10),
    (80, 300, 100),
    (400, 80, 100)
])
def test_invalid_sizes(map_width_m, map_height_m, spacing_m):
    with pytest.raises(ValueError):
        StripStrategy(map_width_m, map_height_m, spacing_m)
    with pytest.raises(ValueError):
        SpiralStrategy(10, 10, map_width_m, map_height_m, spacing_m)