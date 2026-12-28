import numpy as np
import pytest

from dronesar.exceptions import OutOfMapError
from dronesar.report import GpsReport, Report
from dronesar.terrain import Terrain, TerrainType

def make_terrain() -> Terrain:
    elevations = np.zeros((3, 4))
    terrain_types = np.full((3, 4), TerrainType.FOREST.value)
    terrain_types[2, 0] = TerrainType.WATER.value
    return Terrain(elevations, terrain_types, 30)

def test_report_is_abstract():
    with pytest.raises(TypeError):
        Report()

@pytest.mark.parametrize("x_m, y_m, expected", [
    (75, 15, (0, 2)),
    (105, 75, (2, 3)),
    (55, 55, (1, 1))
])
def test_best_cell_contains_gps_point(x_m, y_m, expected):
    probability_map = GpsReport(x_m, y_m, 30).create_map(make_terrain())
    assert probability_map.best_cell() == expected

def test_chance_drops_with_distance():
    probability_map = GpsReport(45, 45, 30).create_map(make_terrain())
    center = probability_map.probability_at(1, 1)
    one_cell_away = probability_map.probability_at(1, 2)
    two_cells_away = probability_map.probability_at(1, 3)
    assert one_cell_away / center == pytest.approx(np.exp(-0.5))
    assert two_cells_away / center == pytest.approx(np.exp(-2))

def test_worse_accuracy_spreads_chance():
    accurate = GpsReport(45, 45, 30).create_map(make_terrain())
    inaccurate = GpsReport(45, 45, 90).create_map(make_terrain())
    assert inaccurate.probability_at(1, 1) < accurate.probability_at(1, 1)
    assert inaccurate.probability_at(1, 3) > accurate.probability_at(1, 3)

def test_water_has_no_chance():
    probability_map = GpsReport(15, 75, 30).create_map(make_terrain())
    assert probability_map.probability_at(2, 0) == 0
    assert probability_map.probability_at(1, 0) > 0

@pytest.mark.parametrize("x_m, y_m", [(-10, 15), (130, 15), (15, -10), (15, 95)])
def test_gps_point_outside_map(x_m, y_m):
    report = GpsReport(x_m, y_m, 30)
    with pytest.raises(OutOfMapError):
        report.create_map(make_terrain())

@pytest.mark.parametrize("accuracy_m", [0, -10])
def test_accuracy_must_be_positive(accuracy_m):
    with pytest.raises(ValueError):
        GpsReport(45, 45, accuracy_m)