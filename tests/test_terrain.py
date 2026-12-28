import numpy as np
import pytest

from dronesar.exceptions import OutOfMapError
from dronesar.terrain import Terrain, TerrainType

def make_terrain(cell_size_m: float = 30) -> Terrain:
    elevations = np.array([
        [1000, 1100, 1200],
        [1300, 1400, 1500],
    ])
    terrain_types = np.array([
        [0, 1, 2],
        [3, 4, 0],
    ])
    return Terrain(elevations, terrain_types, cell_size_m)

@pytest.mark.parametrize("x_m, y_m, expected", [
    (75, 40, 1500),
    (10, 10, 1000)
])
def test_cell_elevation(x_m, y_m, expected):
    assert make_terrain().elevation_at(x_m, y_m) == expected

@pytest.mark.parametrize("x_m, y_m, expected", [
    (75, 40, TerrainType.FOREST),
    (10, 40, TerrainType.ROCK)
])
def test_cell_terrain_type(x_m, y_m, expected):
    assert make_terrain().type_at(x_m, y_m) == expected

@pytest.mark.parametrize("x_m, y_m, expected", [
    (29, 10, 1000),
    (30, 10, 1100),
    (70, 29, 1200),
    (70, 30, 1500)
])
def test_cell_borders(x_m, y_m, expected):
    assert make_terrain().elevation_at(x_m, y_m) == expected

@pytest.mark.parametrize("x_m, y_m", [(-1, 30), (100, 25), (50, -5), (45, 60)])
def test_point_outside_map(x_m, y_m):
    terrain = make_terrain()
    with pytest.raises(OutOfMapError):
        terrain.elevation_at(x_m, y_m)
    with pytest.raises(OutOfMapError):
        terrain.type_at(x_m, y_m)

@pytest.mark.parametrize("x_m, y_m, expected", [
    (0, 0, 1000),
    (89, 0, 1200),
    (0, 59, 1300),
    (89, 59, 1500)
])
def test_map_corners(x_m, y_m, expected):
    assert make_terrain().elevation_at(x_m, y_m) == expected

@pytest.mark.parametrize("cell_size_m, expected", [(30, 1000), (10, 1500)])
def test_cell_size_changes_cell(cell_size_m, expected):
    assert make_terrain(cell_size_m).elevation_at(25, 15) == expected

@pytest.mark.parametrize("cell_size_m", [0, -10])
def test_cell_size_must_be_positive(cell_size_m):
    with pytest.raises(ValueError):
        make_terrain(cell_size_m)

def test_grids_must_have_same_shape():
    with pytest.raises(ValueError):
        Terrain(np.zeros((2, 3)), np.zeros((3, 2)), 30)

def test_water_mask():
    expected = [
        [False, False, False],
        [False, True, False],
    ]
    assert np.array_equal(make_terrain().water_mask(), expected)

def test_cell_centers():
    x, y = make_terrain().cell_centers()
    assert np.array_equal(x, [[15, 45, 75], [15, 45, 75]])
    assert np.array_equal(y, [[15, 15, 15], [45, 45, 45]])