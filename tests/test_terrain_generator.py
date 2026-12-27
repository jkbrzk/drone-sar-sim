import pytest

from dronesar.exceptions import OutOfMapError
from dronesar.terrain import TerrainType
from dronesar.terrain_generator import generate_terrain

def test_same_seed_same_terrain():
    terrain_1 = generate_terrain(40, 50, 30, 1)
    terrain_2 = generate_terrain(40, 50, 30, 1)
    assert terrain_1.elevation_at(500, 300) == terrain_2.elevation_at(500, 300)
    assert terrain_1.elevation_at(100, 200) == terrain_2.elevation_at(100, 200)
    assert terrain_1.elevation_at(140, 250) == terrain_2.elevation_at(140, 250)

def test_different_seed_different_terrain():
    terrain_1 = generate_terrain(40, 50, 30, 1)
    terrain_2 = generate_terrain(40, 50, 30, 2)
    assert terrain_1.elevation_at(500, 300) != terrain_2.elevation_at(500, 300)
    assert terrain_1.elevation_at(100, 200) != terrain_2.elevation_at(100, 200)
    assert terrain_1.elevation_at(140, 250) != terrain_2.elevation_at(140, 250)

def test_appropriate_map_size():
    terrain = generate_terrain(20, 40, 30, 1)
    terrain.elevation_at(1199, 599)
    with pytest.raises(OutOfMapError):
        terrain.elevation_at(1200, 0)
    with pytest.raises(OutOfMapError):
            terrain.elevation_at(0, 600)

def test_lake_on_the_map():
    terrain = generate_terrain(20, 40, 30, 1)
    count = 0
    for row in range(20):
        for col in range(40):
            if terrain.type_at(col * 30, row * 30) == TerrainType.WATER:
                 count += 1
    assert count > 0