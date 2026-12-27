import numpy as np
from dronesar.terrain import Terrain, TerrainType

def generate_terrain(rows: int, cols: int, cell_size_m: float, seed: int) -> Terrain:
    x, y = np.meshgrid(np.arange(cols) * cell_size_m, np.arange(rows) * cell_size_m)
    elevations = np.full((rows, cols), 1200.0)
    rng = np.random.default_rng(seed)
    for _ in range(5):
        center_x = rng.uniform(0, cols * cell_size_m)
        center_y = rng.uniform(0, rows * cell_size_m)
        d_square = (x - center_x)**2 + (y - center_y)**2
        hill_width = rng.uniform(300, 700)
        hill_height = rng.uniform(300, 900)
        elevations += hill_height * np.exp(-d_square/(2*hill_width**2))
    low_cells = np.argwhere(elevations <= np.median(elevations))
    row, col = rng.choice(low_cells)
    center_lake_x = col * cell_size_m
    center_lake_y = row * cell_size_m
    lake_r = 200
    lake_d_square = (x - center_lake_x)**2 + (y - center_lake_y)**2
    lake = lake_d_square <= lake_r**2
    elevations[lake] = elevations[lake].min()

    terrain_types = np.zeros((rows, cols), dtype = int)
    terrain_types[elevations >= 1500] = TerrainType.DWARF_PINE.value
    terrain_types[elevations >= 1700] = TerrainType.MEADOW.value
    terrain_types[elevations >= 1900] = TerrainType.ROCK.value
    terrain_types[lake] = TerrainType.WATER.value
    return Terrain(elevations, terrain_types, cell_size_m)