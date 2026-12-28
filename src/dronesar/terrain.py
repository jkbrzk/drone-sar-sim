from enum import Enum
import numpy as np
from dronesar.exceptions import OutOfMapError


class TerrainType(Enum):
    FOREST = 0
    DWARF_PINE = 1
    MEADOW = 2
    ROCK = 3
    WATER = 4


class Terrain:
    def __init__(self, elevations: np.ndarray, terrain_types: np.ndarray, cell_size_m: float) -> None:
        if cell_size_m <= 0:
            raise ValueError("Cell size must be positive")
        if elevations.shape != terrain_types.shape:
            raise ValueError("Grids must have the same shape")
        self._elevations = elevations
        self._terrain_types = terrain_types
        self._cell_size_m = cell_size_m

    def cell_at(self, x_m: float, y_m: float) -> tuple[int, int]:
        col = int(x_m // self._cell_size_m)
        row = int(y_m // self._cell_size_m)
        rows, cols = self._elevations.shape
        if not 0 <= row < rows or not 0 <= col < cols:
            raise OutOfMapError(f"Point ({x_m}, {y_m}) is outside the map")
        return row, col

    def elevation_at(self, x_m: float, y_m: float) -> float:
        cell = self.cell_at(x_m, y_m)
        return self._elevations[cell]

    def type_at(self, x_m: float, y_m: float) -> TerrainType:
        cell = self.cell_at(x_m, y_m)
        return TerrainType(self._terrain_types[cell])

    def water_mask(self) -> np.ndarray:
        return self._terrain_types == TerrainType.WATER.value

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        rows, cols = self._elevations.shape
        x, y = np.meshgrid(np.arange(cols) * self._cell_size_m + self._cell_size_m / 2, 
                           np.arange(rows) * self._cell_size_m + self._cell_size_m / 2)
        return x, y