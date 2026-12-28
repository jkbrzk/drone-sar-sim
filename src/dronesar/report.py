from abc import ABC, abstractmethod
import numpy as np
from dronesar.terrain import Terrain
from dronesar.probability_map import ProbabilityMap

class Report(ABC):
    @abstractmethod
    def _compute_weights(self, terrain: Terrain) -> np.ndarray:
        """Return a weight for each terrain cell; higher means more likely."""

    def create_map(self, terrain: Terrain) -> ProbabilityMap:
        weights = self._compute_weights(terrain)
        weights[terrain.water_mask()] = 0
        return ProbabilityMap(weights)


class GpsReport(Report):
    def __init__(self, x_m: float, y_m: float, accuracy_m: float) -> None:
        if accuracy_m <= 0:
            raise ValueError("Accuracy must be positive")
        self._x_m = x_m
        self._y_m = y_m
        self._accuracy_m = accuracy_m

    def _compute_weights(self, terrain: Terrain) -> np.ndarray:
        terrain.cell_at(self._x_m, self._y_m)    # raises OutOfMapError if the point is outside the map
        x, y = terrain.cell_centers()
        d_square = (x - self._x_m)**2 + (y - self._y_m)**2
        return np.exp(-d_square/(2*self._accuracy_m**2))
