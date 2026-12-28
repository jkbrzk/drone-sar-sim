import numpy as np
from dronesar.exceptions import OutOfMapError

class ProbabilityMap:
    def __init__(self, weights: np.ndarray) -> None:
        if (weights < 0).any():
            raise ValueError("Weights can't be negative")
        if weights.sum() == 0:
            raise ValueError("At least one weight must be positive")
        self._probabilities = weights / weights.sum()

    def probability_at(self, row: int, col: int) -> float:
        rows, cols = self._probabilities.shape
        if not 0 <= row < rows or not 0 <= col < cols:
            raise OutOfMapError(f"Cell ({row}, {col}) is outside the map")
        return self._probabilities[row, col]

    def best_cell(self) -> tuple[int, int]:
        return np.unravel_index(self._probabilities.argmax(), self._probabilities.shape)

    def update_after_search(self, detection_chances: np.ndarray) -> None:
        if self._probabilities.shape != detection_chances.shape:
            raise ValueError("Detection chances must have the same shape as the map")
        if (detection_chances < 0).any() or (detection_chances >= 1).any():
            raise ValueError("Detection chances must be at least 0 and less than 1")
        new = self._probabilities * (1 - detection_chances)
        self._probabilities = new / new.sum()