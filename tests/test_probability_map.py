import numpy as np
import pytest

from dronesar.exceptions import OutOfMapError
from dronesar.probability_map import ProbabilityMap

def make_map() -> ProbabilityMap:
    weights = np.array([
        [0, 1, 0],
        [2, 4, 0],
        [1, 2, 0],
    ])
    return ProbabilityMap(weights)

@pytest.mark.parametrize("row, col, expected", [
    (1, 1, 0.4),
    (2, 1, 0.2),
    (0, 1, 0.1),
    (1, 2, 0),
])
def test_weights_are_scaled_to_probabilities(row, col, expected):
    assert make_map().probability_at(row, col) == pytest.approx(expected)

def test_best_cell():
    assert make_map().best_cell() == (1, 1)

def test_search_lowers_searched_cell_and_raises_others():
    probability_map = ProbabilityMap(np.ones((2, 2)))
    probability_map.update_after_search(np.array([[0.8, 0], [0, 0]]))
    assert probability_map.probability_at(0, 0) == pytest.approx(0.0625)
    assert probability_map.probability_at(0, 1) == pytest.approx(0.3125)
    assert probability_map.probability_at(1, 0) == pytest.approx(0.3125)
    assert probability_map.probability_at(1, 1) == pytest.approx(0.3125)

def test_best_cell_changes_after_search():
    probability_map = ProbabilityMap(np.array([[5, 3], [1, 1]]))
    assert probability_map.best_cell() == (0, 0)
    probability_map.update_after_search(np.array([[0.9, 0], [0, 0]]))
    assert probability_map.best_cell() == (0, 1)

@pytest.mark.parametrize("row, col", [(-1, 0), (3, 0), (0, -1), (0, 3)])
def test_cell_outside_map(row, col):
    with pytest.raises(OutOfMapError):
        make_map().probability_at(row, col)

@pytest.mark.parametrize("weights", [
    np.array([[1, -1], [2, 3]]),
    np.zeros((2, 2)),
])
def test_invalid_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        ProbabilityMap(weights)

@pytest.mark.parametrize("detection_chances", [
    np.array([[-0.1, 0], [0, 0]]),
    np.array([[1, 0], [0, 0]]),
    np.zeros((1, 2)),
])
def test_invalid_detection_chances_are_rejected(detection_chances):
    probability_map = ProbabilityMap(np.ones((2, 2)))
    with pytest.raises(ValueError):
        probability_map.update_after_search(detection_chances)