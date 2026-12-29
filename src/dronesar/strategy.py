from abc import ABC, abstractmethod
from dronesar.probability_map import ProbabilityMap
import math
from dronesar.exceptions import OutOfMapError

class SearchStrategy(ABC):
    @abstractmethod
    def next_waypoint(self, x_m: float, y_m: float, probability_map: ProbabilityMap) -> tuple[float, float]:
        """Return the next point to fly to as (x, y) in meters."""


class RouteStrategy(SearchStrategy):
    def __init__(self, waypoints: list[tuple[float, float]]) -> None:
        self._waypoints = waypoints
        self._next_index = 0

    def next_waypoint(self, x_m: float, y_m: float, probability_map: ProbabilityMap) -> tuple[float, float]:
        point = self._waypoints[self._next_index]
        self._next_index += 1
        if self._next_index == len(self._waypoints):
            self._next_index = 0
        return point


class StripStrategy(RouteStrategy):
    def __init__(self, map_width_m: float, map_height_m: float, spacing_m: float) -> None:
        if not map_width_m > 0 or not map_height_m > 0 or not spacing_m > 0:
            raise ValueError("All parameters must be positive")
        if spacing_m > map_height_m or spacing_m > map_width_m:
            raise ValueError("Spacing can't be greater than the map size")
        x_left = spacing_m / 2
        x_right = map_width_m - (spacing_m / 2)
        n_strips = math.ceil(map_height_m / spacing_m)
        real_spacing_m = map_height_m / n_strips
        y = real_spacing_m / 2
        going_right = True
        points = []
        while y < map_height_m:
            if going_right:
                points.append((x_left, y))
                points.append((x_right, y))
            else:
                points.append((x_right, y))
                points.append((x_left, y))
            going_right = not going_right
            y += real_spacing_m
        super().__init__(points)


class SpiralStrategy(RouteStrategy):
    def __init__(self, center_x_m: float, center_y_m: float, map_width_m: float, map_height_m: float,
                 spacing_m: float) -> None:
        if not map_width_m > 0 or not map_height_m > 0 or not spacing_m > 0:
            raise ValueError("All parameters must be positive")
        if spacing_m > map_height_m or spacing_m > map_width_m:
            raise ValueError("Spacing can't be greater than the map size")
        if not 0 <= center_x_m < map_width_m or not 0 <= center_y_m < map_height_m:
            raise OutOfMapError(f"Point ({center_x_m}, {center_y_m}) is outside the map")
        directions = [(1, 0), (0, 1), (-1, 0), (0, -1)]   # right, down, left, up
        index = 0
        length = spacing_m
        x, y = center_x_m, center_y_m
        points = [(center_x_m, center_y_m)]
        while length <= 2 * max(map_width_m, map_height_m):
            for _ in range(2):
                dx, dy = directions[index]
                x += dx * length
                y += dy * length
                clamped_x = min(max(x, spacing_m / 2), map_width_m - (spacing_m / 2))
                clamped_y = min(max(y, spacing_m / 2), map_height_m - (spacing_m / 2))
                points.append((clamped_x, clamped_y))
                index += 1
                if index == len(directions):
                    index = 0
            length += spacing_m
        super().__init__(points)