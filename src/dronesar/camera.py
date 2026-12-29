from dronesar.terrain import TerrainType
from dronesar.weather import Weather
import math
import numpy as np

PRECIPITATION_SCALE_MM_H = 20
PERSON_TEMPERATURE_C = 30
FULL_CONTRAST_DIFFERENCE_C = 20

TERRAIN_FACTORS = {
    TerrainType.WATER: 1,
    TerrainType.FOREST: 0.3,
    TerrainType.MEADOW: 1,
    TerrainType.ROCK: 0.9,
    TerrainType.DWARF_PINE: 0.6,
}

class ThermalCamera:
    def __init__(self, max_chance: float, altitude_scale_m: float, field_of_view_deg: float) -> None:
        if not 0 < max_chance < 1:
            raise ValueError("Max chance must be greater than 0 and less than 1")
        if altitude_scale_m <= 0:
            raise ValueError("Altitude scale must be positive")
        if not 0 < field_of_view_deg < 180:
            raise ValueError("Field of view must be greater than 0 and less than 180 degrees")
        self._max_chance = max_chance
        self._altitude_scale_m = altitude_scale_m
        self._field_of_view_deg = field_of_view_deg

    def view_radius_m(self, altitude_m: float) -> float:
        if altitude_m < 0:
            raise ValueError("Altitude can't be negative")
        return altitude_m * math.tan(math.radians(self._field_of_view_deg / 2))

    def detection_chance(self, altitude_m: float, terrain_type: TerrainType, weather: Weather) -> float:
        if altitude_m < 0:
            raise ValueError("Altitude can't be negative")
        altitude = math.exp(-altitude_m / self._altitude_scale_m)
        fog = 1 - weather.fog
        precipitation = math.exp(-weather.precipitation_mm_h / PRECIPITATION_SCALE_MM_H)
        contrast = abs(PERSON_TEMPERATURE_C - weather.temperature_c) / FULL_CONTRAST_DIFFERENCE_C
        return self._max_chance * altitude * fog * precipitation * min(1, contrast) * TERRAIN_FACTORS[terrain_type]

    def detects(self, altitude_m: float, terrain_type: TerrainType, weather: Weather, rng: np.random.Generator) -> bool:
        return rng.random() < self.detection_chance(altitude_m, terrain_type, weather)