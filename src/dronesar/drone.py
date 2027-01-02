from dronesar.battery import Battery
from dronesar.camera import ThermalCamera
from dronesar.strategy import SearchStrategy
from dronesar.probability_map import ProbabilityMap
from dronesar.weather import Weather
from dronesar.terrain import Terrain
import math
import numpy as np
from enum import Enum

BASE_POWER_W = 365
DRAG_FACTOR = 0.02
MASS_KG = 3.77
GRAVITY_MS2 = 9.81
CLIMB_EFFICIENCY = 0.7
RESERVE_FRACTION = 0.1

class DroneState(Enum):
    SEARCHING = 0
    RETURNING = 1
    LANDED = 2
    DISCHARGED = 3


class Drone:
    def __init__(self, camera: ThermalCamera, strategy: SearchStrategy, capacity_wh: float, base_x_m: float,
                 base_y_m: float, speed_ms: float, altitude_m: float) -> None:
        if speed_ms <= 0:
            raise ValueError("Speed must be positive")
        if altitude_m <= 0:
            raise ValueError("Altitude must be positive")
        self._camera = camera
        self._strategy = strategy
        self._battery = Battery(capacity_wh)
        self._base_x_m = base_x_m
        self._base_y_m = base_y_m
        self._x_m = base_x_m
        self._y_m = base_y_m
        self._speed_ms = speed_ms
        self._altitude_m = altitude_m
        self._reserve_wh = RESERVE_FRACTION * capacity_wh
        self._state = DroneState.SEARCHING
        self._target: tuple[float, float] | None = None

    @property
    def x_m(self) -> float:
        return self._x_m

    @property
    def y_m(self) -> float:
        return self._y_m

    @property
    def altitude_m(self) -> float:
        return self._altitude_m

    @property
    def charge_percent(self) -> float:
        return self._battery.charge_percent

    @property
    def state(self) -> DroneState:
        return self._state

    def _move_towards(self, target_x_m: float, target_y_m: float, dt_s: float) -> None:
        diff_x = target_x_m - self._x_m
        diff_y = target_y_m - self._y_m
        distance = math.hypot(diff_x, diff_y)
        dist_per_step = self._speed_ms * dt_s
        if dist_per_step >= distance:
            self._x_m = target_x_m
            self._y_m = target_y_m
        else:
            fraction = dist_per_step / distance
            self._x_m += fraction * diff_x
            self._y_m += fraction * diff_y

    def _flight_power_w(self, airspeed_ms: float) -> float:
        return BASE_POWER_W + (DRAG_FACTOR * airspeed_ms**3)

    def _airspeed_ms(self, velocity_x_ms: float, velocity_y_ms: float, wind_speed_ms: float,
                         wind_direction_deg: float) -> float:
        wind_speed_x_ms = -wind_speed_ms * math.sin(math.radians(wind_direction_deg))
        wind_speed_y_ms = wind_speed_ms * math.cos(math.radians(wind_direction_deg))
        velo_x = velocity_x_ms - wind_speed_x_ms
        velo_y = velocity_y_ms - wind_speed_y_ms
        return math.hypot(velo_x, velo_y)

    def _climb_energy_wh(self, height_diff_m: float) -> float:
        if height_diff_m <= 0:
            return 0
        else:
            return ((MASS_KG * GRAVITY_MS2 * height_diff_m) / CLIMB_EFFICIENCY) / 3600

    def step(self, terrain: Terrain, weather: Weather, probability_map: ProbabilityMap,
             rng: np.random.Generator, dt_s: float) -> None:
        if dt_s <= 0:
            raise ValueError("Time must be positive")
        if self._state == DroneState.LANDED or self._state == DroneState.DISCHARGED:
            return
        if self._state == DroneState.SEARCHING and self._battery.energy_wh <= self._return_energy_wh(terrain, weather) + self._reserve_wh:
            self._state = DroneState.RETURNING
            self._target = (self._base_x_m, self._base_y_m)
        if self._target is None:
            self._target = self._strategy.next_waypoint(self._x_m, self._y_m, probability_map)
        x, y = self._target
        x_old, y_old = self._x_m, self._y_m
        self._move_towards(x, y, dt_s)
        diff = terrain.elevation_at(self._x_m, self._y_m) - terrain.elevation_at(x_old, y_old)
        wind_speed_ms = max(0, rng.normal(weather.wind_speed_ms, weather.gust_std_ms))
        climb_energy_wh = self._climb_energy_wh(diff)
        if (self._x_m, self._y_m) == self._target:
            self._target = None
            if self._state == DroneState.RETURNING:
                self._state = DroneState.LANDED
        v_x = (self._x_m - x_old) / dt_s
        v_y = (self._y_m - y_old) / dt_s
        airspeed_ms = self._airspeed_ms(v_x, v_y, wind_speed_ms, weather.wind_direction_deg)
        flight_energy_wh = self._flight_power_w(airspeed_ms) * dt_s / 3600
        self._battery.consume(flight_energy_wh + climb_energy_wh)
        if self._battery.is_empty:
            self._state = DroneState.DISCHARGED

    def _return_energy_wh(self, terrain: Terrain, weather: Weather) -> float:
        diff_x = self._base_x_m - self._x_m
        diff_y = self._base_y_m - self._y_m
        distance_m = math.hypot(diff_x, diff_y)
        time_s = distance_m / self._speed_ms
        if distance_m == 0:
            return 0
        else:
            v_x = (diff_x / distance_m) * self._speed_ms
            v_y = (diff_y / distance_m) * self._speed_ms
            airspeed_ms = self._airspeed_ms(v_x, v_y, weather.wind_speed_ms, weather.wind_direction_deg)
            flight_energy_wh = self._flight_power_w(airspeed_ms) * time_s / 3600
            height_diff_m = terrain.elevation_at(self._base_x_m, self._base_y_m) - terrain.elevation_at(self._x_m, self._y_m)
            return flight_energy_wh + self._climb_energy_wh(height_diff_m)