import numpy as np
import pytest

from dronesar.camera import ThermalCamera
from dronesar.drone import Drone, DroneState
from dronesar.strategy import RouteStrategy
from dronesar.terrain import Terrain
from dronesar.weather import Weather

EAST = [(2900, 0), (0, 0)]
SOUTH = [(0, 2900), (0, 0)]
SOUTH_EAST = [(2900, 2900), (0, 0)]

def make_terrain(slope: float = 0) -> Terrain:
    """Flat by default; a positive slope rises towards the east and the south."""
    row, col = np.indices((100, 100))
    return Terrain(1000 + slope * 30 * (row + col), np.zeros((100, 100), dtype=int), 30)

def make_drone(waypoints: list[tuple[float, float]] = EAST, **changes: float) -> Drone:
    params = {"capacity_wh": 263.2, "base_x_m": 0, "base_y_m": 0, "speed_ms": 10, "altitude_m": 100}
    params.update(changes)
    return Drone(ThermalCamera(0.95, 100, 45), RouteStrategy(waypoints), **params)

def fly(drone: Drone, steps: int, slope: float = 0, weather: Weather = Weather(), seed: int = 1,
        dt_s: float = 1) -> None:
    terrain = make_terrain(slope)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        drone.step(terrain, weather, None, rng, dt_s)

def test_starts_in_base_with_full_battery():
    drone = make_drone(base_x_m=50, base_y_m=70)
    assert (drone.x_m, drone.y_m) == (50, 70)
    assert drone.charge_percent == 100
    assert drone.state == DroneState.SEARCHING

@pytest.mark.parametrize("field", ["capacity_wh", "speed_ms", "altitude_m"])
@pytest.mark.parametrize("value", [0, -1])
def test_invalid_parameters(field, value):
    with pytest.raises(ValueError):
        make_drone(**{field: value})

@pytest.mark.parametrize("dt_s", [0, -1])
def test_invalid_time_step(dt_s):
    with pytest.raises(ValueError):
        fly(make_drone(), 1, dt_s=dt_s)

@pytest.mark.parametrize("base, target, expected", [
    ((0, 0), (300, 400), (6, 8)),
    ((500, 500), (200, 500), (490, 500)),
    ((0, 0), (4, 0), (4, 0)),
])
def test_position_after_one_step(base, target, expected):
    drone = make_drone([target], base_x_m=base[0], base_y_m=base[1])
    fly(drone, 1)
    assert (drone.x_m, drone.y_m) == pytest.approx(expected)

def test_visits_waypoints_in_order():
    waypoints = [(20, 0), (20, 20), (0, 20)]
    drone = make_drone(waypoints)
    visited = []
    for _ in waypoints:
        fly(drone, 2)
        visited.append((drone.x_m, drone.y_m))
    assert visited == waypoints

@pytest.mark.parametrize("steps, dt_s", [(60, 1), (600, 0.1)])
def test_energy_used_in_one_minute(steps, dt_s):
    drone = make_drone()
    fly(drone, steps, dt_s=dt_s)
    assert drone.charge_percent == pytest.approx(97.562, abs=0.001)

@pytest.mark.parametrize("waypoints, wind_direction_deg, expected", [
    (EAST, 90, 97.261),     # headwind
    (EAST, 270, 97.673),    # tailwind
    (EAST, 0, 97.512),      # crosswind
    (SOUTH, 180, 97.261),   # headwind
    (SOUTH, 0, 97.673),     # tailwind
])
def test_wind_changes_energy_use(waypoints, wind_direction_deg, expected):
    drone = make_drone(waypoints)
    fly(drone, 60, weather=Weather(wind_speed_ms=5, wind_direction_deg=wind_direction_deg))
    assert drone.charge_percent == pytest.approx(expected, abs=0.001)

@pytest.mark.parametrize("slope, expected", [(0.2, 96.893), (-0.2, 97.562)])
def test_only_climbing_uses_extra_energy(slope, expected):
    drone = make_drone()
    fly(drone, 60, slope=slope)
    assert drone.charge_percent == pytest.approx(expected, abs=0.001)

def test_gusts_depend_only_on_seed():
    weather = Weather(wind_speed_ms=8, gust_std_ms=3)
    charges = []
    for seed in [1, 1, 2]:
        drone = make_drone()
        fly(drone, 60, weather=weather, seed=seed)
        charges.append(drone.charge_percent)
    assert charges[0] == charges[1]
    assert charges[0] != charges[2]

def test_returns_and_lands_in_base():
    drone = make_drone(capacity_wh=40)
    states = [drone.state]
    for _ in range(500):
        fly(drone, 1)
        if drone.state != states[-1]:
            states.append(drone.state)
    assert states == [DroneState.SEARCHING, DroneState.RETURNING, DroneState.LANDED]
    assert (drone.x_m, drone.y_m) == (0, 0)

@pytest.mark.parametrize("slope, weather", [
    (0, Weather()),
    (-0.2, Weather()),                                         # base is higher
    (0, Weather(wind_speed_ms=8, wind_direction_deg=315)),     # headwind on the way back
])
def test_lands_with_reserve(slope, weather):
    drone = make_drone(SOUTH_EAST, capacity_wh=40)
    fly(drone, 500, slope=slope, weather=weather)
    assert drone.state == DroneState.LANDED
    assert drone.charge_percent == pytest.approx(10, abs=1)

def test_stays_in_base_after_landing():
    drone = make_drone(capacity_wh=40)
    fly(drone, 500)
    charge_percent = drone.charge_percent
    fly(drone, 10)
    assert (drone.x_m, drone.y_m) == (0, 0)
    assert drone.charge_percent == charge_percent

def test_discharged_drone_stops():
    drone = make_drone(capacity_wh=0.1)
    fly(drone, 5)
    assert drone.state == DroneState.DISCHARGED
    assert drone.charge_percent == 0
    assert (drone.x_m, drone.y_m) == (10, 0)