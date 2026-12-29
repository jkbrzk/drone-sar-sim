import numpy as np
import pytest

from dronesar.camera import ThermalCamera
from dronesar.terrain import TerrainType
from dronesar.weather import Weather

def make_camera() -> ThermalCamera:
    return ThermalCamera(0.9, 100, 45)

@pytest.mark.parametrize("field_of_view_deg, expected", [(90, 100), (45, 41.42)])
def test_view_radius(field_of_view_deg, expected):
    camera = ThermalCamera(0.9, 100, field_of_view_deg)
    assert camera.view_radius_m(100) == pytest.approx(expected, abs=0.01)

def test_best_conditions_give_max_chance():
    assert make_camera().detection_chance(0, TerrainType.MEADOW, Weather()) == pytest.approx(0.9)

@pytest.mark.parametrize("altitude_m, factor", [(100, np.exp(-1)), (200, np.exp(-2))])
def test_chance_drops_with_altitude(altitude_m, factor):
    chance = make_camera().detection_chance(altitude_m, TerrainType.MEADOW, Weather())
    assert chance == pytest.approx(0.9 * factor)

@pytest.mark.parametrize("terrain_type, weather, factor", [
    (TerrainType.FOREST, Weather(), 0.3),
    (TerrainType.MEADOW, Weather(fog=0.4), 0.6),
    (TerrainType.MEADOW, Weather(precipitation_mm_h=20), np.exp(-1)),
    (TerrainType.MEADOW, Weather(temperature_c=20), 0.5),
    (TerrainType.MEADOW, Weather(temperature_c=40), 0.5)
])
def test_worse_conditions_lower_chance(terrain_type, weather, factor):
    chance = make_camera().detection_chance(0, terrain_type, weather)
    assert chance == pytest.approx(0.9 * factor)

def test_frost_does_not_exceed_max_chance():
    chance = make_camera().detection_chance(0, TerrainType.MEADOW, Weather(temperature_c=-30))
    assert chance == pytest.approx(0.9)

@pytest.mark.parametrize("terrain_type", TerrainType)
def test_every_terrain_type_has_factor(terrain_type):
    assert 0 < make_camera().detection_chance(0, terrain_type, Weather()) <= 0.9

def test_never_detects_in_full_fog():
    camera = make_camera()
    rng = np.random.default_rng(1)
    results = [camera.detects(0, TerrainType.MEADOW, Weather(fog=1), rng) for _ in range(1000)]
    assert not any(results)

def test_detection_rate_matches_chance():
    camera = make_camera()
    rng = np.random.default_rng(1)
    results = [camera.detects(0, TerrainType.FOREST, Weather(), rng) for _ in range(10000)]
    assert np.mean(results) == pytest.approx(0.27, abs=0.02)

def test_altitude_cannot_be_negative():
    camera = make_camera()
    with pytest.raises(ValueError):
        camera.view_radius_m(-1)
    with pytest.raises(ValueError):
        camera.detection_chance(-1, TerrainType.MEADOW, Weather())
    with pytest.raises(ValueError):
        camera.detects(-1, TerrainType.MEADOW, Weather(), np.random.default_rng(1))

@pytest.mark.parametrize("max_chance, altitude_scale_m, field_of_view_deg", [
    (0, 100, 45),
    (1, 100, 45),
    (0.9, 0, 45),
    (0.9, -10, 45),
    (0.9, 100, 0),
    (0.9, 100, 180)
])
def test_camera_rejects_invalid_values(max_chance, altitude_scale_m, field_of_view_deg):
    with pytest.raises(ValueError):
        ThermalCamera(max_chance, altitude_scale_m, field_of_view_deg)