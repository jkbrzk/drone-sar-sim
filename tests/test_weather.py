from dataclasses import FrozenInstanceError

import pytest

from dronesar.weather import Weather

@pytest.mark.parametrize("field, value", [
    ("temperature_c", -50),
    ("temperature_c", 50),
    ("precipitation_mm_h", 0),
    ("precipitation_mm_h", 300),
    ("fog", 0),
    ("fog", 1),
    ("wind_speed_ms", 0),
    ("wind_speed_ms", 100),
    ("wind_direction_deg", 0),
    ("wind_direction_deg", 359.9),
])
def test_boundary_values_are_accepted(field, value):
    Weather(**{field: value})

@pytest.mark.parametrize("field, value", [
    ("temperature_c", -50.1),
    ("temperature_c", 50.1),
    ("precipitation_mm_h", -0.1),
    ("precipitation_mm_h", 300.1),
    ("fog", -0.1),
    ("fog", 1.1),
    ("wind_speed_ms", -0.1),
    ("wind_speed_ms", 100.1),
    ("wind_direction_deg", -0.1),
    ("wind_direction_deg", 360),
    ("gust_std_ms", -0.1),
])
def test_values_out_of_range_are_rejected(field, value):
    with pytest.raises(ValueError):
        Weather(**{field: value})

def test_gust_deviation_can_equal_wind_speed():
    Weather(wind_speed_ms=5, gust_std_ms=5)

def test_gust_deviation_cannot_exceed_wind_speed():
    with pytest.raises(ValueError):
        Weather(wind_speed_ms=5, gust_std_ms=6)

def test_weather_cannot_be_changed():
    weather = Weather(fog=0.5)
    with pytest.raises(FrozenInstanceError):
        weather.fog = 0.8