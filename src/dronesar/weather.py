from dataclasses import dataclass

@dataclass(frozen = True)
class Weather:
    temperature_c: float = 10
    precipitation_mm_h: float = 0
    fog: float = 0
    wind_speed_ms: float = 0
    wind_direction_deg: float = 0
    gust_std_ms: float = 0

    def __post_init__(self) -> None:
        if not -50 <= self.temperature_c <= 50:
            raise ValueError("Temperature must be between -50 and 50 degrees Celsius")
        if not 0 <= self.precipitation_mm_h <= 300:
            raise ValueError("Precipitation value must be between 0 and 300 mm/h")
        if not 0 <= self.fog <= 1:
            raise ValueError("Fog density must be between 0 and 1")
        if not 0 <= self.wind_speed_ms <= 100:
            raise ValueError("Wind speed must be between 0 and 100 meters per second")
        if not 0 <= self.wind_direction_deg < 360:
            raise ValueError("Wind direction must be at least 0 and less than 360 degrees")
        if not 0 <= self.gust_std_ms <= self.wind_speed_ms:
            raise ValueError("Gust deviation must be between 0 and the wind speed")
        