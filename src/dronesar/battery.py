class Battery:
    def __init__(self, capacity_wh: float) -> None:
        if capacity_wh <= 0:
            raise ValueError("Capacity must be positive")
        self._capacity_wh = capacity_wh
        self._energy_wh = capacity_wh

    def consume(self, energy_wh: float) -> None:
        if energy_wh < 0:
            raise ValueError("Used energy can't be negative")
        elif energy_wh >= self._energy_wh:
            self._energy_wh = 0
        else:
            self._energy_wh = self._energy_wh - energy_wh
    
    @property
    def energy_wh(self) -> float:
        return self._energy_wh

    @property
    def charge_percent(self) -> float:
        return (self._energy_wh / self._capacity_wh) * 100

    @property
    def is_empty(self) -> bool:
        return self._energy_wh == 0