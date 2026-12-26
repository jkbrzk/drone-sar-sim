import pytest

from dronesar.battery import Battery

def test_is_new_battery_full():
    battery = Battery(100)
    assert battery.energy_wh == 100
    assert battery.charge_percent == 100

def test_energy_use_adds_up():
    battery = Battery(100)
    battery.consume(10)
    battery.consume(20)
    assert battery.energy_wh == 70

def test_usage_bigger_than_reserve():
    battery = Battery(10)
    battery.consume(15)
    assert battery.energy_wh == 0
    assert battery.is_empty

def test_usage_equal_reserve():
    battery = Battery(10)
    battery.consume(10)
    assert battery.energy_wh == 0
    assert battery.is_empty

def test_percent_after_partial_usage():
    battery = Battery(200)
    battery.consume(50)
    assert battery.charge_percent == 75.0

def test_negative_usage():
    battery = Battery(90)
    with pytest.raises(ValueError):
        battery.consume(-10)

def test_negative_or_zero_capacity():
    with pytest.raises(ValueError):
        Battery(0)
    with pytest.raises(ValueError):
        Battery(-10)

def test_usage_bigger_than_remaining_energy():
    battery = Battery(100)
    battery.consume(70)
    battery.consume(50)
    assert battery.energy_wh == 0
    assert battery.charge_percent == 0