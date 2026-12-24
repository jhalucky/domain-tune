
import pytest

from domaintune.tools.financial_calculator import (
    operating_profit,
    operating_profit_margin,
    percentage_change,
)


def test_operating_profit():
    assert operating_profit(3000, 2100) == 900


def test_operating_profit_margin():
    assert operating_profit_margin(3000, 2100) == 30


def test_percentage_change_increase():
    assert percentage_change(1500, 1800) == 20


def test_percentage_change_decrease():
    assert percentage_change(1800, 1500) == pytest.approx(-16.6666667)


def test_zero_revenue_rejected():
    with pytest.raises(ValueError):
        operating_profit_margin(0, 100)


def test_zero_old_value_rejected():
    with pytest.raises(ValueError):
        percentage_change(0, 100)


def test_boolean_input_rejected():
    with pytest.raises(TypeError):
        operating_profit(True, 100)


def test_non_finite_input_rejected():
    with pytest.raises(ValueError):
        operating_profit(float("inf"), 100)
