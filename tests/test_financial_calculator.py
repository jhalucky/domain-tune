
import pytest

from domaintune.tools.financial_calculator import (
    operating_profit,
    operating_profit_margin,
    percentage_change,
)


def test_operating_profit():
    assert operating_profit(3000, 2100) == 900


def test_operating_profit_margin():
    assert operating_profit_margin(3000, 2100) == pytest.approx(30.0)


def test_percentage_change():
    assert percentage_change(1500, 1800) == pytest.approx(20.0)


def test_zero_revenue_raises_error():
    with pytest.raises(ValueError):
        operating_profit_margin(0, 100)


def test_zero_old_value_raises_error():
    with pytest.raises(ValueError):
        percentage_change(0, 100)


def test_invalid_input_raises_error():
    with pytest.raises(TypeError):
        operating_profit("3000", 2100)
