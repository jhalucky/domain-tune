
"""Deterministic financial calculation utilities."""

import math


def _validate_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return float(value)


def operating_profit(revenue: float, operating_expenses: float) -> float:
    """Calculate operating profit."""
    revenue = _validate_number(revenue, "revenue")
    operating_expenses = _validate_number(
        operating_expenses, "operating_expenses"
    )

    return revenue - operating_expenses


def operating_profit_margin(
    revenue: float,
    operating_expenses: float,
) -> float:
    """Calculate operating profit margin as a percentage."""
    revenue = _validate_number(revenue, "revenue")
    operating_expenses = _validate_number(
        operating_expenses, "operating_expenses"
    )

    if revenue == 0:
        raise ValueError("Revenue cannot be zero.")

    profit = operating_profit(revenue, operating_expenses)
    return (profit / revenue) * 100


def percentage_change(old_value: float, new_value: float) -> float:
    """Calculate percentage change from an old value to a new value."""
    old_value = _validate_number(old_value, "old_value")
    new_value = _validate_number(new_value, "new_value")

    if old_value == 0:
        raise ValueError("Old value cannot be zero.")

    return ((new_value - old_value) / abs(old_value)) * 100
