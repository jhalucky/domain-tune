
"""Deterministic operations over FinQA financial tables."""

import math
import re


NUMBER_PATTERN = re.compile(
    r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
)


def normalize_label(value: str) -> str:
    """Normalize a table row label for exact matching."""
    return " ".join(str(value).lower().split())



def parse_table_number(cell: str) -> float:
    """Parse financial table values, including accounting negatives."""

    if not isinstance(cell, str):
        raise TypeError("Table cell must be a string.")

    text = cell.strip().replace(",", "")

    if not text:
        raise ValueError("Table cell cannot be empty.")

    # Accounting notation: (1234), ($1234), (15.5%)
    is_negative = (
        text.startswith("(")
        and text.endswith(")")
    )

    if is_negative:
        text = text[1:-1].strip()

    match = NUMBER_PATTERN.search(text)

    if not match:
        raise ValueError(f"No numeric value found in cell: {cell}")

    value = float(match.group())

    if "%" in text:
        value /= 100

    if is_negative:
        value = -abs(value)

    if not math.isfinite(value):
        raise ValueError(f"Non-finite table value: {cell}")

    return value



def get_table_row(table: list[list], label: str) -> list[float]:
    """Retrieve numeric values from an exactly matching table row."""

    if not isinstance(table, list) or not table:
        raise ValueError("Table must be a non-empty list.")

    target = normalize_label(label)
    matches = []

    for row in table:
        if not isinstance(row, list) or not row:
            continue

        if normalize_label(row[0]) == target:
            matches.append(row)

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one row matching '{label}', "
            f"found {len(matches)}."
        )

    values = []

    for cell in matches[0][1:]:
        if cell is None or not str(cell).strip():
            continue

        values.append(parse_table_number(str(cell)))

    if not values:
        raise ValueError(f"No numeric values found for row '{label}'.")

    return values


def execute_table_operation(
    operation: str,
    label: str,
    table: list[list],
) -> float:
    """Execute a FinQA table aggregation."""

    values = get_table_row(table, label)

    if operation == "table_sum":
        result = sum(values)

    elif operation == "table_average":
        result = sum(values) / len(values)

    elif operation == "table_max":
        result = max(values)

    elif operation == "table_min":
        result = min(values)

    else:
        raise ValueError(f"Unsupported table operation: {operation}")

    if not math.isfinite(result):
        raise ValueError("Table operation produced a non-finite result.")

    return result
