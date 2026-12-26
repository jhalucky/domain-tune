
"""Validation utilities for LLM-generated financial reasoning programs."""

import math
import re

from domaintune.tools.finqa_interpreter import (
    CONSTANTS,
    _resolve_operand,
    _split_arguments,
)


NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"%?"
)


SUPPORTED_OPERATIONS = {
    "add": 2,
    "subtract": 2,
    "multiply": 2,
    "divide": 2,
    "greater": 2,
    "exp": 2,
    "table_sum": 2,
    "table_average": 2,
    "table_max": 2,
    "table_min": 2,
}


def extract_available_numbers(
    context: str,
    table: list[list] | None = None,
) -> set[float]:
    """Extract numeric values explicitly available in the input."""

    values = set()

    for match in NUMBER_PATTERN.findall(context):
        token = match.replace(",", "")
        is_percentage = token.endswith("%")

        if is_percentage:
            token = token[:-1]

        value = float(token)

        if is_percentage:
            value /= 100

        values.add(value)

    if table is not None:
        for row in table:
            if not isinstance(row, list):
                continue

            for cell in row[1:]:
                if cell is None:
                    continue

                for match in NUMBER_PATTERN.findall(str(cell)):
                    token = match.replace(",", "")
                    is_percentage = token.endswith("%")

                    if is_percentage:
                        token = token[:-1]

                    value = float(token)

                    if is_percentage:
                        value /= 100

                    values.add(value)

    return values


def validate_program(
    program: str,
    context: str,
    table: list[list] | None = None,
) -> list[str]:
    """
    Validate generated FinQA programs before execution.

    Checks syntax, operation support, operand grounding,
    intermediate references and table operation labels.
    """

    errors = []

    if not isinstance(program, str) or not program.strip():
        return ["Program must be a non-empty string."]

    if not isinstance(context, str) or not context.strip():
        return ["Financial context cannot be empty."]

    available_numbers = extract_available_numbers(
        context=context,
        table=table,
    )

    results = []
    operations = _split_arguments(program)

    for index, operation in enumerate(operations):
        match = re.fullmatch(
            r"([a-zA-Z_][a-zA-Z0-9_]*)\((.*)\)",
            operation.strip(),
        )

        if not match:
            errors.append(
                f"Operation {index}: invalid syntax."
            )
            continue

        name, argument_text = match.groups()

        if name not in SUPPORTED_OPERATIONS:
            errors.append(
                f"Operation {index}: unsupported operation '{name}'."
            )
            continue

        try:
            tokens = _split_arguments(argument_text)
        except ValueError as exc:
            errors.append(
                f"Operation {index}: {exc}"
            )
            continue

        if len(tokens) != SUPPORTED_OPERATIONS[name]:
            errors.append(
                f"Operation {index}: expected "
                f"{SUPPORTED_OPERATIONS[name]} arguments."
            )
            continue

        if name.startswith("table_"):
            if table is None:
                errors.append(
                    f"Operation {index}: table required."
                )
                continue

            if tokens[1].strip().lower() != "none":
                errors.append(
                    f"Operation {index}: invalid table argument."
                )

            continue

        resolved = []

        for token in tokens:
            token = token.strip()

            if token.startswith("#"):
                try:
                    value = _resolve_operand(token, results)
                except ValueError as exc:
                    errors.append(
                        f"Operation {index}: {exc}"
                    )
                    continue

                resolved.append(value)
                continue

            if token.startswith("const_"):
                try:
                    value = _resolve_operand(token, results)
                except ValueError as exc:
                    errors.append(
                        f"Operation {index}: {exc}"
                    )
                    continue

                resolved.append(value)
                continue

            try:
                value = _resolve_operand(token, results)
            except ValueError as exc:
                errors.append(
                    f"Operation {index}: {exc}"
                )
                continue

            if value not in available_numbers:
                errors.append(
                    f"Operation {index}: operand '{token}' "
                    "not found in supplied context or table."
                )

            resolved.append(value)

        if len(resolved) != 2:
            continue

        left, right = resolved

        if name == "divide" and right == 0:
            errors.append(
                f"Operation {index}: division by zero."
            )
            continue

        if name == "exp":
            try:
                result = math.pow(left, right)
            except (ValueError, OverflowError):
                errors.append(
                    f"Operation {index}: invalid exponentiation."
                )
                continue

        elif name == "add":
            result = left + right
        elif name == "subtract":
            result = left - right
        elif name == "multiply":
            result = left * right
        elif name == "divide":
            result = left / right
        elif name == "greater":
            result = float(left > right)
        else:
            continue

        if not math.isfinite(result):
            errors.append(
                f"Operation {index}: non-finite result."
            )
            continue

        results.append(result)

    return errors
