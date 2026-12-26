
"""Question-aware validation for financial calculation programs."""

import re

from domaintune.tools.finqa_interpreter import _split_arguments


def recognize_financial_metric(question: str) -> str | None:
    """Recognize supported financial metrics from a question."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    text = question.lower()

    # Check specific metrics before their broader parent metrics.
    patterns = [
        (
            "operating_profit_margin",
            r"\boperating\s+(?:profit|income)\s+margin\b"
            r"|\boperating\s+margin\b",
        ),
        (
            "revenue_growth",
            r"\brevenue\s+growth\b"
            r"|\bgrowth\s+in\s+revenue\b"
            r"|\bgrowth\s+rate\s+of\s+revenue\b"
            r"|\bhow\s+much\s+did\s+revenue\s+grow\b",
        ),
        (
            "operating_profit",
            r"\boperating\s+profit\b"
            r"|\boperating\s+income\b"
            r"|\bcalculate\s+ebit\b"
            r"|\bwhat\s+was\s+ebit\b",
        ),
    ]

    for metric, pattern in patterns:
        if re.search(pattern, text):
            return metric

    return None


def _parse_program_structure(program: str) -> list[tuple[str, list[str]]]:
    """Parse operation names and arguments without executing the program."""

    if not isinstance(program, str) or not program.strip():
        raise ValueError("Program must be a non-empty string.")

    parsed = []

    for operation in _split_arguments(program):
        match = re.fullmatch(
            r"([a-zA-Z_][a-zA-Z0-9_]*)\((.*)\)",
            operation.strip(),
        )

        if not match:
            raise ValueError(
                f"Invalid operation syntax: {operation}"
            )

        name, argument_text = match.groups()
        arguments = _split_arguments(argument_text)

        parsed.append((name, arguments))

    return parsed


def _is_intermediate_reference(
    token: str,
    expected_index: int,
) -> bool:
    return token.strip() == f"#{expected_index}"



def validate_semantic_structure(
    question: str,
    program: str,
) -> list[str]:
    """Validate calculation structure for recognized financial metrics."""

    metric = recognize_financial_metric(question)

    if metric is None:
        return []

    try:
        operations = _parse_program_structure(program)
    except ValueError as exc:
        return [str(exc)]

    if not operations:
        return ["Program contains no operations."]

    errors = []

    # Every supported arithmetic operation must have two arguments.
    for index, (name, args) in enumerate(operations):
        if name not in {
            "add", "subtract", "multiply",
            "divide", "greater", "exp",
            "table_sum", "table_average",
            "table_max", "table_min",
        }:
            errors.append(
                f"Operation {index}: unsupported operation '{name}'."
            )
            continue

        if len(args) != 2:
            errors.append(
                f"Operation {index}: expected exactly two arguments."
            )

    if errors:
        return errors

    names = [name for name, _ in operations]

    if metric == "operating_profit":
        if names[-1] != "subtract":
            errors.append(
                "Operating profit requires subtraction "
                "of operating expenses from revenue."
            )

    elif metric == "operating_profit_margin":
        if len(operations) < 2:
            return [
                "Operating profit margin requires subtraction "
                "followed by division."
            ]

        profit_index = len(operations) - 2
        division_index = len(operations) - 1

        if names[profit_index] != "subtract":
            errors.append(
                "Operating profit margin requires a subtraction "
                "step before division."
            )

        division_args = operations[division_index][1]

        if names[division_index] != "divide":
            errors.append(
                "Operating profit margin requires division."
            )
        elif division_args[0].strip() != f"#{profit_index}":
            errors.append(
                "Operating profit must be the numerator "
                "of the margin calculation."
            )

    elif metric == "revenue_growth":
        if len(operations) < 2:
            return [
                "Revenue growth requires subtraction "
                "followed by division."
            ]

        difference_index = len(operations) - 2
        division_index = len(operations) - 1

        # Allow an optional final multiplication by 100.
        if names[-1] == "multiply":
            multiplication_args = operations[-1][1]

            if (
                len(operations) < 3
                or multiplication_args[0].strip() != f"#{len(operations) - 2}"
                or multiplication_args[1].strip() not in {
                    "const_100", "100"
                }
            ):
                errors.append(
                    "Revenue growth percentage must multiply "
                    "the calculated growth ratio by 100."
                )
                return errors

            division_index = len(operations) - 2
            difference_index = len(operations) - 3

        if names[difference_index] != "subtract":
            errors.append(
                "Revenue growth requires a revenue subtraction step."
            )

        division_args = operations[division_index][1]

        if names[division_index] != "divide":
            errors.append(
                "Revenue growth requires division by old revenue."
            )
        elif division_args[0].strip() != f"#{difference_index}":
            errors.append(
                "Revenue difference must be the numerator "
                "of the growth calculation."
            )

    return errors
