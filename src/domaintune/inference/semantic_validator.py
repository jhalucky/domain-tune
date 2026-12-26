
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
    """
    Check whether a generated program's structure matches
    a recognized financial metric.

    This does not prove that the model selected the correct
    financial values from the supplied context.
    """

    metric = recognize_financial_metric(question)

    # Unknown metrics are not rejected by this first version.
    if metric is None:
        return []

    try:
        operations = _parse_program_structure(program)
    except ValueError as exc:
        return [str(exc)]

    names = [name for name, _ in operations]
    errors = []

    if metric == "operating_profit":
        if not operations or names[-1] != "subtract":
            errors.append(
                "Operating profit requires subtraction "
                "of operating expenses from revenue."
            )

    elif metric == "operating_profit_margin":
        if len(operations) < 2:
            errors.append(
                "Operating profit margin requires profit "
                "calculation followed by division by revenue."
            )
            return errors

        profit_index = len(operations) - 2
        final_index = len(operations) - 1

        profit_name, _ = operations[profit_index]
        division_name, division_args = operations[final_index]

        if profit_name != "subtract":
            errors.append(
                "Operating profit margin requires a subtraction "
                "step before division."
            )

        if division_name != "divide":
            errors.append(
                "Operating profit margin requires division "
                "of operating profit by revenue."
            )
        elif not _is_intermediate_reference(
            division_args[0],
            profit_index,
        ):
            errors.append(
                "Operating profit margin must divide the "
                "calculated operating profit by revenue."
            )

    elif metric == "revenue_growth":
        if len(operations) < 2:
            errors.append(
                "Revenue growth requires a revenue difference "
                "followed by division by old revenue."
            )
            return errors

        difference_index = len(operations) - 2
        final_index = len(operations) - 1

        difference_name, _ = operations[difference_index]
        final_name, final_args = operations[final_index]

        # FinQA may express percentage growth as:
        # subtract(new, old), divide(#0, old)
        # or append multiply(#1, const_100).
        if final_name == "multiply":
            errors.append(
                "Revenue growth percentage must divide the "
                "revenue difference by old revenue before "
                "multiplying by 100."
            )
            return errors

        if difference_name != "subtract":
            errors.append(
                "Revenue growth requires subtraction of "
                "old revenue from new revenue."
            )

        if final_name != "divide":
            errors.append(
                "Revenue growth requires division by old revenue."
            )
        elif not _is_intermediate_reference(
            final_args[0],
            difference_index,
        ):
            errors.append(
                "Revenue growth must divide the calculated "
                "revenue difference by old revenue."
            )

    return errors
